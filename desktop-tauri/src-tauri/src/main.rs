//! Hikari Studio desktop shell.
//!
//! One Tauri window that shows a dark splash, makes sure the Python backend
//! (server.py, which itself launches hikari-live-engine.exe) is running, then
//! points the WebView at http://127.0.0.1:8800/. Every process we spawn goes
//! into a Windows Job Object with KILL_ON_JOB_CLOSE, so the backend and the
//! engine die with this app even if it crashes.
//!
//! On a normal quit we first ask a backend we started to stop by itself
//! (POST /api/shutdown, so it can end Fish calls and flush settings) and give
//! it a bounded grace period before the hard kill.
//!
//! All waiting happens on Tokio tasks; the UI thread never blocks.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod job;

use std::{
    io::{self, Read as _, Write as _},
    net::{Ipv4Addr, SocketAddr, SocketAddrV4},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

use tauri::{
    menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    webview::PageLoadEvent,
    window::Color,
    AppHandle, Manager, RunEvent, Theme, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder,
    WindowEvent,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    process::{Child, Command},
    sync::Notify,
    time::{sleep, timeout},
};

const STAGE_URL: &str = "http://127.0.0.1:8800/";
const OBS_URL: &str = "http://127.0.0.1:8800/obs";
const MAIN: &str = "main";
const OBS: &str = "obs";
const BG: Color = Color(0x0e, 0x0e, 0x11, 0xff);
const MAX_RESTARTS: u32 = 3;
/// A backend that stayed up this long after becoming ready counts as healthy:
/// its next exit starts the restart count again from zero.
const HEALTHY_UPTIME: Duration = Duration::from_secs(60);
/// Upper bound on how much of the /api/state answer the readiness probe reads.
const STATE_PROBE_MAX: u64 = 8 * 1024 * 1024;
/// taskkill attempts on a backend outside the job before it is killed through
/// its own handle instead, and the pause between them.
const TREE_KILL_ATTEMPTS: u32 = 3;
const TREE_KILL_RETRY: Duration = Duration::from_millis(150);
const BACKEND_ADDR: SocketAddr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 8800));
/// Bound on each step (connect, write, read) of the shutdown request.
const SHUTDOWN_IO_TIMEOUT: Duration = Duration::from_millis(400);
/// Fast connect timeout for /api/state probe so a closed Windows loopback port fails in <=80 ms instead of 1.5-2 s.
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_millis(80);
const PROBE_READ_TIMEOUT: Duration = Duration::from_millis(1500);
/// Budget for server.py's graceful shutdown, socket drain, and final Fish cleanup
/// (which alone can take up to 16 s when a call creation is still in flight).
const SHUTDOWN_GRACE: Duration = Duration::from_secs(35);

/// Lets the frameless OBS window be dragged by holding the left mouse button.
const OBS_DRAG_JS: &str = r#"
window.addEventListener('mousedown', function (e) {
  if (e.button !== 0 || e.target.closest('input,button,select,textarea,a,[contenteditable]')) return;
  var t = window.__TAURI_INTERNALS__;
  if (t) { e.preventDefault(); t.invoke('plugin:window|start_dragging', { label: 'obs' }); }
}, true);
"#;

struct Shell {
    /// None if the Job Object could not be created (logged at startup).
    job: Option<job::Job>,
    /// Backends we started that are NOT in the job; tree-killed on exit.
    uncontained: Mutex<Vec<u32>>,
    /// Serialize child creation and registration against the quit decision.
    backend_registration: Mutex<()>,
    /// Set once a quit starts; the supervisor never spawns or restarts after it.
    shutting_down: AtomicBool,
    /// True while the supervisor holds a live backend that we started.
    backend_owned: AtomicBool,
    /// Quit -> supervisor: stop the backend gracefully.
    stop: Notify,
    /// Supervisor -> quit: the backend is gone (or the grace period ended).
    stopped: Notify,
    /// Hard kill already done (it runs once).
    killed: AtomicBool,
    /// Cleanup finished; the next exit request is allowed through.
    exit_ready: AtomicBool,
    /// The splash page URL, so a restart can go back to it.
    splash: Mutex<Option<Url>>,
    /// Last visibility sent to the main WebView. The OBS WebView is independent.
    preview_visible: AtomicBool,
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Shell {
            job: job::Job::new()
                .map_err(|e| warn(&format!("{e}. Falling back to taskkill /T on exit; a crash may leave the backend running.")))
                .ok(),
            uncontained: Mutex::new(Vec::new()),
            backend_registration: Mutex::new(()),
            shutting_down: AtomicBool::new(false),
            backend_owned: AtomicBool::new(false),
            stop: Notify::new(),
            stopped: Notify::new(),
            killed: AtomicBool::new(false),
            exit_ready: AtomicBool::new(false),
            splash: Mutex::new(None),
            preview_visible: AtomicBool::new(true),
        })
        .setup(|app| {
            let win = WebviewWindowBuilder::new(app, MAIN, WebviewUrl::App("index.html".into()))
                .title("Hikari Studio")
                .inner_size(1440.0, 900.0)
                .min_inner_size(800.0, 500.0)
                .center()
                .theme(Some(Theme::Dark))
                .background_color(BG)
                .on_page_load(|window, page| {
                    if matches!(page.event(), PageLoadEvent::Finished)
                        && page.url().as_str().starts_with(STAGE_URL)
                    {
                        update_preview_visibility(&window, true);
                    }
                })
                .build()?;
            *app.state::<Shell>().splash.lock().unwrap() = win.url().ok();
            build_tray(app.handle())?;
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(supervise(handle));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to start Hikari Studio shell");

    app.run(|app, event| match event {
        // Closing the main window quits the whole app (OBS window included).
        RunEvent::WindowEvent { label, event: WindowEvent::CloseRequested { .. }, .. }
            if label == MAIN =>
        {
            app.exit(0)
        }
        RunEvent::WindowEvent { label, event: WindowEvent::Resized(_), .. } if label == MAIN => {
            if let Some(window) = app.get_webview_window(MAIN) {
                update_preview_visibility(&window, false);
            }
        }
        // Hold the exit open (without blocking this thread) until the backend
        // has had its chance to stop cleanly, then let it through.
        RunEvent::ExitRequested { api, .. } => {
            if !app.state::<Shell>().exit_ready.load(Ordering::SeqCst) {
                api.prevent_exit();
                begin_quit(app);
            }
        }
        // Last resort if exit happened some other way: never leave orphans.
        RunEvent::Exit => hard_kill(app),
        _ => {}
    });
}

/// Start the quit sequence once: hide windows, ask the supervisor for a
/// graceful stop, wait for it (bounded), hard-kill whatever is left, exit.
fn begin_quit(app: &AppHandle) {
    let shell = app.state::<Shell>();
    if shell.shutting_down.swap(true, Ordering::SeqCst) {
        return;
    }
    for w in app.webview_windows().values() {
        let _ = w.hide();
    }
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let shell = app.state::<Shell>();
        let owns_backend = {
            let _registration = shell.backend_registration.lock().unwrap();
            shell.backend_owned.load(Ordering::SeqCst)
        };
        if owns_backend {
            shell.stop.notify_one();
            // Allow the supervisor's HTTP request, backend cleanup budget, and polling margin.
            let limit = SHUTDOWN_IO_TIMEOUT * 3 + SHUTDOWN_GRACE + Duration::from_millis(800);
            if timeout(limit, shell.stopped.notified()).await.is_err() {
                warn("Backend supervisor did not report back in time; force-killing.");
            }
        }
        hard_kill(&app);
        shell.exit_ready.store(true, Ordering::SeqCst);
        app.exit(0);
    });
}

/// Kill everything we spawned, right now. Runs once.
fn hard_kill(app: &AppHandle) {
    let shell = app.state::<Shell>();
    {
        let _registration = shell.backend_registration.lock().unwrap();
        shell.shutting_down.store(true, Ordering::SeqCst);
    }
    if shell.killed.swap(true, Ordering::SeqCst) {
        return;
    }
    kill_job(&shell);
    // Fallback for backends outside the job: kill the whole tree by PID. This
    // is the last chance, so each PID gets a few attempts; one that still
    // cannot be killed stays in the list (and is reported), never forgotten
    // as if it had gone.
    let pids: Vec<u32> = shell.uncontained.lock().unwrap().clone();
    for pid in pids {
        let result = kill_with_retries(TREE_KILL_ATTEMPTS, TREE_KILL_RETRY, || tree_kill(pid));
        if let Err(e) = &result {
            warn(&format!("Backend process tree {pid} could not be killed: {e}"));
        }
        forget_if_killed(&mut shell.uncontained.lock().unwrap(), pid, &result);
    }
}

/// Run `kill` until it reports success, at most `attempts` times (at least
/// once), pausing `pause` between tries. Returns the last result: a kill that
/// never succeeded stays an error for the caller to act on.
fn kill_with_retries(
    attempts: u32,
    pause: Duration,
    mut kill: impl FnMut() -> io::Result<()>,
) -> io::Result<()> {
    let mut result = kill();
    for _ in 1..attempts {
        if result.is_ok() {
            break;
        }
        std::thread::sleep(pause);
        result = kill();
    }
    result
}

/// A PID leaves the kill list only when its tree was really killed. After a
/// failed kill it stays listed (true is returned only if it was removed).
fn forget_if_killed(pids: &mut Vec<u32>, pid: u32, result: &io::Result<()>) -> bool {
    if result.is_err() {
        return false;
    }
    let before = pids.len();
    pids.retain(|p| *p != pid);
    pids.len() != before
}

/// What a finished taskkill run means. 0: the tree was killed. 128: there is
/// no such process (it already exited, nothing is left to kill). Anything
/// else - access denied, a child that would not die, no exit code at all -
/// is a failure the caller has to act on.
fn kill_exit_ok(code: Option<i32>) -> io::Result<()> {
    match code {
        Some(0) | Some(128) => Ok(()),
        Some(c) => Err(io::Error::other(format!("taskkill exited with code {c}"))),
        None => Err(io::Error::other("taskkill ended without an exit code")),
    }
}

/// `taskkill /T /F`: kill `pid` and every process below it. Blocks until
/// taskkill is done. The tree can only be walked while `pid` is still alive.
/// Err if taskkill could not be started or did not report success: a kill
/// that failed is never treated as done.
fn tree_kill(pid: u32) -> io::Result<()> {
    let mut cmd = std::process::Command::new("taskkill");
    cmd.args(["/T", "/F", "/PID", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    kill_exit_ok(cmd.status()?.code())
}

fn kill_job(shell: &Shell) {
    if let Some(job) = &shell.job {
        if let Err(e) = job.kill_all() {
            warn(&e.to_string());
        }
    }
}

/// Problems the user can't see in a windowed app go to stderr and to
/// desktop-tauri/logs/desktop.log.
fn warn(msg: &str) {
    eprintln!("[hikari-desktop] {msg}");
    if cfg!(test) {
        return; // tests must not write into the real logs folder
    }
    if let Some(dir) = studio_dir() {
        let path = dir.join("desktop-tauri").join("logs").join("desktop.log");
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            use std::io::Write as _;
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let _ = writeln!(f, "[unix {secs}] {msg}");
        }
    }
}

// ---------------------------------------------------------------- tray

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let toggle = MenuItem::with_id(app, "toggle", "Show / Hide Hikari", true, None::<&str>)?;
    let on_top = CheckMenuItem::with_id(app, "top", "Always on Top", true, false, None::<&str>)?;
    let obs = MenuItem::with_id(app, "obs", "Open OBS Transparent Window", true, None::<&str>)?;
    let reload = MenuItem::with_id(app, "reload", "Reload Stage", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let menu = Menu::with_items(app, &[&toggle, &on_top, &obs, &reload, &sep, &quit])?;

    let mut tray = TrayIconBuilder::with_id("hikari")
        .tooltip("Hikari Studio")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app, e| match e.id.as_ref() {
            "toggle" => toggle_main(app),
            "top" => {
                if let (Some(w), Ok(on)) = (app.get_webview_window(MAIN), on_top.is_checked()) {
                    let _ = w.set_always_on_top(on);
                }
            }
            "obs" => open_obs(app.clone()),
            "reload" => reload_all(app),
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, e| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = e
            {
                toggle_main(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

fn toggle_main(app: &AppHandle) {
    let Some(w) = app.get_webview_window(MAIN) else { return };
    if w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(false) {
        let _ = w.hide();
    } else {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
    update_preview_visibility(&w, false);
}

fn reload_all(app: &AppHandle) {
    if let Some(w) = app.get_webview_window(MAIN) {
        if on_stage(&w) {
            let _ = w.reload();
        } else {
            // Still on the splash: try the stage directly if the backend is up.
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                if backend_live().await {
                    show_stage(&app);
                }
            });
        }
    }
    if let Some(w) = app.get_webview_window(OBS) {
        let _ = w.reload();
    }
}

/// Frameless, transparent, always-on-top window showing /obs.
/// Built from an async task because creating a window inside a sync event
/// handler can deadlock WebView2 on Windows.
fn open_obs(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        if let Some(w) = app.get_webview_window(OBS) {
            let _ = w.unminimize();
            let _ = w.show();
            let _ = w.set_focus();
            return;
        }
        let url = WebviewUrl::External(OBS_URL.parse().expect("valid url"));
        let _ = WebviewWindowBuilder::new(&app, OBS, url)
            .title("Hikari OBS")
            .inner_size(480.0, 540.0)
            .decorations(false)
            .transparent(true)
            .shadow(false)
            .always_on_top(true)
            .background_color(Color(0, 0, 0, 0))
            .initialization_script(OBS_DRAG_JS)
            .build();
    });
}

// ---------------------------------------------------------------- main window state

fn on_stage(w: &WebviewWindow) -> bool {
    w.url().map(|u| u.as_str().starts_with(STAGE_URL)).unwrap_or(false)
}

fn update_preview_visibility(window: &WebviewWindow, force: bool) {
    // WebView2's document.hidden can stay false while the native window is minimized.
    let visible = window.is_visible().unwrap_or(true) && !window.is_minimized().unwrap_or(false);
    let state = window.state::<Shell>();
    if (state.preview_visible.swap(visible, Ordering::Relaxed) != visible || force) && on_stage(window) {
        let _ = window.eval(format!(
            "window.__hikariDesktopVisible = {visible}; window.dispatchEvent(new Event('hikari-desktop-visibility'));"
        ));
    }
}

fn show_stage(app: &AppHandle) {
    if let Some(w) = app.get_webview_window(MAIN) {
        if !on_stage(&w) {
            let _ = w.navigate(STAGE_URL.parse().expect("valid url"));
        }
    }
}

/// Update the splash text (no-op if the stage is showing).
fn status(app: &AppHandle, text: &str, is_error: bool) {
    let Some(w) = app.get_webview_window(MAIN) else { return };
    if on_stage(&w) {
        return;
    }
    let _ = w.eval(format!(
        "window.hikariStatus && hikariStatus({}, {})",
        js_string(text),
        is_error
    ));
}

/// Go back to the splash with a message (used when the backend dies).
fn show_splash(app: &AppHandle, text: &str) {
    let Some(w) = app.get_webview_window(MAIN) else { return };
    let splash = app.state::<Shell>().splash.lock().unwrap().clone();
    if let Some(mut url) = splash {
        url.set_fragment(Some(text));
        let _ = w.navigate(url);
    }
}

fn js_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '<' => out.push_str("\\u003c"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------- backend supervision

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BackendStatus {
    Unavailable,
    Ready,
    ShuttingDown,
}

async fn backend_live() -> bool {
    backend_live_at(BACKEND_ADDR).await
}

async fn backend_live_at(addr: SocketAddr) -> bool {
    backend_status_at(addr).await == BackendStatus::Ready
}

/// Probe Hikari's readiness and distinguish it from a backend still releasing the port.
async fn backend_status_at(addr: SocketAddr) -> BackendStatus {
    let Ok(Ok(mut s)) = timeout(PROBE_CONNECT_TIMEOUT, TcpStream::connect(addr)).await else {
        return BackendStatus::Unavailable;
    };
    let probe = async {
        let req = format!("GET /api/state HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes())
            .await
            .ok()?;
        // "Connection: close" ends the answer with EOF. A read error (reset
        // while closing) still leaves what arrived in `resp`, so judge that.
        let mut resp = Vec::new();
        let _ = s.take(STATE_PROBE_MAX).read_to_end(&mut resp).await;
        let head = resp.split(|b| *b == b'\n').take_while(|line| *line != b"\r");
        if resp.starts_with(b"HTTP/1.1 503 ")
            && head.into_iter().any(|line| line.eq_ignore_ascii_case(b"X-Hikari-State: shutting-down\r"))
        {
            Some(BackendStatus::ShuttingDown)
        } else if is_hikari_state(&resp) {
            Some(BackendStatus::Ready)
        } else {
            Some(BackendStatus::Unavailable)
        }
    };
    timeout(PROBE_READ_TIMEOUT, probe).await.ok().flatten().unwrap_or(BackendStatus::Unavailable)
}

async fn startup_backend_at(addr: SocketAddr, grace: Duration) -> BackendStatus {
    let status = backend_status_at(addr).await;
    if status != BackendStatus::ShuttingDown {
        return status;
    }
    let wait = async {
        loop {
            sleep(Duration::from_millis(100)).await;
            let status = backend_status_at(addr).await;
            if status != BackendStatus::ShuttingDown {
                return status;
            }
        }
    };
    timeout(grace, wait).await.unwrap_or(BackendStatus::ShuttingDown)
}

/// Undo HTTP/1.1 chunked transfer encoding. None if the framing is broken or
/// the terminating zero-size chunk is missing (a cut-off answer).
fn dechunk(mut data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = data.windows(2).position(|w| w == b"\r\n")?;
        let size_text = std::str::from_utf8(&data[..line_end]).ok()?;
        let size = usize::from_str_radix(size_text.split(';').next()?.trim(), 16).ok()?;
        data = &data[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        if data.len() < size + 2 || &data[size..size + 2] != b"\r\n" {
            return None;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
}

/// True if `resp` (a raw HTTP response) is Hikari Studio's /api/state answer:
/// status 200 and a body that PARSES as a JSON object whose top level has a
/// `config` object and an `activeModel` string (StudioRuntime.full_state).
/// The body is parsed, not searched: some other service whose answer merely
/// mentions those words - `{"keys":["config","activeModel"]}` - is not us.
/// Extra or reordered fields are fine.
fn is_hikari_state(resp: &[u8]) -> bool {
    if !(resp.len() >= 12 && resp.starts_with(b"HTTP/1.") && &resp[9..12] == b"200") {
        return false;
    }
    let Some(head_end) = resp.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let head = String::from_utf8_lossy(&resp[..head_end]).to_ascii_lowercase();
    let header = |name: &str| {
        head.lines().skip(1).find_map(|l| l.strip_prefix(name).map(|v| v.trim().to_owned()))
    };
    let raw = &resp[head_end + 4..];
    let body = if header("transfer-encoding:").is_some_and(|v| v.contains("chunked")) {
        match dechunk(raw) {
            Some(b) => b,
            None => return false,
        }
    } else if let Some(len) = header("content-length:").and_then(|v| v.parse::<usize>().ok()) {
        if raw.len() < len {
            return false; // cut off before the whole body arrived
        }
        raw[..len].to_vec()
    } else {
        raw.to_vec()
    };
    match serde_json::from_slice::<serde_json::Value>(&body) {
        Ok(serde_json::Value::Object(state)) => {
            matches!(state.get("config"), Some(serde_json::Value::Object(_)))
                && matches!(state.get("activeModel"), Some(serde_json::Value::String(_)))
        }
        _ => false,
    }
}

/// The restart count after one more exit. `healthy_for` is how long the
/// backend ran after it became ready (None: it never did). A healthy run
/// forgives earlier crashes, so only crashes in a row reach MAX_RESTARTS.
fn restarts_after_exit(restarts: u32, healthy_for: Option<Duration>) -> u32 {
    if healthy_for.is_some_and(|d| d >= HEALTHY_UPTIME) {
        1
    } else {
        restarts + 1
    }
}

/// Sends one `POST /api/shutdown` to `addr`. Connect, write and read are
/// each bounded by `limit`, so this never hangs.
///
/// Ok: the request was delivered and the server answered 200, or closed /
/// stayed silent (it may already be exiting). Err: unreachable, timed out
/// before the request was sent, or answered with a non-200 status.
fn request_shutdown(addr: SocketAddr, limit: Duration) -> io::Result<()> {
    let mut s = std::net::TcpStream::connect_timeout(&addr, limit)?;
    s.set_write_timeout(Some(limit))?;
    s.set_read_timeout(Some(limit))?;
    s.write_all(
        format!("POST /api/shutdown HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )?;
    let mut buf = [0u8; 12];
    let mut n = 0;
    while n < buf.len() {
        match s.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(r) => n += r,
            // Silent (timeout) or reset while exiting: the request still arrived.
            Err(_) => break,
        }
    }
    if n == buf.len() && buf.starts_with(b"HTTP/1.") && &buf[9..12] != b"200" {
        let status = String::from_utf8_lossy(&buf[9..12]).into_owned();
        return Err(io::Error::other(format!("/api/shutdown answered HTTP {status}")));
    }
    Ok(())
}

/// Asks the backend to exit by itself, then polls `try_wait` every 50 ms for
/// up to `grace`. Returns true if it exited; false means the caller must
/// hard-kill (request failed, or it is still running).
async fn graceful_stop(child: &mut Child, addr: SocketAddr, grace: Duration) -> bool {
    if let Ok(Some(_)) = child.try_wait() {
        return true;
    }
    let sent = tokio::task::spawn_blocking(move || request_shutdown(addr, SHUTDOWN_IO_TIMEOUT)).await;
    match sent {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            warn(&format!("Graceful shutdown request failed ({e}); force-killing the backend."));
            return false;
        }
        Err(e) => {
            warn(&format!("Graceful shutdown task failed ({e}); force-killing the backend."));
            return false;
        }
    }
    let deadline = Instant::now() + grace;
    loop {
        if let Ok(Some(_)) = child.try_wait() {
            return true;
        }
        if Instant::now() >= deadline {
            warn(&format!(
                "server.py did not exit within {} ms of /api/shutdown; force-killing.",
                grace.as_millis()
            ));
            return false;
        }
        sleep(Duration::from_millis(50)).await;
    }
}

/// The backend exited on its own. Clear the flag *before* reading
/// shutting_down (begin_quit does the reverse), so a waiting quit is never
/// left hanging, and forget the PID so taskkill can never hit a reused one.
fn release_backend(app: &AppHandle, pid: Option<u32>) {
    let shell = app.state::<Shell>();
    shell.backend_owned.store(false, Ordering::SeqCst);
    if let Some(pid) = pid {
        shell.uncontained.lock().unwrap().retain(|p| *p != pid);
    }
    if shell.shutting_down.load(Ordering::SeqCst) {
        shell.stopped.notify_one();
    }
}

/// The caller is about to drop a backend that may still be running. Dropping
/// kills server.py alone, and after that taskkill /T can no longer find the
/// engine below it. So if this backend is outside the job, kill its whole
/// tree now, while the handle is open (which also keeps the PID from being
/// reused). Backends inside the job are left to kill_job.
///
/// The PID is forgotten only once the tree is really gone. taskkill's result
/// is checked: on failure the handle (and with it the PID) is kept and the
/// kill retried a bounded number of times. If it still fails, the process we
/// hold is killed through its own handle - so it can never outlive this app.
/// That kill also reaps it, so its PID is retired right there (see
/// `kill_through_handle`); it stays listed for hard_kill only if the process
/// really is still alive.
async fn tree_kill_before_drop(app: &AppHandle, child: &mut Child, pid: Option<u32>) {
    let Some(pid) = pid else { return };
    let shell = app.state::<Shell>();
    if !shell.uncontained.lock().unwrap().contains(&pid) {
        return;
    }
    for attempt in 1..=TREE_KILL_ATTEMPTS {
        match tokio::task::spawn_blocking(move || tree_kill(pid)).await {
            Ok(Ok(())) => {
                shell.uncontained.lock().unwrap().retain(|p| *p != pid);
                return;
            }
            Ok(Err(e)) => warn(&format!("Tree-kill of backend PID {pid} failed (attempt {attempt}): {e}")),
            Err(e) => warn(&format!("Tree-kill task for backend PID {pid} failed (attempt {attempt}): {e}")),
        }
        if let Ok(Some(_)) = child.try_wait() {
            // It exited by itself meanwhile: there is no tree left to walk
            // from this PID, and the PID may be reused from now on.
            shell.uncontained.lock().unwrap().retain(|p| *p != pid);
            return;
        }
        if attempt < TREE_KILL_ATTEMPTS {
            sleep(TREE_KILL_RETRY).await;
        }
    }
    if let Err(e) = kill_through_handle(child, &shell.uncontained, pid).await {
        warn(&format!("Backend PID {pid} could not be killed through its handle either: {e}"));
    }
}

/// Last resort for a backend whose tree-kill kept failing: kill the process
/// we hold through its own handle. `Child::kill` also waits for the process,
/// i.e. it is reaped - from that moment its numeric PID is no longer ours and
/// Windows may hand it to any new process. So the PID is retired from `pids`
/// right here: quit cleanup (hard_kill) must never run `taskkill /T /F` on a
/// PID that may already belong to something else. It stays listed only when
/// the kill failed and the child is still running.
async fn kill_through_handle(child: &mut Child, pids: &Mutex<Vec<u32>>, pid: u32) -> io::Result<()> {
    let result = child.kill().await;
    let reaped = result.is_ok() || matches!(child.try_wait(), Ok(Some(_)));
    if reaped {
        pids.lock().unwrap().retain(|p| *p != pid);
    }
    result
}

/// A quit arrived while we hold the backend: stop it gracefully, report back.
async fn stop_for_quit(app: &AppHandle, child: &mut Child, pid: Option<u32>) {
    let exited = graceful_stop(child, BACKEND_ADDR, SHUTDOWN_GRACE).await;
    let shell = app.state::<Shell>();
    if let (true, Some(pid)) = (exited, pid) {
        shell.uncontained.lock().unwrap().retain(|p| *p != pid);
    } else {
        tree_kill_before_drop(app, child, pid).await;
    }
    shell.backend_owned.store(false, Ordering::SeqCst);
    shell.stopped.notify_one();
}

enum Wake {
    Exited(io::Result<std::process::ExitStatus>),
    Quit,
}

async fn supervise(app: AppHandle) {
    match startup_backend_at(BACKEND_ADDR, SHUTDOWN_GRACE).await {
        BackendStatus::Ready => {
            // Someone else already runs the backend; just use it, never kill it.
            show_stage(&app);
            return;
        }
        BackendStatus::ShuttingDown => {
            status(&app, "The previous Hikari Studio backend is still shutting down.", true);
            return;
        }
        BackendStatus::Unavailable => {}
    }
    let Some(dir) = studio_dir() else {
        status(&app, "Could not find Hikari Studio backend (hikari-server.exe or server.py). Set HIKARI_STUDIO_DIR.", true);
        return;
    };
    let bundled_server = bundled_backend_exe(&dir);
    let python = if bundled_server.is_some() { PathBuf::new() } else { python_exe().await };
    let log = if dir.join("desktop-tauri").is_dir() {
        dir.join("desktop-tauri").join("logs").join("backend.log")
    } else {
        dir.join("logs").join("backend.log")
    };
    let mut restarts = 0u32;
    let shell = app.state::<Shell>();

    loop {
        if shell.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        let mut child = match spawn_backend(&app, bundled_server.as_deref(), &python, &dir, &log).await {
            Ok(Some(child)) => child,
            Ok(None) => return,
            Err(e) => {
                let target = bundled_server.as_deref().unwrap_or(&python);
                status(&app, &format!("Could not start {}: {e}", target.display()), true);
                return;
            }
        };
        // Tokio forgets the PID once the process is reaped, so keep it now.
        let pid = child.id();

        // Wait until /api/state answers, or the process dies first.
        let started = Instant::now();
        let mut last_shown = 0u64;
        let ready = loop {
            if let Ok(Some(code)) = child.try_wait() {
                break Err(code);
            }
            if backend_live().await {
                break Ok(());
            }
            let secs = started.elapsed().as_secs();
            if secs != last_shown {
                last_shown = secs;
                status(&app, &format!("Starting Hikari Studio backend… {secs}s"), false);
            }
            let poll_wait = if started.elapsed() < Duration::from_secs(5) {
                Duration::from_millis(100)
            } else {
                Duration::from_millis(300)
            };
            let quit = tokio::select! {
                _ = sleep(poll_wait) => false,
                _ = shell.stop.notified() => true,
            };
            if quit {
                stop_for_quit(&app, &mut child, pid).await;
                return;
            }
        };
        if ready.is_ok() {
            show_stage(&app);
        }
        // When this backend became ready (None: it died before that).
        let healthy_since = ready.is_ok().then(Instant::now);

        // Sleep (zero CPU) until the backend exits or a quit is requested.
        let code = match ready {
            Err(code) => code,
            Ok(()) => {
                let wake = tokio::select! {
                    r = child.wait() => Wake::Exited(r),
                    _ = shell.stop.notified() => Wake::Quit,
                };
                match wake {
                    Wake::Exited(Ok(code)) => code,
                    Wake::Exited(Err(_)) => {
                        // Its state is unknown and `child` is dropped next.
                        tree_kill_before_drop(&app, &mut child, pid).await;
                        release_backend(&app, pid);
                        return;
                    }
                    Wake::Quit => {
                        stop_for_quit(&app, &mut child, pid).await;
                        return;
                    }
                }
            }
        };
        release_backend(&app, pid);
        if shell.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        // Clear out an engine the dead backend may have left behind.
        kill_job(&shell);

        restarts = restarts_after_exit(restarts, healthy_since.map(|t| t.elapsed()));
        if restarts > MAX_RESTARTS {
            show_splash(&app, "");
            sleep(Duration::from_millis(600)).await;
            status(
                &app,
                &format!("Backend stopped ({code}) and keeps failing. See {}", log.display()),
                true,
            );
            return;
        }
        show_splash(&app, &format!("Backend stopped ({code}). Restarting ({restarts}/{MAX_RESTARTS})…"));
        sleep(Duration::from_secs(2 * restarts as u64)).await;
        if backend_live().await {
            show_stage(&app);
            return;
        }
    }
}

async fn spawn_backend(app: &AppHandle, bundled: Option<&Path>, python: &Path, dir: &Path, log: &Path) -> io::Result<Option<Child>> {
    if let Some(parent) = log.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let out = tokio::fs::File::create(log).await?.into_std().await;
    let err = out.try_clone()?;

    let mut cmd = if let Some(exe) = bundled {
        let mut c = Command::new(exe);
        c.env("HIKARI_STUDIO_DIR", dir);
        c
    } else {
        let mut c = Command::new(python);
        c.arg("server.py");
        c
    };
    cmd.current_dir(dir)
        .env_remove("HIKARI_PORT")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);

    let shell = app.state::<Shell>();
    let _registration = shell.backend_registration.lock().unwrap();
    if shell.shutting_down.load(Ordering::SeqCst) {
        return Ok(None);
    }
    let child = cmd.spawn()?;
    // Put it in the job right away: server.py only starts the engine after
    // its imports and model build, so the engine is always born inside it.
    let contained = match &shell.job {
        Some(job) => job
            .assign(&child)
            .map_err(|e| warn(&format!("{e}. Will taskkill /T the backend on exit instead.")))
            .is_ok(),
        None => false,
    };
    if !contained {
        if let Some(pid) = child.id() {
            shell.uncontained.lock().unwrap().push(pid);
        }
    }
    shell.backend_owned.store(true, Ordering::SeqCst);
    Ok(Some(child))
}

/// HIKARI_STUDIO_DIR, else the first folder above the exe holding server.py,
/// else the folder this crate was built from.
fn bundled_backend_exe(dir: &Path) -> Option<PathBuf> {
    for rel in ["hikari-server/hikari-server.exe", "hikari-server.exe"] {
        let p = dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn studio_dir() -> Option<PathBuf> {
    let has_backend = |p: &Path| bundled_backend_exe(p).is_some() || p.join("server.py").is_file();
    if let Some(d) = std::env::var_os("HIKARI_STUDIO_DIR").map(PathBuf::from) {
        if has_backend(&d) {
            return Some(d);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.ancestors().skip(1).find(|p| has_backend(p)) {
            return Some(d.to_path_buf());
        }
    }
    let built = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    has_backend(&built).then_some(built)
}

/// PYTHON env var, else the newest python.org install in
/// %LOCALAPPDATA%\Programs\Python, else `python` from PATH.
async fn python_exe() -> PathBuf {
    if let Some(p) = std::env::var_os("PYTHON").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let root = Path::new(&local).join("Programs").join("Python");
        if let Ok(mut rd) = tokio::fs::read_dir(&root).await {
            let mut best: Option<((u32, u32), PathBuf)> = None;
            while let Ok(Some(e)) = rd.next_entry().await {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(digits) = name.strip_prefix("Python") else { continue };
                let digits: String = digits.chars().take_while(char::is_ascii_digit).collect();
                if digits.len() < 2 {
                    continue;
                }
                let ver = (digits[..1].parse().unwrap_or(0), digits[1..].parse().unwrap_or(0));
                let exe = e.path().join("python.exe");
                if exe.is_file() && best.as_ref().map_or(true, |(b, _)| ver > *b) {
                    best = Some((ver, exe));
                }
            }
            if let Some((_, exe)) = best {
                return exe;
            }
        }
    }
    PathBuf::from("python")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A localhost port with nothing listening on it.
    fn closed_port() -> SocketAddr {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    }

    /// One-shot server that answers the first request with `reply` and
    /// returns what it received.
    fn answering_server(reply: &'static str) -> (SocketAddr, std::thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let h = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 512];
            let n = s.read(&mut buf).unwrap();
            s.write_all(reply.as_bytes()).unwrap();
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });
        (addr, h)
    }

    #[cfg(windows)]
    fn long_child() -> Child {
        tokio::process::Command::new("cmd")
            .args(["/c", "ping -n 30 127.0.0.1 >nul"])
            .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
            .kill_on_drop(true)
            .spawn()
            .unwrap()
    }

    const JSON_200: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n\r\n";

    #[test]
    fn hikari_state_body_is_ready() {
        // Key presence only: order, spacing and extra fields do not matter.
        for body in [
            r#"{"config": {"ai": {}}, "shaderPresets": {}, "activeModel": "hikari"}"#,
            r#"{"new":1,"activeModel":"x","config":{}}"#,
        ] {
            assert!(is_hikari_state(format!("{JSON_200}{body}").as_bytes()), "{body}");
        }
    }

    #[test]
    fn a_body_that_only_mentions_the_keys_is_not_ready() {
        // The audit's case: both words are in the body, but not as the
        // top-level `config` object / `activeModel` string of our state.
        for body in [
            r#"{"keys":["config","activeModel"]}"#,
            r#"{"config":"yes","activeModel":"hikari"}"#,
            r#"{"config":{},"activeModel":7}"#,
            r#"{"data":{"config":{},"activeModel":"hikari"}}"#,
            r#"["config","activeModel"]"#,
            r#"{"config": {}, "activeModel": "hikari""#, // cut off: not valid JSON
        ] {
            assert!(!is_hikari_state(format!("{JSON_200}{body}").as_bytes()), "{body}");
        }
    }

    #[test]
    fn content_length_and_chunked_bodies_are_read_properly() {
        let body = r#"{"config":{},"activeModel":"hikari"}"#;
        let with_len = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        assert!(is_hikari_state(with_len.as_bytes()));
        // Fewer bytes than announced: the answer was cut off.
        let short = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len() + 5);
        assert!(!is_hikari_state(short.as_bytes()));
        let (a, b) = body.split_at(10);
        let chunked = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n",
            a.len(),
            b.len()
        );
        assert!(is_hikari_state(chunked.as_bytes()));
        // No terminating chunk: cut off.
        let open = format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{a}\r\n", a.len());
        assert!(!is_hikari_state(open.as_bytes()));
    }

    #[test]
    fn taskkill_results_are_classified() {
        assert!(kill_exit_ok(Some(0)).is_ok());
        assert!(kill_exit_ok(Some(128)).is_ok(), "no such process: nothing left to kill");
        assert!(kill_exit_ok(Some(1)).is_err(), "access denied / could not terminate");
        assert!(kill_exit_ok(Some(255)).is_err());
        assert!(kill_exit_ok(None).is_err());
    }

    /// A kill that keeps failing is tried a bounded number of times and stays
    /// an error; one that succeeds stops the retries at once.
    #[test]
    fn a_failed_kill_is_retried_a_bounded_number_of_times() {
        let mut calls = 0;
        let r = kill_with_retries(TREE_KILL_ATTEMPTS, Duration::from_millis(1), || {
            calls += 1;
            Err(io::Error::other("access denied"))
        });
        assert!(r.is_err());
        assert_eq!(calls, TREE_KILL_ATTEMPTS);

        let mut calls = 0;
        let r = kill_with_retries(TREE_KILL_ATTEMPTS, Duration::from_millis(1), || {
            calls += 1;
            if calls < 2 { Err(io::Error::other("busy")) } else { Ok(()) }
        });
        assert!(r.is_ok());
        assert_eq!(calls, 2, "no further attempt after the kill succeeded");

        let mut calls = 0;
        assert!(kill_with_retries(0, Duration::ZERO, || { calls += 1; Ok(()) }).is_ok());
        assert_eq!(calls, 1, "always at least one attempt");
    }

    /// The PID of a backend whose kill failed is kept for the next attempt;
    /// only a confirmed kill removes it from the list.
    #[test]
    fn a_pid_is_forgotten_only_after_a_confirmed_kill() {
        let mut pids = vec![11, 22, 33];
        assert!(!forget_if_killed(&mut pids, 22, &Err(io::Error::other("taskkill exited with code 1"))));
        assert_eq!(pids, vec![11, 22, 33]);
        assert!(forget_if_killed(&mut pids, 22, &Ok(())));
        assert_eq!(pids, vec![11, 33]);
        assert!(!forget_if_killed(&mut pids, 99, &Ok(())), "an unknown PID removes nothing");
        assert_eq!(pids, vec![11, 33]);
    }

    /// Round 3: killing the backend through its handle reaps it, so its PID
    /// leaves the kill list at once - hard_kill never sees a PID that Windows
    /// may already have given to another process. Other PIDs stay listed.
    #[cfg(windows)]
    #[tokio::test]
    async fn a_pid_is_retired_once_the_child_is_reaped_through_its_handle() {
        let mut child = long_child();
        let pid = child.id().unwrap();
        let pids = Mutex::new(vec![7, pid, 9]);
        kill_through_handle(&mut child, &pids, pid).await.unwrap();
        assert!(matches!(child.try_wait(), Ok(Some(_))), "the child was reaped");
        assert_eq!(*pids.lock().unwrap(), vec![7, 9]);
        // Already reaped: asking again changes nothing and still retires.
        pids.lock().unwrap().push(pid);
        let _ = kill_through_handle(&mut child, &pids, pid).await;
        assert_eq!(*pids.lock().unwrap(), vec![7, 9]);
    }

    /// The real thing: a live child is killed (Ok), and asking again for the
    /// same, now dead, PID is still Ok - while both report through the Result.
    #[cfg(windows)]
    #[tokio::test]
    async fn tree_kill_reports_success_for_a_live_and_a_gone_process() {
        let mut child = long_child();
        let pid = child.id().unwrap();
        assert!(tree_kill(pid).is_ok());
        let status = timeout(Duration::from_secs(5), child.wait()).await.expect("child must die").unwrap();
        assert!(!status.success());
        assert!(tree_kill(pid).is_ok(), "an already dead PID is not a failure");
    }

    #[test]
    fn other_answers_on_the_port_are_not_ready() {
        let not_ready = [
            // Another program answering 200.
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html>It works!</html>".to_string(),
            format!(r#"{JSON_200}{{"status": "ok", "config": {{}}}}"#),
            // The right keys, but not a 200.
            format!("HTTP/1.1 503 Service Unavailable\r\n\r\n{}", r#"{"config": {}, "activeModel": "x"}"#),
            // Keys in the headers only, a cut-off head, nothing at all.
            "HTTP/1.1 200 OK\r\nX-Keys: \"config\" \"activeModel\"\r\n\r\n{}".to_string(),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json".to_string(),
            String::new(),
        ];
        for resp in &not_ready {
            assert!(!is_hikari_state(resp.as_bytes()), "{resp}");
        }
    }

    #[test]
    fn healthy_uptime_resets_the_restart_count() {
        assert_eq!(restarts_after_exit(MAX_RESTARTS, Some(HEALTHY_UPTIME)), 1);
        assert_eq!(restarts_after_exit(2, Some(Duration::from_secs(86_400))), 1);
    }

    #[test]
    fn quick_crashes_still_add_up_to_the_limit() {
        // Never became ready, or died before HEALTHY_UPTIME: keep counting.
        assert_eq!(restarts_after_exit(0, None), 1);
        assert_eq!(restarts_after_exit(2, Some(HEALTHY_UPTIME - Duration::from_millis(1))), 3);
        let mut restarts = 0;
        for _ in 0..=MAX_RESTARTS {
            restarts = restarts_after_exit(restarts, Some(Duration::from_secs(5)));
        }
        assert!(restarts > MAX_RESTARTS);
    }

    #[test]
    fn unreachable_port_is_a_fast_error() {
        let t = Instant::now();
        assert!(request_shutdown(closed_port(), SHUTDOWN_IO_TIMEOUT).is_err());
        assert!(t.elapsed() < Duration::from_secs(2), "took {:?}", t.elapsed());
    }

    #[tokio::test]
    async fn unreachable_backend_probe_returns_fast() {
        let t = Instant::now();
        assert!(!backend_live_at(closed_port()).await);
        assert!(t.elapsed() < Duration::from_millis(350), "took {:?}", t.elapsed());
    }

    #[tokio::test]
    async fn startup_waits_for_a_shutting_down_backend_to_release_the_port() {
        const CLOSING: &str = "HTTP/1.1 503 Service Unavailable\r\nX-Hikari-State: shutting-down\r\n\r\n";
        let (addr, server) = answering_server(CLOSING);
        assert!(!backend_live_at(addr).await);
        server.join().unwrap();

        let (addr, server) = answering_server(CLOSING);
        let start = Instant::now();
        let status = startup_backend_at(addr, Duration::from_secs(3)).await;
        assert_eq!(status, BackendStatus::Unavailable);
        assert!(start.elapsed() >= Duration::from_millis(100));
        server.join().unwrap();
    }

    #[test]
    fn silent_server_times_out_without_hanging() {
        // Accepts the TCP connection (OS backlog) but never answers.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let t = Instant::now();
        assert!(request_shutdown(l.local_addr().unwrap(), SHUTDOWN_IO_TIMEOUT).is_ok());
        assert!(t.elapsed() < Duration::from_secs(2), "took {:?}", t.elapsed());
    }

    #[test]
    fn sends_post_and_accepts_200() {
        let (addr, h) = answering_server("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        request_shutdown(addr, SHUTDOWN_IO_TIMEOUT).unwrap();
        let req = h.join().unwrap();
        assert!(req.starts_with("POST /api/shutdown HTTP/1.1\r\n"), "{req}");
        assert!(req.contains("Content-Length: 0\r\n") && req.contains("Connection: close\r\n"));
    }

    #[test]
    fn non_200_is_an_error() {
        let (addr, h) = answering_server("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
        let e = request_shutdown(addr, SHUTDOWN_IO_TIMEOUT).unwrap_err();
        assert!(e.to_string().contains("404"), "{e}");
        h.join().unwrap();
    }

    /// Request fails -> give up at once so the caller can hard-kill.
    #[cfg(windows)]
    #[tokio::test]
    async fn graceful_stop_gives_up_fast_when_unreachable() {
        let mut child = long_child();
        let t = Instant::now();
        assert!(!graceful_stop(&mut child, closed_port(), SHUTDOWN_GRACE).await);
        assert!(t.elapsed() < Duration::from_secs(2), "took {:?}", t.elapsed());
        child.kill().await.unwrap();
    }

    /// Request delivered but the process keeps running -> false after the grace period.
    #[cfg(windows)]
    #[tokio::test]
    async fn graceful_stop_times_out_on_a_stuck_backend() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut child = long_child();
        let grace = Duration::from_millis(300);
        let t = Instant::now();
        assert!(!graceful_stop(&mut child, l.local_addr().unwrap(), grace).await);
        let took = t.elapsed();
        assert!(took >= grace && took < Duration::from_secs(3), "took {took:?}");
        child.kill().await.unwrap();
    }

    /// Request answered 200 and the process exits by itself -> true.
    #[cfg(windows)]
    #[tokio::test]
    async fn graceful_stop_sees_a_clean_exit() {
        let (addr, h) = answering_server("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        let mut child = tokio::process::Command::new("cmd")
            .args(["/c", "ping -n 2 127.0.0.1 >nul"]) // exits on its own after ~1 s
            .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
            .spawn()
            .unwrap();
        assert!(graceful_stop(&mut child, addr, SHUTDOWN_GRACE).await);
        h.join().unwrap();
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn graceful_stop_allows_delayed_provider_cleanup() {
        let (addr, h) = answering_server("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        let mut child = tokio::process::Command::new("cmd")
            .args(["/c", "ping -n 8 127.0.0.1 >nul"])
            .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let started = Instant::now();
        assert!(graceful_stop(&mut child, addr, SHUTDOWN_GRACE).await);
        assert!(started.elapsed() > Duration::from_secs(5));
        h.join().unwrap();
    }
}
