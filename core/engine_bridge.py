"""Thread-safe IPC bridge to the native DLang OpenGL 3.2 + GLSL 330 engine (hikari-live-engine.exe).
Streams premultiplied RGBA frames from GPU and encodes ultra-fast dual RGB+Alpha JPEGs
for 60 FPS WebSocket delivery with zero chroma halos and full transparency support.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait as futures_wait
from contextlib import contextmanager
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np

# Cap OpenCV's internal worker pool (default spawns 30-60+ idle threads on high-core CPUs!)
try:
    cv2.setNumThreads(2)
except Exception:
    pass


def _hex_to_rgb01(hx: str, fallback: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    s = str(hx or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
        except Exception:
            pass
    return fallback


START_DEADLINE_SEC = 60.0      # READY handshake (model build + GL init)
FRAME_DEADLINE_SEC = 5.0       # a single frame read longer than this = wedged engine -> kill it
STOP_LOCK_WAIT_SEC = 1.0
# ONE shared budget for everything that waits on slot encodes (slot reuse, wait_pending_encodes, a puppet
# change, shutdown). A normal 1440x1080 RGB+Alpha encode takes ~8 ms; a job still running after this is stuck.
ENCODE_DEADLINE_SEC = 2.0
# Automatic restarts of a dead engine from the frame path: the first one is immediate (a one-off crash recovers at
# once), every further consecutive failure waits twice as long (0.5 s .. 8 s). One completed frame clears the streak.
RESTART_BACKOFF_BASE_SEC = 0.5
RESTART_BACKOFF_MAX_SEC = 8.0


# The failure streak is cleared only after the engine has rendered for this long without dying. One good frame is
# not health: an engine that draws a single frame and exits before the next one would otherwise restart the count -
# and be relaunched - on every frame.
RESTART_HEALTHY_SEC = 10.0


def restart_backoff(failures: int) -> float:
    """Seconds to wait before the next automatic engine restart after `failures` consecutive failures."""
    if failures <= 1:
        return 0.0
    return min(RESTART_BACKOFF_MAX_SEC, RESTART_BACKOFF_BASE_SEC * 2.0 ** min(failures - 2, 16))


class DaemonWorker:
    """One DAEMON worker thread with the two ThreadPoolExecutor calls the bridge uses (submit / shutdown).

    Why not ThreadPoolExecutor: its workers are non-daemon and concurrent.futures joins every one of them at
    interpreter exit, even after shutdown(wait=False). A codec call that never returns (a wedged cv2.imencode)
    would therefore keep the whole process from exiting - after stop() had already given up on it within its
    bounded deadline. A daemon thread is simply left behind when the interpreter goes. It is still the same single
    in-process worker (jobs run in submit order, no IPC, no process spawn, nothing extra per frame), so it behaves
    the same in a PyInstaller build."""

    def __init__(self, name: str) -> None:
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Any, *args: Any) -> Future:
        if self._closed:
            raise RuntimeError("cannot schedule new futures after shutdown")
        fut: Future = Future()
        self._jobs.put((fut, fn, args))
        return fut

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fut, fn, args = job
            if not fut.set_running_or_notify_cancel():
                continue                              # cancelled while it was queued
            try:
                fut.set_result(fn(*args))
            except BaseException as exc:              # noqa: BLE001 - delivered to the waiter, like an executor
                fut.set_exception(exc)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self._closed = True
        if cancel_futures:
            while True:
                try:
                    job = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job[0].cancel()
        self._jobs.put(None)                          # the worker exits after the job it is running (if any)
        if wait and threading.current_thread() is not self._thread:
            self._thread.join()


class NativeEngineBridge:
    def __init__(self, exe_path: Path, sdl_path: Path, model_path: Path, width: int = 1440, height: int = 1080) -> None:
        self.exe_path = exe_path
        self.sdl_path = sdl_path
        self.model_path = model_path
        self.width = width
        self.height = height
        self._frame_bytes = width * height * 4
        # Double-buffered pre-allocated frame slots so GPU render of frame N+1 overlaps parallel
        # RGB+Alpha encoding of frame N with zero per-frame allocation or GC churn.
        self._raw_bufs = [bytearray(self._frame_bytes), bytearray(self._frame_bytes)]
        self._raw_views = [memoryview(buf) for buf in self._raw_bufs]
        self._rgba_views = [
            np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4) for buf in self._raw_bufs
        ]
        self._bgr_bufs = [np.empty((height, width, 3), dtype=np.uint8) for _ in range(2)]
        self._alpha_bufs = [np.empty((height, width), dtype=np.uint8) for _ in range(2)]
        self._raw_buf = self._raw_bufs[0]
        self._raw_view = self._raw_views[0]
        self._rgba_view = self._rgba_views[0]
        self._bgr_buf = self._bgr_bufs[0]
        self._alpha_buf = self._alpha_bufs[0]
        self._slot_next = 0
        self._slot_futures: list[Future[bytes] | None] = [None, None]
        # Quarantine: an alpha job that outlived its join (it may still read the slot's buffers) and the slots
        # whose jobs outlived ENCODE_DEADLINE_SEC. A quarantined slot is never handed out until its job returns.
        self._slot_quarantine: list[Future[Any] | None] = [None, None]
        self._slot_lock = threading.Lock()                # guards _slot_quarantine (encoder thread vs. frame thread)
        self._stalled_slots: set[int] = set()
        self.quarantines = 0
        self._async_pool = DaemonWorker("engine-slot")    # daemon threads: a stuck codec never blocks process exit
        self._enc_pool = DaemonWorker("engine-enc")
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._candidate_lock = threading.Lock()
        self._candidates: set[subprocess.Popen] = set()
        self._closing = threading.Event()
        self._frame_in_flight: tuple[subprocess.Popen, float] | None = None
        self.stderr_tail: deque[str] = deque(maxlen=50)
        self.kills = 0
        self._restart_failures = 0                        # consecutive engine deaths / failed automatic restarts
        self._restart_not_before = 0.0                    # perf_counter() time the next automatic restart may run
        self._healthy_since: float | None = None          # first completed frame since the last failure / start
        # Set once here and replaced only by a successful start(): an old engine's exiting stderr reader
        # can never wipe the new engine's parameter list.
        self.param_names: list[str] = []
        self.param_index: dict[str, int] = {}
        self._watchdog = threading.Thread(target=self._watchdog_loop, daemon=True, name="engine-watchdog")
        self._watchdog.start()

    # ------------------------------------------------------------------ robustness
    def _watchdog_loop(self) -> None:
        """Kill a wedged engine so a blocked pipe read returns (EOF) and the lock is released.
        Exits cleanly when stop() sets _closing so replaced bridges don't retain frame buffers."""
        while not self._closing.wait(0.5):
            frame = self._frame_in_flight
            if frame is not None and (time.perf_counter() - frame[1]) > FRAME_DEADLINE_SEC:
                self._kill(frame[0])  # the process that owns this frame, even if a replacement just came online

    def _kill(self, proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
                self.kills += 1
        except Exception:
            pass

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        """Keep reading stderr after READY so a chatty engine can never block on a full pipe."""
        try:
            assert proc.stderr is not None
            for line in iter(proc.stderr.readline, b""):
                self.stderr_tail.append(line.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass

    def start(self) -> None:
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            if self._proc is not None and self._proc.poll() is None:
                return
            self._proc, self.param_names, self.param_index = self._launch(self.model_path)

    def _launch(self, model_path: Path, *, preparing: bool = False) -> tuple[subprocess.Popen, list[str], dict[str, int]]:
        with self._candidate_lock:
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            proc = subprocess.Popen(
                [str(self.exe_path), str(self.sdl_path), str(model_path),
                 "--width", str(self.width), "--height", str(self.height)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            )
            if preparing:
                self._candidates.add(proc)
        try:
            assert proc.stderr is not None
            box: list[bytes] = []
            reader = threading.Thread(target=lambda: box.append(proc.stderr.readline()), daemon=True)
            reader.start()
            deadline = time.perf_counter() + START_DEADLINE_SEC
            remaining = START_DEADLINE_SEC
            while reader.is_alive() and remaining > 0 and not self._closing.is_set():
                reader.join(min(remaining, 0.1))
                remaining = deadline - time.perf_counter()
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            if not box:
                raise RuntimeError(f"hikari-live-engine did not report READY within {START_DEADLINE_SEC:.0f} s")
            ready = box[0].decode("utf-8", errors="replace").strip()
            if not ready.startswith("READY "):
                raise RuntimeError(f"hikari-live-engine failed to start: {ready[:200]}")
            threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True, name="engine-stderr").start()
            parts = ready.split(" ", 2)
            names = parts[2].split("|") if len(parts) == 3 else []
            return proc, names, {name: i for i, name in enumerate(names)}
        except BaseException:
            with self._candidate_lock:
                self._candidates.discard(proc)
            self._kill(proc)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            raise

    def _slot_jobs(self, slot: int) -> list[Future[Any]]:
        """Every job that may still be reading or writing this slot's buffers.
        The order of the two reads matters. _join_alpha quarantines a stuck alpha job BEFORE the outer encode future
        resolves, so the outer future's state is sampled first and the quarantine entry is read (under its lock)
        only afterwards. Read together, the outer job could finish in between - having just quarantined its alpha
        job - and both would be missed: the slot would look idle and be reused while that job still reads it."""
        outer = self._slot_futures[slot]
        jobs: list[Future[Any]] = [outer] if outer is not None and not outer.done() else []
        with self._slot_lock:
            quarantined = self._slot_quarantine[slot]
        if quarantined is not None and not quarantined.done():
            jobs.append(quarantined)
        return jobs

    def _wait_slot_idle(self, slot: int, deadline: float) -> bool:
        """True once nothing encodes from this slot's buffers. A slot whose job outlives `deadline` is quarantined:
        its buffers are never reused (and it is never waited on again) until that job really returns."""
        jobs = self._slot_jobs(slot)
        if jobs and slot not in self._stalled_slots:
            futures_wait(jobs, timeout=max(0.0, deadline - time.perf_counter()))
            jobs = self._slot_jobs(slot)              # re-read: _join_alpha may have quarantined the alpha job
            if jobs:
                self._stalled_slots.add(slot)
                self.quarantines += 1
                self.stderr_tail.append(f"[encode] frame slot {slot} quarantined: encode still running after "
                                        f"{ENCODE_DEADLINE_SEC:.1f} s")
        return not jobs and self._release_idle_slot(slot)

    def _release_idle_slot(self, slot: int) -> bool:
        """Clear quarantine bookkeeping after checking that no job owns this slot."""
        self._stalled_slots.discard(slot)
        with self._slot_lock:
            q = self._slot_quarantine[slot]
            if q is not None and not q.done():        # quarantined since the check above: still not idle
                return False
            self._slot_quarantine[slot] = None
        return True

    def wait_pending_encodes(self, timeout: float | None = None) -> bool:
        """Wait for any in-flight asynchronous slot encodings to complete. The whole drain shares ONE deadline
        (ENCODE_DEADLINE_SEC unless `timeout` is given); slots still encoding when it expires are quarantined and
        False is returned, so a stuck codec can never wedge the caller."""
        budget = ENCODE_DEADLINE_SEC if timeout is None else max(0.0, float(timeout))
        deadline = time.perf_counter() + budget
        drained = True
        for slot in range(len(self._slot_futures)):
            if not self._wait_slot_idle(slot, deadline):
                drained = False
        return drained

    def _require_drained(self, what: str) -> None:
        """Fail a puppet change BEFORE the working engine is touched when the encoders do not drain in time."""
        if not self.wait_pending_encodes():
            raise RuntimeError(f"hikari-live-engine frame encoder is stalled: {what} aborted, "
                               "the current puppet keeps running")

    def stop(self) -> None:
        """Clean shutdown that can never wedge: graceful QUIT if the lock is free, otherwise kill the
        process first (unblocking any stalled frame read) and then reclaim the lock with a deadline."""
        with self._candidate_lock:
            self._closing.set()
            for proc in self._candidates:
                self._kill(proc)
        acquired = self._lock.acquire(timeout=STOP_LOCK_WAIT_SEC)
        if not acquired:
            self._kill(self._proc)
            acquired = self._lock.acquire(timeout=3.0)
        if acquired:
            try:
                self._stop_locked()
            finally:
                self._lock.release()
            # Bounded drain: a codec job that never returns leaves its slot quarantined and the pools are
            # released without joining the stuck worker (nothing queued behind it will ever run).
            drained = self.wait_pending_encodes()
            self._async_pool.shutdown(wait=drained, cancel_futures=not drained)
            self._enc_pool.shutdown(wait=drained, cancel_futures=not drained)
            return
        self._async_pool.shutdown(wait=False, cancel_futures=True)
        self._enc_pool.shutdown(wait=False, cancel_futures=True)

    def _stop_locked(self) -> None:
        proc, self._proc = self._proc, None
        self._stop_process(proc)

    def _stop_process(self, proc: subprocess.Popen | None) -> None:
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                self._kill(proc)
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

    def reload_model(self, candidate: Path) -> None:
        with self._lock:
            with self.prepare_reload(candidate) as install:
                install()

    @contextmanager
    def prepare_reload(self, candidate: Path):
        """Start a replacement while the current puppet keeps rendering. Install it under the caller's frame lock."""
        proc, names, index = self._launch(candidate, preparing=True)
        previous = None
        installed = False

        def install() -> None:
            nonlocal previous, installed
            with self._lock:
                self._require_drained("puppet reload")
                with self._candidate_lock:
                    if self._closing.is_set():
                        raise RuntimeError("hikari-live-engine is shutting down")
                    if proc.poll() is not None:
                        raise RuntimeError("hikari-live-engine replacement exited before installation")
                    candidate.replace(self.model_path)
                    previous, self._proc = self._proc, proc
                    self.param_names, self.param_index = names, index
                    self._candidates.remove(proc)
                    installed = True
                self._reset_restart_backoff()

        try:
            yield install
        finally:
            self._stop_process(previous if installed else proc)
            with self._candidate_lock:
                self._candidates.discard(proc)

    def switch_model(self, target: Path) -> None:
        """Live-switch to another puppet file. Nothing on disk is replaced (unlike reload_model). If `target` fails to
        start, the previous puppet is restarted and the error re-raised; param_names only change on success."""
        target = Path(target)
        if not target.is_file():
            raise FileNotFoundError(f"Puppet not found: {target.name}")
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            self._require_drained("puppet switch")
            previous = self.model_path
            self._stop_locked()
            self.model_path = target
            try:
                self.start()
            except Exception:
                self._stop_locked()
                self.model_path = previous
                try:
                    self.start()
                except Exception as exc:                  # previous engine also failed: report the original error
                    self.stderr_tail.append(f"[switch_model] rollback to {previous.name} failed: {exc}")
                raise
            self._reset_restart_backoff()             # a deliberate, successful switch begins a clean slate

    def _acquire_slot_locked(self) -> int:
        """Use an idle slot immediately. When both are busy, wait for either one under a single deadline."""
        deadline = time.perf_counter() + ENCODE_DEADLINE_SEC
        slots = (self._slot_next, self._slot_next ^ 1)
        while True:
            pending = []
            for slot in slots:
                jobs = self._slot_jobs(slot)
                if not jobs and self._release_idle_slot(slot):
                    self._slot_next = slot ^ 1
                    self._slot_futures[slot] = None
                    return slot
                if slot not in self._stalled_slots:
                    pending.extend(jobs)
            remaining = deadline - time.perf_counter()
            if not pending or remaining <= 0:
                for slot in slots:
                    if self._wait_slot_idle(slot, deadline):
                        self._slot_next = slot ^ 1
                        self._slot_futures[slot] = None
                        return slot
                break
            futures_wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
        raise RuntimeError("hikari-live-engine frame encoder is stalled: no free frame slot")

    def _discard_proc_locked(self, proc: subprocess.Popen) -> None:
        """A frame round-trip ended mid-pipe. Raw stdout has no frame delimiter, so this child can never be
        re-synchronised: invalidate, kill and reap it. The next frame starts a fresh engine (new pipes, new READY
        handshake) instead of mixing half-old / half-new frames."""
        if self._proc is proc:
            self._proc = None
        self._kill(proc)
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except Exception:
                pass

    def _note_engine_failure(self) -> None:
        """The engine died (mid-frame, or by itself between two frames) or an automatic restart failed: schedule
        the next restart (restart_backoff) and start the health clock over."""
        self._restart_failures += 1
        self._restart_not_before = time.perf_counter() + restart_backoff(self._restart_failures)
        self._healthy_since = None

    def _reset_restart_backoff(self) -> None:
        self._restart_failures = 0
        self._restart_not_before = 0.0
        self._healthy_since = None

    def _restart_locked(self) -> None:
        """Automatic restart of a dead engine from the frame path, with backoff: a puppet / GPU driver that keeps
        crashing is not relaunched (a 60 s READY wait, a new process) on every single frame. While it backs off the
        frame fails fast, so the bridge lock stays free for a puppet switch or shutdown."""
        wait = self._restart_not_before - time.perf_counter()
        if wait > 0.0:
            raise RuntimeError(f"hikari-live-engine is restarting (next attempt in {wait:.1f} s)")
        try:
            self.start()
        except Exception:
            self._note_engine_failure()
            raise

    def _render_raw_into_slot_locked(
        self,
        slot: int,
        dt: float,
        camera: dict[str, Any],
        shader: dict[str, Any],
        physics_enabled: bool,
        param_map: dict[str, tuple[float, float]],
    ) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            # The engine exited by itself since the last frame (it drew that frame, then died). That is a failure
            # like a frame that broke mid-pipe - it used to go uncounted, so an engine dying after every single
            # frame was relaunched on every frame with no backoff at all.
            self.stderr_tail.append(f"[engine] exited unexpectedly (code {self._proc.returncode})")
            self._proc = None
            self._note_engine_failure()
        if self._proc is None:
            self._restart_locked()
        proc = self._proc
        assert proc is not None and proc.stdin and proc.stdout

        kr, kg, kb = _hex_to_rgb01(shader.get("keyColor", "#ffb8e0"), (1.0, 0.72, 0.88))
        fr, fg, fb = _hex_to_rgb01(shader.get("fillColor", "#8ce0ff"), (0.55, 0.88, 1.0))
        tr, tg, tb = _hex_to_rgb01(shader.get("tint", "#ffffff"), (1.0, 1.0, 1.0))
        ar, ag, ab = _hex_to_rgb01(shader.get("ambientColor", "#ffffff"), (1.0, 1.0, 1.0))

        header = (
            f"F {dt:.6f} "
            f"{float(camera.get('scale', 1.62)):.4f} {float(camera.get('x', 0.0)):.4f} {float(camera.get('y', 365.0)):.4f} "
            f"{1 if physics_enabled else 0} {1 if shader.get('enabled', True) else 0} "
            f"{float(shader.get('rimStrength', 0.95)):.4f} {float(shader.get('rimWidth', 1.0)):.4f} "
            f"{kr:.4f} {kg:.4f} {kb:.4f} {fr:.4f} {fg:.4f} {fb:.4f} "
            f"{float(shader.get('keyAngle', 135.0)):.2f} "
            f"{float(shader.get('bloomStrength', 0.65)):.4f} {float(shader.get('bloomThresh', 0.90)):.4f} "
            f"{float(shader.get('vibrance', 1.06)):.4f} {float(shader.get('contrast', 1.04)):.4f} "
            f"{float(shader.get('brightness', 1.00)):.4f} {float(shader.get('warmth', 0.0)):.4f} "
            f"{tr:.4f} {tg:.4f} {tb:.4f} "
            f"{ar:.4f} {ag:.4f} {ab:.4f} {float(shader.get('ambientWrap', 0.25)):.4f} "
            f"{float(shader.get('chromaAb', 0.0)):.4f} {float(shader.get('sharpness', 0.72)):.4f}"
        )

        vals = []
        for name in self.param_names:
            vx, vy = param_map.get(name, (0.0, 0.0))
            vals.append(f"{vx:.5f} {vy:.5f}")
        cmd = f"{header} | {' '.join(vals)}\n".encode("ascii")

        raw_view = self._raw_views[slot]
        complete = False
        self._frame_in_flight = (proc, time.perf_counter())
        try:
            proc.stdin.write(cmd)
            proc.stdin.flush()

            # Read exact frame bytes straight into pre-allocated slot buffer (zero 4 MB/frame allocations!)
            got = 0
            total = self._frame_bytes
            while got < total:
                n = proc.stdout.readinto(raw_view[got:])
                if not n:
                    raise RuntimeError("hikari-live-engine closed stdout unexpectedly")
                got += n
            complete = True
            # One frame is not health. The failure streak is forgiven only after RESTART_HEALTHY_SEC of frames
            # without a death in between.
            done_at = time.perf_counter()
            if self._healthy_since is None:
                self._healthy_since = done_at
            elif self._restart_failures and done_at - self._healthy_since >= RESTART_HEALTHY_SEC:
                self._restart_failures = 0
                self._restart_not_before = 0.0
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise RuntimeError(f"hikari-live-engine pipe failed: {exc.__class__.__name__}") from None
        finally:
            self._frame_in_flight = None
            if not complete:                          # partial command or partial frame: never reuse this child
                self._discard_proc_locked(proc)
                self._note_engine_failure()

    def _encode_rgb(self, slot: int, jpeg_quality: int) -> bytes:
        q = max(75, min(98, int(jpeg_quality)))
        rgb_flags = [int(cv2.IMWRITE_JPEG_QUALITY), q]
        if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
            rgb_flags.extend([int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)])
        cv2.cvtColor(self._rgba_views[slot], cv2.COLOR_RGBA2BGR, dst=self._bgr_bufs[slot])
        ok, j_rgb = cv2.imencode(".jpg", self._bgr_bufs[slot], rgb_flags)
        if not ok:
            raise RuntimeError("RGB frame encoding failed")
        return j_rgb.tobytes()

    def _encode_alpha(self, slot: int) -> bytes:
        np.copyto(self._alpha_bufs[slot], self._rgba_views[slot][..., 3])
        alpha_flags = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        if hasattr(cv2, "IMWRITE_PNG_STRATEGY") and hasattr(cv2, "IMWRITE_PNG_STRATEGY_RLE"):
            alpha_flags.extend([int(cv2.IMWRITE_PNG_STRATEGY), int(cv2.IMWRITE_PNG_STRATEGY_RLE)])
        # Lossless fast PNG-RLE for single-channel alpha eliminates 8x8 JPEG edge mosquito artifacts completely!
        ok, p_a = cv2.imencode(".png", self._alpha_bufs[slot], alpha_flags)
        if not ok:
            raise RuntimeError("Alpha frame encoding failed")
        return p_a.tobytes()

    def _join_alpha(self, slot: int, png_fut: Future[bytes]) -> bool:
        """Wait (bounded) until the alpha job has let go of the slot's buffers. If it is still running when
        ENCODE_DEADLINE_SEC expires the slot is quarantined on that job, so the buffers stay untouched until it
        really returns. Never raises the alpha job's own error."""
        done, _pending = futures_wait([png_fut], timeout=ENCODE_DEADLINE_SEC)
        if done:
            return True
        if not png_fut.cancel():                      # running (not merely queued): keep the slot out of use
            with self._slot_lock:
                self._slot_quarantine[slot] = png_fut
        return False

    def _encode_slot(self, slot: int, jpeg_quality: int) -> bytes:
        png_fut = self._enc_pool.submit(self._encode_alpha, slot)
        try:
            rgb_b = self._encode_rgb(slot, jpeg_quality)
        except Exception:
            # cancel() only stops an alpha job that has not started. One already running still reads this slot's
            # buffers: join it before this (outer) future resolves, or the slot would look free while in use.
            if not png_fut.cancel():
                self._join_alpha(slot, png_fut)
            raise                                     # the original RGB error
        if not self._join_alpha(slot, png_fut):
            raise RuntimeError("Alpha frame encoding timed out")
        a_b = png_fut.result()
        return struct.pack(">I", len(rgb_b)) + rgb_b + a_b

    def start_render_packet(
        self,
        dt: float,
        camera: dict[str, Any],
        shader: dict[str, Any],
        physics_enabled: bool,
        param_map: dict[str, tuple[float, float]],
        jpeg_quality: int = 92,
    ) -> Future[bytes]:
        """Render raw RGBA frame synchronously on GPU and encode RGB+Alpha asynchronously in a background slot."""
        if self._closing.is_set():
            raise RuntimeError("hikari-live-engine is shutting down")
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            slot = self._acquire_slot_locked()
            self._render_raw_into_slot_locked(slot, dt, camera, shader, physics_enabled, param_map)
            fut = self._async_pool.submit(self._encode_slot, slot, jpeg_quality)
            self._slot_futures[slot] = fut
            return fut

    def render_packet(
        self,
        dt: float,
        camera: dict[str, Any],
        shader: dict[str, Any],
        physics_enabled: bool,
        param_map: dict[str, tuple[float, float]],
        jpeg_quality: int = 92,
    ) -> bytes:
        """Render one GPU frame and return binary packet: [u32 rgb_len][rgb_jpg][alpha_png]."""
        if self._closing.is_set():
            raise RuntimeError("hikari-live-engine is shutting down")
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("hikari-live-engine is shutting down")
            slot = self._acquire_slot_locked()
            done_fut: Future[bytes] = Future()
            self._slot_futures[slot] = done_fut
            try:
                self._render_raw_into_slot_locked(slot, dt, camera, shader, physics_enabled, param_map)
                self._raw_buf = self._raw_bufs[slot]
                self._raw_view = self._raw_views[slot]
                self._rgba_view = self._rgba_views[slot]
                self._bgr_buf = self._bgr_bufs[slot]
                self._alpha_buf = self._alpha_bufs[slot]
            except Exception as exc:
                done_fut.set_exception(exc)
                raise
        try:
            pkt = self._encode_slot(slot, jpeg_quality)
            done_fut.set_result(pkt)
            return pkt
        except Exception as exc:
            done_fut.set_exception(exc)
            raise
