"""Schedule one Hikari Studio OBS session: local recording by default, a real broadcast only with --live.

Windows only at runtime (Task Scheduler, msvcrt lock, SetThreadExecutionState). See README.md beside this file.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
from datetime import datetime, timedelta, timezone
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import socket
import sys
import tempfile
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OBS_EXE = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "obs-studio" / "bin" / "64bit" / "obs64.exe"
LOOPBACK = {"127.0.0.1", "localhost"}
POLL_SECONDS = 2
START_ACK_SECONDS = 30
OUTPUT_TOLERANCE_SECONDS = 8
CONTINUITY_SECONDS = 15
# Enhanced Broadcasting counts frames from multiple renditions in one duration
# (3.5 seconds per wall second on our OBS output). Only allow this on adjacent polls.
MAX_OUTPUT_CLOCK_RATE = 8
END_RETRY_SECONDS = 120
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
LOG = logging.getLogger("hikari-stream")


class SchedulerError(Exception):
    pass


class ObsError(SchedulerError):
    pass


def utc_now():
    return datetime.now(timezone.utc)


def instant(text):
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise ValueError("start needs an explicit time offset")
    return value.astimezone(timezone.utc)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, path)


def expand(value):
    """Resolve {python}, {scripts} and {repo} so operator configs carry no machine-specific checkout path."""
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, str):
        return value
    return (value.replace("{python}", sys.executable).replace("{scripts}", str(HERE))
            .replace("{repo}", str(REPO)))


class Obs:
    def __init__(self, config_path):
        self.config_path = config_path
        self.socket = None

    def __enter__(self):
        settings = read_json(self.config_path)
        if not settings.get("server_enabled") or not settings.get("auth_required"):
            raise ObsError("OBS WebSocket must be enabled with authentication")
        password = settings.get("server_password")
        if not password:
            raise ObsError("OBS WebSocket password is missing")
        port = int(settings.get("server_port", 4455))
        try:
            from websockets.sync.client import connect
            self.socket = connect(f"ws://127.0.0.1:{port}", open_timeout=4, close_timeout=2,
                                  max_size=None)
        except ImportError as error:
            raise ObsError("Install the 'websockets' package (pip install -r requirements.txt)") from error
        except Exception as error:  # refused / timed out / handshake failure: OBS not ready yet
            raise ObsError(f"OBS WebSocket unavailable ({type(error).__name__})") from error
        try:
            hello = json.loads(self.recv())
            authentication = hello["d"].get("authentication")
            if hello["op"] != 0 or not authentication:
                raise ObsError("OBS WebSocket did not offer authentication")
            salt = authentication["salt"]
            challenge = authentication["challenge"]
            secret = base64.b64encode(hashlib.sha256((password + salt).encode()).digest())
            proof = base64.b64encode(
                hashlib.sha256(secret + challenge.encode()).digest()
            ).decode()
            self.send(1, {"rpcVersion": 1, "eventSubscriptions": 0, "authentication": proof})
            if json.loads(self.recv()).get("op") != 2:
                raise ObsError("OBS WebSocket authentication failed")
        except BaseException:
            self.socket.close()
            raise
        return self

    def __exit__(self, *exc):
        self.socket.close()

    def recv(self):
        try:
            return self.socket.recv(timeout=4)
        except Exception as error:  # closed socket or no reply within 4 s
            raise ObsError(f"OBS WebSocket dropped ({type(error).__name__})") from error

    def send(self, op, data):
        try:
            self.socket.send(json.dumps({"op": op, "d": data}))
        except Exception as error:
            raise ObsError(f"OBS WebSocket dropped ({type(error).__name__})") from error

    def call(self, request, **arguments):
        request_id = uuid.uuid4().hex
        self.send(6, {"requestType": request, "requestId": request_id, "requestData": arguments})
        while True:
            envelope = json.loads(self.recv())
            if envelope.get("op") != 7:
                continue
            response = envelope["d"]
            if response["requestId"] != request_id:
                continue
            status = response["requestStatus"]
            if not status["result"]:
                raise ObsError(f"OBS {request} failed with code {status['code']}")
            return response.get("responseData", {})


def scene_from(obs, config, prepare=False):
    profile = obs.call("GetProfileList")["currentProfileName"]
    collection = obs.call("GetSceneCollectionList")["currentSceneCollectionName"]
    scene = obs.call("GetCurrentProgramScene")["sceneName"]
    expected = config["profile"], config["collection"], config["scene"]
    if (profile, collection, scene) != expected and prepare:
        if any(obs.call(request)["outputActive"] for request in ("GetStreamStatus", "GetRecordStatus")):
            raise ObsError("OBS already has an active output")
        if profile != expected[0]:
            obs.call("SetCurrentProfile", profileName=expected[0])
        if collection != expected[1]:
            obs.call("SetCurrentSceneCollection", sceneCollectionName=expected[1])
        if profile != expected[0] or collection != expected[1]:
            scene = obs.call("GetCurrentProgramScene")["sceneName"]
        if scene != expected[2]:
            obs.call("SetCurrentProgramScene", sceneName=expected[2])
        return scene_from(obs, config)
    if (profile, collection, scene) != expected:
        raise ObsError("OBS profile, collection or program scene differs from the scheduled target")
    verify_sources(obs, scene, config["required_sources"])
    avatar_source = config.get("avatar_source")
    if avatar_source:
        avatar = obs.call("GetInputSettings", inputName=avatar_source)["inputSettings"]
        if avatar.get("url") != config.get("avatar_url"):
            raise ObsError("The OBS avatar source points to the wrong endpoint")
    fallback = config.get("fallback_scene")
    if fallback and fallback not in {
        item["sceneName"] for item in obs.call("GetSceneList")["scenes"]
    }:
        raise ObsError("The OBS fallback scene is missing")


def verify_sources(obs, scene, required):
    enabled = {
        item["sourceName"]
        for item in obs.call("GetSceneItemList", sceneName=scene)["sceneItems"]
        if item["sceneItemEnabled"]
    }
    missing = set(required) - enabled
    if missing:
        raise ObsError("Missing enabled OBS sources: " + ", ".join(sorted(missing)))


def verify_service(obs, config):
    service = obs.call("GetStreamServiceSettings")["streamServiceSettings"]
    key = service.get("key")
    if not config.get("expected_service"):
        raise ObsError("Live mode needs expected_service in the scheduler config")
    if service.get("service") != config["expected_service"] or not key:
        raise ObsError("The configured OBS profile needs a stream key for the expected service")
    broadcaster = config.get("expected_twitch_broadcaster_id")
    if broadcaster:
        match = re.match(r"^live_(?:user_)?(\d+)_", key)
        if not match:
            raise ObsError("Cannot verify a Twitch broadcaster ID from this stream key format")
        if match[1] != str(broadcaster):
            raise ObsError("The OBS stream key belongs to a different Twitch broadcaster")


def ready(config, root, now):
    filename = config.get("ready_file")
    if not filename:
        return False
    marker = root / filename
    try:
        age = now.timestamp() - marker.stat().st_mtime
        return 0 <= age <= config.get("ready_max_seconds", 15) and read_json(marker).get("ready") is True
    except (OSError, ValueError, AttributeError):
        return False


def avatar_ready(url):
    if not url:
        return True
    endpoint = urlsplit(url)
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=1)
    try:
        connection.request("GET", endpoint.path)
        response = connection.getresponse()
        return response.status == 200 and response.getheader("Content-Type", "").startswith("text/html")
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def update_program(obs, config, state, now, game_ready):
    fallback = config.get("fallback_scene")
    if not fallback:
        return
    if game_ready:
        state.pop("unready_since", None)
        target, allowed_current = config["scene"], fallback
    else:
        first_failure = state.setdefault("unready_since", now.timestamp())
        if now.timestamp() - first_failure < config.get("fallback_grace_seconds", 4):
            return
        target, allowed_current = fallback, config["scene"]
    current = obs.call("GetCurrentProgramScene")["sceneName"]
    if current != allowed_current:
        return
    if target == config["scene"]:
        verify_sources(obs, target, config["required_sources"])
    obs.call("SetCurrentProgramScene", sceneName=target)
    LOG.info("OBS program scene changed to %s", target)


def belongs_to_run(now, state, status):
    started = state.get("output_started")
    duration = status.get("outputDuration")
    if started is None or not isinstance(duration, (int, float)) or duration < 0:
        return False
    stamp = now.timestamp()
    elapsed = stamp - state.get("output_last_seen", 0)
    if 0 <= elapsed <= CONTINUITY_SECONDS and "output_last_duration" in state:
        if status.get("outputReconnecting") or state.get("output_was_reconnecting"):
            return True
        advanced = (duration - state["output_last_duration"]) / 1000
        # A reset can be a replacement manual stream, even near the original start.
        return -0.5 <= advanced <= elapsed * MAX_OUTPUT_CLOCK_RATE + 1
    observed_start = stamp - duration / 1000
    return abs(observed_start - started) <= OUTPUT_TOLERANCE_SECONDS


def record_output_start(now, state, status):
    duration = status["outputDuration"] / 1000
    started = now.timestamp() - duration
    acknowledged = state["acknowledged"]
    # A slow first poll can already be outside the normal clock tolerance.
    # Only allow a faster counter immediately after our own accepted start.
    elapsed = now.timestamp() - acknowledged
    if 0 <= elapsed <= CONTINUITY_SECONDS and 0 <= duration <= elapsed * MAX_OUTPUT_CLOCK_RATE + 1:
        started = max(started, acknowledged)
    if acknowledged - OUTPUT_TOLERANCE_SECONDS <= started <= acknowledged + START_ACK_SECONDS:
        state["output_started"] = started
        state["ever_owned"] = True
        return True
    return False


def reconcile(obs, config, state, save, *, mode, now, start, end, game_ready, prepare=True):
    suffix = "Stream" if mode == "stream" else "Record"
    status = obs.call(f"Get{suffix}Status")
    active = status["outputActive"] or status.get("outputReconnecting", False)
    acknowledged = state.get("acknowledged")
    owned = False
    if active and acknowledged is not None:
        if state.get("output_started") is None:
            owned = record_output_start(now, state, status)
        else:
            owned = belongs_to_run(now, state, status)
        if owned:
            state.update(
                output_last_seen=now.timestamp(),
                output_last_duration=status["outputDuration"],
                output_was_reconnecting=bool(status.get("outputReconnecting")),
            )
            save()
        elif state.get("output_started") is not None:
            # Once a replacement is detected, later polls must not reclaim it as
            # its duration catches up with the previous broadcast.
            state["acknowledged"] = None
            save()
    if now >= end:
        if not active:
            if (
                acknowledged is not None and state.get("output_started") is None
                and now.timestamp() - acknowledged < START_ACK_SECONDS
            ):
                return "ending_pending_start"
            return "ended"
        if not owned:
            return "unowned_at_end"
        stopped = obs.call(f"Stop{suffix}")
        if stopped.get("outputPath"):
            state["recording_path"] = stopped["outputPath"]
            save()
        LOG.info("Requested stop for scheduler-owned %s", mode)
        return "stopping"
    if now < start:
        return "waiting"
    if active:
        if owned:
            update_program(obs, config, state, now, game_ready)
        return "owned" if owned else "manual"
    if acknowledged is not None and state.get("output_started") is None:
        if now.timestamp() - acknowledged < START_ACK_SECONDS:
            return "starting"
        LOG.warning("OBS acknowledged start without confirming active output")
    first_start_until = start + timedelta(seconds=config.get("startup_grace_seconds", 120))
    if now >= first_start_until and not state.get("ever_owned"):
        return "missed"
    if not game_ready:
        return "game_wait"
    scene_from(obs, config, prepare)
    if mode == "stream":
        verify_service(obs, config)
    checked = obs.call(f"Get{suffix}Status")
    if checked["outputActive"] or checked.get("outputReconnecting"):
        return "manual"
    # Persist a retry cooldown before the RPC. Only a successful response establishes a claim.
    attempt = utc_now().timestamp()
    if attempt >= end.timestamp():
        return "ended"
    if attempt < state.get("next_attempt", 0):
        return "retry_wait"
    state["next_attempt"] = attempt + START_ACK_SECONDS
    save()
    obs.call(f"Start{suffix}")
    state.update(
        acknowledged=attempt, output_started=None, output_last_seen=0, output_last_duration=0,
        output_was_reconnecting=False,
    )
    save()
    LOG.info("OBS accepted scheduled %s request", mode)
    return "starting"


def process_is_running(name):
    view = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return f'"{name.lower()}"' in view.stdout.lower()


def spawn_obs(config):
    executable = Path(config.get("obs_exe", OBS_EXE))
    if process_is_running(executable.name):
        return
    subprocess.Popen(
        [
            str(executable), "--profile", config["profile"],
            "--collection", config["collection"], "--scene", config["scene"],
            "--minimize-to-tray", "--only-bundled-plugins",
        ],
        cwd=executable.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    LOG.info("Started OBS for the scheduled scene")


class GiveUp:
    """Unattended streams: what stays broken for `give_up_seconds` (default 5 min) ends the stream.

    The scheduler already tries to fix things meanwhile: it restarts Studio and the game watchdog and shows the
    fallback scene. This only decides when trying has gone on long enough. A recovery resets the clock."""

    def __init__(self, config):
        self.limit = float(config.get("give_up_seconds", 300))
        self.since = None
        self.seen = set()

    def observe(self, now, problems):
        """problems: names of what is broken right now. Returns a reason to end the stream, or None."""
        if not problems or self.limit <= 0:
            self.since, self.seen = None, set()
            return None
        if self.since is None:
            self.since = now
            LOG.warning("Unattended stream problem: %s", ", ".join(problems))
        self.seen.update(problems)
        broken = (now - self.since).total_seconds()
        if broken < self.limit:
            return None
        return f"{', '.join(sorted(self.seen))} still broken after {int(broken // 60)} min"


def studio_problems(url):
    """What Hikari Studio itself reports as failing (GET /api/health beside the avatar page), e.g. ["voice"]
    when she keeps trying to speak on stream and nothing airs. [] when there is no avatar URL or Studio does not
    answer: an unreachable Studio is already reported by the avatar check."""
    if not url:
        return []
    endpoint = urlsplit(url)
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=2)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            return []
        problems = json.loads(response.read(64 * 1024)).get("problems")
        return [str(p)[:40] for p in problems[:8]] if isinstance(problems, list) else []
    except (OSError, HTTPException, ValueError, AttributeError):
        return []
    finally:
        connection.close()


def stream_problems(game_ready, avatar_ok, studio=()):
    out = []
    if not game_ready:
        out.append("game")
    if not avatar_ok:
        out.append("Hikari Studio")
    out.extend(f"Hikari's {p}" for p in studio)
    return out


def notify(config, root, message):
    """Tell the owner what happened: always scheduler-alert.json + the log; also a Discord webhook when
    `notify_webhook` is configured (a webhook URL the owner created; nothing is sent otherwise). Never raises."""
    LOG.error("%s", message)
    try:
        write_json(root / "scheduler-alert.json", {"at": utc_now().isoformat(), "message": message})
    except OSError:
        LOG.warning("Could not write scheduler-alert.json")
    url = config.get("notify_webhook")
    if not url:
        return
    body = json.dumps({"content": f"Hikari stream: {message}"[:1900]}).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": "hikari-scheduler"})
    try:
        with urlopen(request, timeout=10) as response:
            response.read()
    except OSError as error:
        LOG.warning("Webhook notification failed: %s", type(error).__name__)


class Watchdog:
    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.stop_file = root / ".scheduler-watchdog-stop"
        self.process = None
        self.next_start = 0.0

    def start_if_needed(self):
        command = expand(self.config.get("watchdog"))
        if not command or self.process is not None and self.process.poll() is None:
            return
        if time.monotonic() < self.next_start:
            return
        self.next_start = time.monotonic() + 10
        self.stop_file.unlink(missing_ok=True)
        env = {
            **os.environ,
            "HIKARI_GAME_PORT": str(self.config.get("game_port", 27968)),
            "HIKARI_WATCHDOG_PARENT_PID": str(os.getpid()),
            "HIKARI_WATCHDOG_STOP_FILE": str(self.stop_file),
        }
        with (self.root / "scheduler-watchdog.log").open("ab") as log:
            self.process = subprocess.Popen(
                command, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        LOG.info("Started game watchdog")

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.stop_file.touch()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)


class Studio:
    def __init__(self, config, root):
        directory = expand(config.get("studio_directory"))
        self.root = root
        self.directory = (root / directory).resolve() if directory else None
        self.endpoint = urlsplit(config.get("avatar_url", ""))
        self.port = self.endpoint.port
        self.game_port = config.get("game_port", 27968)
        game_log = config.get("game_log")
        if not game_log and config.get("watchdog"):
            game_log = "match-server/legacy/etconsole.log"
        self.game_log = (root / expand(game_log)).resolve() if game_log else None
        self.process = None
        self.next_start = 0.0

    def start_if_needed(self):
        if self.directory is None or self.process is not None and self.process.poll() is None:
            return
        if time.monotonic() < self.next_start:
            return
        self.next_start = time.monotonic() + 10
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                return
        except OSError:
            pass
        env = {**os.environ, "HIKARI_PORT": str(self.port), "HIKARI_STUDIO_DIR": str(self.directory)}
        if self.game_log is not None:
            env.update(HIKARI_GAME_LOG=str(self.game_log), HIKARI_GAME_PORT=str(self.game_port))
        with (self.root / "scheduler-studio.log").open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "server.py"], cwd=self.directory, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        LOG.info("Started Hikari Studio for the avatar source")

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        sockets = subprocess.check_output(
            ["netstat.exe", "-ano", "-p", "TCP"], text=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        address = f"127.0.0.1:{self.port}"
        listener_owned = any(
            len(row) >= 5 and row[1] == address and row[2] == "0.0.0.0:0"
            and row[-1] == str(self.process.pid) for row in map(str.split, sockets.splitlines())
        )
        if listener_owned:
            connection = HTTPConnection("127.0.0.1", self.port, timeout=4)
            try:
                connection.request("POST", "/api/shutdown")
                connection.getresponse().close()
                self.process.wait(timeout=10)
                LOG.info("Stopped scheduler-owned Hikari Studio")
            except (OSError, HTTPException, subprocess.TimeoutExpired):
                LOG.warning("Scheduler-owned Hikari Studio did not shut down cleanly")
            finally:
                connection.close()
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)


@contextlib.contextmanager
def run_lock(path):
    import msvcrt
    with path.open("a+b") as file:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SchedulerError("Another Hikari scheduler is already active") from error
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def run(config, root, obs_path, mode):
    start = instant(config["start"])
    end = start + timedelta(seconds=config.get("duration_seconds", 6 * 3600))
    earliest = start - timedelta(seconds=config.get("prepare_seconds", 120))
    run_id = start.strftime("%Y%m%d-%H%M%SZ")
    journal = root / f"scheduler-{mode}-{run_id}.json"
    stop_marker = root / f"scheduler-{mode}-{run_id}.stop"
    with run_lock(root / "scheduler.lock"):
        state = read_json(journal) if journal.exists() else {}
        if state.get("finished"):
            return
        watchdog = Watchdog(config, root)
        studio = Studio(config, root)
        give_up = GiveUp(config)
        last_launch = 0.0
        last_result = ""
        awake = False
        try:
            while True:
                now = utc_now()
                if (stop_marker.exists() or state.get("gave_up")) and now < end:
                    end = now
                if now < earliest:
                    if end <= now:
                        return
                    time.sleep(min(30, (earliest - now).total_seconds()))
                    continue
                if now >= end and not state.get("acknowledged"):
                    LOG.info("Schedule elapsed without a confirmed start request")
                    return
                if now >= end + timedelta(seconds=END_RETRY_SECONDS) and last_result == "stopping":
                    raise SchedulerError("OBS still reports active output after stop requests")
                if now < end:
                    if not awake:
                        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(
                            ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                        ))
                    studio.start_if_needed()
                    watchdog.start_if_needed()
                game_ok = ready(config, root, utc_now())
                avatar_ok = avatar_ready(config.get("avatar_url"))
                try:
                    with Obs(obs_path) as obs:
                        result = reconcile(
                            obs, config, state, lambda: write_json(journal, state),
                            mode=mode, now=utc_now(), start=start, end=end,
                            game_ready=game_ok and avatar_ok,
                        )
                except (OSError, ObsError, KeyError, ValueError) as error:
                    result = str(error) if isinstance(error, ObsError) else type(error).__name__
                    if now < end and config.get("launch_obs", True) and time.monotonic() >= last_launch:
                        last_launch = time.monotonic() + 15
                        spawn_obs(config)
                    if now >= end + timedelta(seconds=END_RETRY_SECONDS):
                        raise SchedulerError("Could not verify that OBS stopped the scheduled output") from error
                if result != last_result:
                    LOG.info("%s", result)
                    last_result = result
                if result == "owned" and now < end:
                    reported = studio_problems(config.get("avatar_url")) if avatar_ok else []
                    reason = give_up.observe(now, stream_problems(game_ok, avatar_ok, reported))
                    if reason:
                        end = now
                        state["gave_up"] = reason
                        write_json(journal, state)
                        notify(config, root, f"ended the {mode} early: {reason}")
                if result in {"ended", "unowned_at_end", "missed"}:
                    state["finished"] = result
                    write_json(journal, state)
                    return
                if (
                    now >= start + timedelta(seconds=config.get("startup_grace_seconds", 120))
                    and now < end
                    and not state.get("acknowledged")
                ):
                    LOG.warning("Start deadline passed without a ready game and OBS target")
                    return
                time.sleep(POLL_SECONDS)
        finally:
            try:
                watchdog.close()
            finally:
                try:
                    studio.close()
                finally:
                    if awake:
                        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def build_task_xml(config_path, config, user, mode="record"):
    ns = "http://schemas.microsoft.com/windows/2004/02/mit/task"
    task = ET.Element("Task", xmlns=ns, version="1.3")
    registration = ET.SubElement(task, "RegistrationInfo")
    ET.SubElement(registration, "Description").text = f"Hikari Studio scheduled OBS {mode}"
    triggers = ET.SubElement(task, "Triggers")
    trigger = ET.SubElement(triggers, "TimeTrigger")
    first = instant(config["start"]) - timedelta(seconds=config.get("prepare_seconds", 120))
    ET.SubElement(trigger, "StartBoundary").text = first.astimezone().isoformat(timespec="seconds")
    ET.SubElement(trigger, "Enabled").text = "true"
    principals = ET.SubElement(task, "Principals")
    principal = ET.SubElement(principals, "Principal", id="GameDesktop")
    ET.SubElement(principal, "UserId").text = user
    ET.SubElement(principal, "LogonType").text = "InteractiveToken"
    ET.SubElement(principal, "RunLevel").text = "LeastPrivilege"
    settings = ET.SubElement(task, "Settings")
    for tag, value in {
        "MultipleInstancesPolicy": "IgnoreNew",
        "DisallowStartIfOnBatteries": "false",
        "StopIfGoingOnBatteries": "false",
        "StartWhenAvailable": "true",
        "ExecutionTimeLimit": "PT0S",
        "WakeToRun": "true",
    }.items():
        ET.SubElement(settings, tag).text = value
    failure = ET.SubElement(settings, "RestartOnFailure")
    ET.SubElement(failure, "Interval").text = "PT1M"
    ET.SubElement(failure, "Count").text = "3"
    actions = ET.SubElement(task, "Actions", Context="GameDesktop")
    action = ET.SubElement(actions, "Exec")
    ET.SubElement(action, "Command").text = str(Path(sys.executable).with_name("pythonw.exe"))
    ET.SubElement(action, "Arguments").text = subprocess.list2cmdline(
        [str(Path(__file__).resolve()), "--config", str(config_path), "run", "--live" if mode == "stream" else "--record"]
    )
    ET.SubElement(action, "WorkingDirectory").text = str(config_path.parent)
    return ET.tostring(task, encoding="utf-16", xml_declaration=True)


def task_name(config, mode):
    prefix = config.get("task_name", "Hikari Studio")
    return f"{prefix} {mode} {instant(config['start']):%Y%m%d-%H%M%SZ}"


def register(config_path, config, mode):
    start = instant(config["start"])
    first = start - timedelta(seconds=config.get("prepare_seconds", 120))
    if utc_now() >= first:
        raise SchedulerError("Choose a future start beyond the preparation window")
    name = task_name(config, mode)
    user = subprocess.check_output(["whoami"], text=True).strip()
    with tempfile.NamedTemporaryFile(dir=config_path.parent, suffix=".xml", delete=False) as file:
        file.write(build_task_xml(config_path, config, user, mode))
        temporary = Path(file.name)
    try:
        subprocess.run(["schtasks.exe", "/Create", "/TN", name, "/XML", str(temporary)], check=True)
        subprocess.run(["schtasks.exe", "/Query", "/TN", name], check=True)
    finally:
        temporary.unlink(missing_ok=True)


def validate(config, timed, live=False):
    for key in ("profile", "collection", "scene"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise SchedulerError(f"Provide an OBS {key}")
    sources = config.get("required_sources")
    if not isinstance(sources, list) or not sources or not all(isinstance(item, str) for item in sources):
        raise SchedulerError("Provide required source names")
    if not config.get("ready_file"):
        raise SchedulerError("Provide the game's ready heartbeat filename")
    url = config.get("avatar_url")
    if url:
        endpoint = urlsplit(url)
        try:
            port = endpoint.port
        except ValueError:
            port = None
        if (
            endpoint.scheme != "http" or endpoint.hostname not in LOOPBACK or not port
            or endpoint.path != "/obs" or endpoint.query not in ("", "voice=1") or endpoint.fragment
            or endpoint.username is not None or endpoint.password is not None
        ):
            raise SchedulerError("Use Hikari Studio's local http://127.0.0.1:<port>/obs endpoint for the avatar check")
    game_port = config.get("game_port", 27968)
    if type(game_port) is not int or not 1 <= game_port <= 65535:
        raise SchedulerError("game_port must be an integer between 1 and 65535")
    if "game_log" in config and (not isinstance(config["game_log"], str) or not config["game_log"].strip()):
        raise SchedulerError("game_log must be a nonempty path")
    if config.get("studio_directory") and not url:
        raise SchedulerError("Managed Studio requires the local avatar URL")
    if config.get("avatar_source") and config["avatar_source"] not in sources:
        raise SchedulerError("The checked avatar input must be a required OBS source")
    if config.get("fallback_scene") == config["scene"]:
        raise SchedulerError("The fallback and live scenes must have different names")
    give_up = config.get("give_up_seconds", 300)
    if type(give_up) is not int or give_up < 0:
        raise SchedulerError("give_up_seconds must be a whole number of seconds (0 turns it off)")
    hook = config.get("notify_webhook")
    if hook is not None:
        endpoint = urlsplit(str(hook))
        if (endpoint.scheme != "https" or endpoint.hostname not in ("discord.com", "discordapp.com")
                or not endpoint.path.startswith("/api/webhooks/")):
            raise SchedulerError("notify_webhook must be a Discord webhook URL (https://discord.com/api/webhooks/...)")
    if live:
        # A real broadcast names its service, and a Twitch broadcast names the one channel its key must belong to.
        service = config.get("expected_service")
        if not isinstance(service, str) or not service.strip():
            raise SchedulerError("Live mode needs expected_service (the OBS stream service name)")
        broadcaster = str(config.get("expected_twitch_broadcaster_id", ""))
        if service == "Twitch" and not broadcaster.isdigit():
            raise SchedulerError("Live Twitch mode needs expected_twitch_broadcaster_id (numeric channel ID)")
    if timed:
        try:
            instant(config["start"])
        except (KeyError, TypeError, ValueError) as error:
            raise SchedulerError("Provide a scheduled start with an explicit time offset") from error
        for key, default, minimum in (
            ("duration_seconds", 21600, 10), ("prepare_seconds", 120, 0),
            ("startup_grace_seconds", 120, 1), ("ready_max_seconds", 15, 1),
        ):
            value = config.get(key, default)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise SchedulerError(f"{key} must be an integer of at least {minimum}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Schedule a Hikari Studio OBS session. Local recording is the default; --live broadcasts.")
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("check", "validate the configuration offline (no OBS connection)"),
        ("preflight", "connect to OBS and verify profile, collection, scene and sources"),
        ("run", "run one scheduled session now / at its start time"),
        ("register", "register a Windows task that runs this session at its start time"),
        ("stop", "cancel a pending session or stop its scheduler-owned output"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--live", action="store_true",
                             help="real broadcast via the OBS stream service (default: local recording)")
        if name == "preflight":
            command.add_argument("--prepare", action="store_true",
                                 help="switch OBS to the configured profile/collection/scene first")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config_path = args.config.resolve()
    root = config_path.parent
    mode = "stream" if args.live else "record"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(root / "stream-scheduler.log", encoding="utf-8")],
        force=True,
    )
    try:
        config = read_json(config_path)
        validate(config, args.command not in {"preflight", "check"} or "start" in config,
                 live=args.live and args.command != "stop")
        if args.command == "check":
            LOG.info("Configuration valid for %s", "a live broadcast" if args.live else "local recording")
            return 0
        obs_path = Path(config.get("obs_config", Path(os.environ["APPDATA"]) / "obs-studio"
                        / "plugin_config" / "obs-websocket" / "config.json"))
        if args.command == "run":
            run(config, root, obs_path, mode)
        elif args.command == "stop":
            run_id = instant(config["start"]).strftime("%Y%m%d-%H%M%SZ")
            (root / f"scheduler-{mode}-{run_id}.stop").touch()
            LOG.info("Requested schedule cancellation")
        elif args.command == "register":
            with Obs(obs_path) as obs:
                scene_from(obs, config)
                if args.live:
                    verify_service(obs, config)
            register(config_path, config, mode)
        else:
            with Obs(obs_path) as obs:
                scene_from(obs, config, prepare=args.prepare)
                if args.live:
                    verify_service(obs, config)
                video = obs.call("GetVideoSettings")
                LOG.info("OBS target confirmed at %sx%s, %s/%s FPS",
                         video["outputWidth"], video["outputHeight"],
                         video["fpsNumerator"], video["fpsDenominator"])
                LOG.info("OBS outputs active: stream=%s recording=%s",
                         obs.call("GetStreamStatus")["outputActive"],
                         obs.call("GetRecordStatus")["outputActive"])
                LOG.info("Game heartbeat ready: %s", ready(config, root, utc_now()))
                if config.get("avatar_url"):
                    LOG.info("Hikari avatar endpoint ready: %s", avatar_ready(config["avatar_url"]))
    except (OSError, SchedulerError, KeyError, ValueError) as error:
        detail = str(error) if isinstance(error, SchedulerError) else type(error).__name__
        LOG.error("%s", detail)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
