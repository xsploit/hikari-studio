"""Own one local ET: Legacy objective rotation and its OBS spectator window.

Writes <state-dir>/game-ready.json, the heartbeat stream_scheduler.py waits for. Windows only at runtime.
Needs an ET: Legacy install (--et-install) and an Omni-Bot install with the Hikari adapters applied
(--omnibot-path, see omnibot/install_omnibot_adapters.py). The server binds 127.0.0.1 only.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time
import zipfile

HERE = Path(__file__).resolve().parent
DEFAULT_INSTALL = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ETLegacy"
PREFIX = b"\xff\xff\xff\xff"
PLAYER_SLOTS = 20                 # 19 Omni-Bot players (Hikari included) + HikariObserver
HOSTNAME = "HikariGoldRushStream"  # unchanged: Studio, scheduler and verify scripts key on it
# Stock objective maps, played in this order by the native nextmap chain.
ROTATION = ("goldrush", "oasis", "battery", "radar", "fueldump", "railgun")
TRANSITION_HOLD = 120.0           # intermission + map load keep the shared ready heartbeat true this long
MAP_SETTLE = 20.0                 # after a map change, clients are still reconnecting: no roster repair
NEXTMAP_REARM = 30.0              # re-arm native nextmap (a map load or map_restart resets it)
STUCK_INTERMISSION = 150.0        # only then is the native rotation advanced by hand (`vstr nextmap`)
GS_PLAYING, GS_WARMUP_COUNTDOWN, GS_WARMUP, GS_INTERMISSION = 0, 1, 2, 3


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    for attempt in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.04 * (attempt + 1))


def udp(port, text, response=False):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(.6)
        sock.connect(("127.0.0.1", port))
        sock.send(PREFIX + text.encode("ascii"))
        if response:
            try:
                return sock.recv(8192).decode("utf-8", "replace")
            except OSError:
                return ""


def status(port):
    """-> (serverinfo, unique player names, player line count) or None."""
    lines = udp(port, "getstatus", response=True).splitlines()
    if len(lines) < 2 or lines[0] != "�" * 4 + "statusResponse":
        return None
    fields = lines[1].strip("\\").split("\\")
    players = [line.split('"')[1] for line in lines[2:] if '"' in line]
    return dict(zip(fields[::2], fields[1::2])), set(players), len(players)


def installed_rotation(install, nav):
    """Keep only rotation maps whose BSP ships in an installed pk3 and whose Omni-Bot nav (.way + .gm) exists."""
    bsps = set()
    for pak in sorted([*(install / "etmain").glob("*.pk3"), *(install / "legacy").glob("*.pk3")]):
        try:
            with zipfile.ZipFile(pak) as archive:
                bsps.update(name.lower() for name in archive.namelist()
                            if name.lower().startswith("maps/") and name.lower().endswith(".bsp"))
        except (OSError, zipfile.BadZipFile):
            continue
    maps = []
    for name in ROTATION:
        missing = [what for what, ok in (("bsp", f"maps/{name}.bsp" in bsps),
                                         ("way", (nav / f"{name}.way").is_file()),
                                         ("nav", (nav / f"{name}.gm").is_file())) if not ok]
        if missing:
            print(f"rotation: skipping {name} (missing {', '.join(missing)})", flush=True)
        else:
            maps.append(name)
    if not maps or maps[0] != ROTATION[0]:
        raise RuntimeError(f"{ROTATION[0]} is not installed with Omni-Bot navigation")
    print("rotation: " + " -> ".join(maps), flush=True)
    return tuple(maps)


def cvars(**settings):
    return [part for name, value in settings.items() for part in ("+set", name, str(value))]


def terminate(child):
    if child and child.poll() is None:
        child.terminate()
        child.wait(timeout=8)


class Match:
    def __init__(self, port, state_dir, *, omnibot, observer=True, install=DEFAULT_INSTALL):
        self.port = port
        self.install = Path(install)
        self.omnibot = Path(omnibot)
        if not (self.omnibot / "et" / "scripts" / "hikari_game_plugin.gm").is_file():
            raise RuntimeError("Hikari Omni-Bot adapters missing: run omnibot/install_omnibot_adapters.py first")
        self.state_dir = Path(state_dir)
        self.use_observer = observer
        self.server_home = self.state_dir / "match-server"
        self.client_home = self.state_dir / "match-observer"
        legacy = self.server_home / "legacy"
        legacy.mkdir(parents=True, exist_ok=True)
        self.client_home.mkdir(exist_ok=True)
        self.config = legacy / "hikari_stream.cfg"
        self.telemetry = legacy / "hikari_telemetry.lua"
        self.server_log = legacy / "etconsole.log"
        self.ready = self.state_dir / "game-ready.json"
        self.server = self.observer = None
        self.retried_map = None
        self.secret = secrets.token_hex(16)
        self.rotation = installed_rotation(self.install, self.omnibot / "et" / "nav")
        self.next_of = dict(zip(self.rotation, self.rotation[1:] + self.rotation[:1]))
        # Native ET semantics: ExitLevel runs `vstr nextmap`. Each entry loads its map and then points nextmap at
        # the following one; the watchdog re-arms nextmap because a map load / map_restart resets it.
        chain = "".join(f'set match_{name} "map {name} ; set nextmap vstr match_{self.next_of[name]}"\n'
                        for name in self.rotation)
        self.config.write_text(
            f'set rconPassword "{self.secret}"\n'
            'set g_gametype 2\nset g_minGameClients 0\nset g_doWarmup 0\n' + chain, encoding="ascii")
        lua = (HERE / "match_telemetry.lua").read_text(encoding="utf-8-sig")
        self.telemetry.write_text(lua, encoding="utf-8")

    def spawn(self, exe, args, label):
        command = [str(self.install / exe), *args]
        if exe == "etlded.exe":
            # ET redraws its Win32 console on every print. Redirected handles can crash
            # WriteConsoleOutput. Keep the hidden console and use ET's own etconsole.log.
            child = subprocess.Popen(command, cwd=self.install, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            with (self.state_dir / (label + ".log")).open("ab") as log:
                child = subprocess.Popen(command, cwd=self.install, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
        print(f"{label} started pid={child.pid}", flush=True)
        return child

    def launch_server(self, start=None):
        start = start if start in self.next_of else self.rotation[0]
        self.starting_map = start
        terminate(self.observer)
        terminate(self.server)
        if status(self.port) is not None:
            raise RuntimeError("Match port is already in use")
        if self.server_log.exists():
            archive = self.server_log.with_name(f"etconsole-{time.time_ns()}.log")
            self.server_log.rename(archive)
        args = cvars(fs_basepath=self.install, fs_homepath=self.server_home, fs_game="legacy",
                     dedicated=1, net_ip="127.0.0.1", net_port=self.port, net_enabled=1,
                     sv_maxclients=PLAYER_SLOTS, sv_pure=0, sv_fps=40, omnibot_enable=1, omnibot_path=self.omnibot,
                     sv_hostname=HOSTNAME, g_gametype=2, logfile=2)
        self.server = self.spawn("etlded.exe",
                                 [*args, "+exec", self.config.name, "+set", "lua_modules",
                                  self.telemetry.name, "+map", start], "game-server")
        self.observer = None
        self.server_started = time.monotonic()
        self.last_rcon = self.last_observer_launch = 0
        self.initialized = False
        self.restarted_at = 0.0
        self.last_telemetry_sample = None
        self.last_telemetry_at = 0.0
        self.map = None
        self.map_since = self.server_started
        self.map_changes = getattr(self, "map_changes", 0)
        self.server_restarts = getattr(self, "server_restarts", -1) + 1
        self.transition_until = 0.0
        self.last_steady = 0.0
        self.armed_for = None
        self.armed_at = 0.0
        self.intermission_since = None
        self.warmup_since = None
        self.last_forced = 0.0

    def launch_observer(self):
        terminate(self.observer)
        args = cvars(fs_basepath=self.install, fs_homepath=self.client_home, fs_game="legacy",
                     r_fullscreen=0, r_mode=-1, r_customwidth=1920, r_customheight=1080,
                     com_maxfps=120, snaps=40, name="HikariObserver", logfile=2, s_volume=.40)
        self.observer = self.spawn("etl.exe", [*args, "+connect", f"127.0.0.1:{self.port}"],
                                   "game-observer")
        self.last_observer_launch = time.monotonic()

    def rcon(self, command):
        udp(self.port, f"rcon {self.secret} {command}")
        self.last_rcon = time.monotonic()

    def observer_alive(self):
        return not self.use_observer or bool(self.observer and self.observer.poll() is None)

    def game_telemetry(self, mapname):
        """-> (fresh, gamestate | None). gamestate only counts when the Lua sample names the current map."""
        try:
            with self.server_log.open("rb") as file:
                end = file.seek(0, 2)
                file.seek(max(0, end - 65536))
                tail = file.read()
        except OSError:
            return False, None
        gamestate = None
        for _time, name, state in re.findall(
            rb"(?m)^\s*\d+ HIKARI_EVENT map_state time=(\d+) map=([a-z0-9_]+) state=(-?\d+)", tail
        ):
            gamestate = int(state) if name.decode("ascii") == mapname else None
        samples = {}
        for timestamp, event in re.findall(
            rb"(?m)^\s*(\d+) HIKARI_EVENT (player_position|spectator_follow) ", tail
        ):
            samples[event] = int(timestamp)
        wanted = {b"player_position", b"spectator_follow"} if self.use_observer else {b"player_position"}
        if set(samples) < wanted or (self.use_observer and
                                    abs(samples[b"player_position"] - samples[b"spectator_follow"]) > 12000):
            return False, gamestate
        sample = tuple(samples[event] for event in sorted(wanted))
        now = time.monotonic()
        if sample != self.last_telemetry_sample:
            self.last_telemetry_sample = sample
            self.last_telemetry_at = now
        return now - self.last_telemetry_at <= 12, gamestate

    def in_transition(self, now):
        return now < self.transition_until and self.last_steady > 0 and now - self.last_steady <= TRANSITION_HOLD

    def report(self, ready, phase, **extra):
        return {"ready": bool(ready), "phase": phase, "map": self.map, "rotation": list(self.rotation),
                "next_map": self.next_of.get(self.map), **extra}

    def keep_observer(self, now, names):
        if not self.use_observer:
            return
        if not self.observer or self.observer.poll() is not None:
            if now - self.last_observer_launch > 3:
                self.launch_observer()
        elif names is not None and "HikariObserver" not in names:
            if now - self.last_observer_launch > (60 if self.in_transition(now) else 25):
                self.launch_observer()

    def recover_server(self, reason):
        current = self.map if self.map in self.next_of else self.starting_map
        following = self.next_of[current]
        if following != current and (self.intermission_since is not None or self.retried_map == current):
            print(f"{reason} on {current}; advancing rotation to {following}", flush=True)
            self.retried_map = None
            self.launch_server(following)
        else:
            print(f"{reason} on {current}; restarting {current}", flush=True)
            self.retried_map = current
            self.launch_server(current)
        return self.report(False, "restarting")

    def tick(self):
        now = time.monotonic()
        exit_code = self.server.poll()
        if exit_code is not None:
            return self.recover_server(f"game server exited (code {exit_code})")
        current = status(self.port)
        if not current or current[0].get("sv_hostname") != HOSTNAME:
            if self.in_transition(now):          # a map load briefly stops answering getstatus
                self.keep_observer(now, None)
                return self.report(self.observer_alive(), "transition")
            if now - self.server_started > 25 and now - self.last_steady > TRANSITION_HOLD:
                return self.recover_server("game server stopped answering")
            return self.report(False, "starting")
        fields, names, count = current
        mapname = fields.get("mapname", "").lower()
        if mapname != self.map:
            if self.map is not None:             # native rotation (or an off-list load): clients reconnect now
                self.map_changes += 1
                if mapname in self.next_of:
                    self.retried_map = None
                self.transition_until = max(self.transition_until, now + 60)
                print(f"map changed {self.map} -> {mapname}", flush=True)
            self.map, self.map_since, self.armed_for = mapname, now, None
            self.intermission_since = self.warmup_since = None
        if mapname not in self.next_of:
            # Only a map outside the allowlist is redirected; the native rotation never takes this path.
            if now - self.map_since > MAP_SETTLE and now - self.last_rcon > 10:
                self.rcon(f"vstr match_{self.rotation[0]}")
            return self.report(False, "off_rotation")
        if not self.initialized:
            # Complete the warmup transition before any Omni-Bot clients join.
            self.rcon("map_restart 0 0")
            self.initialized = True
            self.restarted_at = now
            self.armed_for = None
            return self.report(False, "starting")

        fresh, gamestate = self.game_telemetry(mapname)
        if gamestate == GS_INTERMISSION:
            self.intermission_since = self.intermission_since or now
            if now - self.intermission_since <= STUCK_INTERMISSION:
                self.transition_until = max(self.transition_until, now + TRANSITION_HOLD)
            elif now - self.last_forced > 60:
                print("intermission stuck: advancing native rotation", flush=True)
                self.rcon("vstr nextmap")
                self.last_forced = now
        else:
            self.intermission_since = None
        if gamestate in (GS_WARMUP, GS_WARMUP_COUNTDOWN):
            self.warmup_since = self.warmup_since or now
            if now - self.warmup_since > 30 and now - self.last_forced > 60:
                self.rcon("map_restart 0 0")
                self.restarted_at = self.last_forced = now
                self.armed_for = None
        else:
            self.warmup_since = None

        # Arm native nextmap only while the round is playing on a map the telemetry confirms: a map cannot change
        # mid-round, so this can never overwrite the pointer the native chain just set for the following map.
        playing = gamestate == GS_PLAYING or (gamestate is None and now - self.map_since > 45)
        if (gamestate == GS_PLAYING and now - self.restarted_at > 3
                and (self.armed_for != mapname or now - self.armed_at > NEXTMAP_REARM)):
            self.rcon(f'set nextmap "vstr match_{self.next_of[mapname]}"')
            self.armed_for, self.armed_at = mapname, now

        # Roster: hold what survived the map change; repair only once the new round is settled.
        settled = playing and now - self.map_since >= MAP_SETTLE and not self.in_transition(now)
        target = PLAYER_SLOTS if self.use_observer else PLAYER_SLOTS - 1
        if settled and "Hikari" not in names and now - self.last_rcon > 6:
            self.rcon("bot hikari_add")
        required = {"Hikari", "HikariObserver"} if self.use_observer else {"Hikari"}
        missing = target - count
        if settled and required <= names and missing > 0 and now - self.last_rcon > 6:
            self.rcon(f"bot ab {min(missing, PLAYER_SLOTS - 2)}")
        self.keep_observer(now, names)

        steady = required <= names and count >= 4 and fresh
        if steady:
            self.last_steady = now
            if gamestate != GS_INTERMISSION and now - self.map_since > MAP_SETTLE:
                self.transition_until = 0.0
        hold = not steady and self.in_transition(now) and self.observer_alive()
        phase = ("intermission" if gamestate == GS_INTERMISSION
                 else "warmup" if steady and gamestate in (GS_WARMUP, GS_WARMUP_COUNTDOWN)
                 else "playing" if steady else "transition" if hold else "starting")
        return self.report(steady or hold, phase, players=count, target_players=target,
                           bots=count - int("HikariObserver" in names), hikari="Hikari" in names,
                           observer="HikariObserver" in names, telemetry_fresh=fresh, gamestate=gamestate,
                           nextmap_armed=self.armed_for == mapname, map_changes=self.map_changes,
                           server_restarts=self.server_restarts)

    def shutdown(self):
        self.ready.unlink(missing_ok=True)
        terminate(self.observer)
        if self.server and self.server.poll() is None:
            try:
                self.rcon("quit")
                self.server.wait(timeout=4)
            except subprocess.TimeoutExpired:
                terminate(self.server)


def parent_alive(pid):
    if not pid:
        return True
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=os.getenv("HIKARI_GAME_PORT", "27968"))
    parser.add_argument("--start-map", choices=ROTATION, default="oasis", help="First map in a new server session")
    parser.add_argument("--seconds", type=int, default=0,
                        help="Limit runtime for a local smoke test")
    parser.add_argument("--state-dir", type=Path, default=Path.cwd(),
                        help="Server/observer homes, logs and ready file (isolated tests use a temp folder)")
    parser.add_argument("--omnibot-path", type=Path, default=os.environ.get("HIKARI_OMNIBOT_PATH") or None,
                        required=not os.environ.get("HIKARI_OMNIBOT_PATH"),
                        help="Omni-Bot install with the Hikari adapters (or set HIKARI_OMNIBOT_PATH)")
    parser.add_argument("--et-install", type=Path, default=os.environ.get("ETLEGACY_PATH") or DEFAULT_INSTALL,
                        help="ET: Legacy install folder holding etlded.exe/etl.exe (or set ETLEGACY_PATH)")
    parser.add_argument("--no-observer", action="store_true",
                        help="Isolated test: no spectator window (keeps OBS window capture untouched)")
    args = parser.parse_args()
    stop_file = os.environ.get("HIKARI_WATCHDOG_STOP_FILE")
    parent = int(os.environ.get("HIKARI_WATCHDOG_PARENT_PID", "0"))
    end = time.monotonic() + args.seconds if args.seconds else float("inf")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    match = Match(args.port, args.state_dir, observer=not args.no_observer, omnibot=args.omnibot_path,
                  install=args.et_install)
    previous = None
    try:
        match.launch_server(args.start_map)
        while time.monotonic() < end and parent_alive(parent):
            if stop_file and Path(stop_file).exists():
                break
            state = match.tick()
            atomic_json(match.ready, {**state, "server_pid": match.server.pid,
                                      "observer_pid": match.observer.pid if match.observer else None})
            if (state["ready"], state["phase"]) != previous:
                print(f"game ready={state['ready']} phase={state['phase']} map={state['map']}", flush=True)
                previous = state["ready"], state["phase"]
            time.sleep(2)
    finally:
        match.shutdown()


if __name__ == "__main__":
    main()
