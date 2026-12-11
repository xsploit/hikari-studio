"""Local ET: Legacy game adapter. Model output can only select an advertised objective."""

import asyncio
import base64
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import time

from websockets.asyncio.client import connect

from modules.match_context import format_map_name, match_state


OBJECTIVE = re.compile(r"^[A-Z][A-Z0-9]*_[A-Za-z0-9_]{1,56}$")
MAP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
MARKER = re.compile(
    r"HIKARI_GAME_(BEGIN|END|MAPPHASE|MAP|ACTUAL|OPTION|SELECTED|STEERING|TEAM|SUPPORT|PHASE|ROLE_PENDING|ROLE_LATCHED|SKILL|STYLE|DANGER|MOUNTED|DETOUR_DIAG|DETOUR|HAZARD)(?![A-Z0-9_])[ \t]*([^\r\n]*)"
)
PLAYSTYLES = ("aggressive", "normal", "careful")
VALID_ROLES = frozenset({"ROLE_Soldier", "ROLE_Medic", "ROLE_Engineer", "ROLE_FieldOps", "ROLE_CovertOps"})
_INT_TOK = re.compile(r"^-?\d{1,3}$")
_NUM_TOK = re.compile(r"^-?\d{1,5}(?:\.\d{1,4})?$")
_DANGER_LINE = re.compile(r"^-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+\d{1,3}$")
_DETOUR_ID = re.compile(r"^DETOUR_[A-Za-z0-9_]{1,48}$")
_DETOUR_STATUS = re.compile(r"^(?:active|reached|timeout|interrupted|no_path|aborted_[a-z0-9_]{1,32}|yield_dodge[a-z0-9_]{0,32})$")
_DETOUR_DIAG_LINE = re.compile(r"^([a-z0-9_]{1,32})\s+([a-z0-9_]{1,40})\s+(\d{1,3})\s+(\d{1,4})$")
_MAP_PHASE = re.compile(r"^[a-z0-9_]{1,40}$")
_REFUSE_REASON = re.compile(r"^[a-z0-9_]{1,48}$")
GAME_VISION_SOURCE = "ET Legacy - Game"
OBJECTIVE_LABELS: dict[str, str] = {
    "BUILD_Tank": "repair the tank",
    "ESCORT_tank": "escort the tank",
    "MOUNT_tank": "man the tank turret",
    "BUILD_Command_Post": "build the command post",
    "PLANT_Tank_Barrier_1": "clear the first tank barrier",
    "PLANT_Tank_Barrier_2": "clear the second tank barrier",
    "BUILD_Truck": "repair the truck",
    "ESCORT_truck": "escort the truck",
    "PLANT_Truck_Barrier_1": "clear the first truck barrier",
    "PLANT_Truck_Barrier_2": "clear the second truck barrier",
    "RIDE_truck": "ride the truck",
    "DETOUR_depotflank": "flank east of depot",
    "DETOUR_depotgate": "flank west depot gate",
    "DETOUR_bridge_east": "flank east bridge overpass",
    "DETOUR_cp_stairs": "flank command post stairs",
    "DETOUR_bank_west": "flank bank west stairs",
    "DETOUR_bank_south": "flank bank south stairs",
    "ROLE_Soldier": "switch to Soldier on next respawn",
    "ROLE_Engineer": "switch to Engineer on next respawn",
    "ROLE_Medic": "switch to Medic on next respawn",
    "ROLE_FieldOps": "switch to Field Ops on next respawn",
    "ROLE_CovertOps": "switch to Covert Ops on next respawn",
    "CALLOUT_Medic": "call for medic",
    "CALLOUT_Ammo": "call for ammo",
    "stock": "follow the default team objective",
}


@dataclass(frozen=True, slots=True)
class GameActionResult:
    """Narrow typed engine acknowledgment for one hikari_choose request."""
    goal: str
    accepted: bool
    nonce: str
    reason: str = ""
    map_id: str = ""

    def to_dict(self) -> dict:
        out = {"goal": self.goal, "accepted": self.accepted, "reason": self.reason}
        if self.map_id:
            out["map_id"] = self.map_id
        return out


def objective_label(goal_id: str | None, options: dict[str, str] | None = None) -> str:
    if not goal_id:
        return ""
    if options and goal_id in options:
        return str(options[goal_id])
    return OBJECTIVE_LABELS.get(goal_id, goal_id.replace("_", " ").lower())


def coarse_sector(pos: object, grid: float = 512.0) -> str | None:
    """Coarse ~512-unit sector tag for internal Decider danger tracking only (never exact coordinates)."""
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        return None
    try:
        gx = int(math.floor(float(pos[0]) / grid))
        gy = int(math.floor(float(pos[1]) / grid))
    except (TypeError, ValueError):
        return None
    ew = f"e{gx}" if gx >= 0 else f"w{abs(gx)}"
    ns = f"n{gy}" if gy >= 0 else f"s{abs(gy)}"
    return f"sector_{ew}_{ns}"


class EtLegacyGame:
    def __init__(self, log: Path, port: int) -> None:
        self.log = log
        self.port = port
        self.config = log.with_name("hikari_stream.cfg")
        self.expected_server = "HikariGoldRushStream"
        self.last_load = float("-inf")

    def packet(self, command: str, wait: bool = False) -> str:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.45)
            sock.connect(("127.0.0.1", self.port))
            sock.send(b"\xff\xff\xff\xff" + command.encode("ascii"))
            if wait:
                return sock.recv(8192).decode("ascii", "ignore")
        return ""

    def rcon(self, command: str) -> None:
        config = self.config.read_text(encoding="ascii")
        auth = re.search(r'^set rconPassword "([a-f0-9]{32})"$', config, re.M)
        if not auth:
            raise ValueError("Local match authentication unavailable")
        self.packet(f"rcon {auth.group(1)} {command}")

    def roster_info(self) -> tuple[int, set[str], str]:
        response = self.packet("getstatus", wait=True).splitlines()
        if len(response) < 2 or response[0] != "statusResponse":
            return 0, set(), ""
        parts = response[1].strip("\\").split("\\")
        state = dict(zip(parts[::2], parts[1::2]))
        mapname = str(state.get("mapname") or "").strip().lower()
        if state.get("sv_hostname") != self.expected_server or not MAP_NAME.fullmatch(mapname):
            return 0, set(), ""
        return int(state["sv_maxclients"]), {line.split('"')[1] for line in response[2:] if '"' in line}, mapname

    def roster(self) -> tuple[int, set[str]]:
        slots, names, _ = self.roster_info()
        return slots, names

    def tail(self) -> str:
        with self.log.open("rb") as file:
            length = file.seek(0, 2)
            file.seek(max(0, length - 32768))
            return file.read().decode("ascii", "ignore")

    def snapshot(self) -> dict:
        try:
            slots, roster, mapname = self.roster_info()
            facts = match_state(self.log, map_name=mapname)
            if not facts or "Hikari" not in roster:
                return {}
            spectator = "HikariObserver" in roster
            facts.update(bot_count=len(roster) - int(spectator), player_slots=slots,
                         spectator_connected=spectator, map_id=mapname, options={}, options_complete=False)
            nonce = "req" + secrets.token_hex(8)
            self.rcon(f"bot hikari_state {nonce}")
            deadline = time.monotonic() + 0.8
            while time.monotonic() < deadline:
                inside = False
                for kind, raw in MARKER.findall(self.tail()):
                    value = raw.strip()
                    if kind == "BEGIN":
                        inside = value == nonce
                    elif kind == "END" and value == nonce and inside:
                        facts["options_complete"] = True
                        return facts
                    elif inside and kind == "MAP" and MAP_NAME.fullmatch(value):
                        facts["map_id"] = value.lower()
                        facts["map"] = format_map_name(value)
                    elif inside and kind == "MAPPHASE" and _MAP_PHASE.fullmatch(value):
                        facts["map_phase"] = value
                    elif inside and kind in ("ACTUAL", "SELECTED") and OBJECTIVE.fullmatch(value):
                        facts["current_goal" if kind == "ACTUAL" else "preferred_goal"] = value
                    elif inside and kind == "STEERING":
                        facts["steering_ready"] = value == "ready"
                    elif inside and kind == "TEAM" and re.fullmatch(r"\d+\s+\d+\s+[01]", value):
                        engineers, wounded, needed = map(int, value.split())
                        facts.update(other_engineers=engineers, teammates_needing_help=wounded,
                                     engineering_needed=bool(needed))
                    elif inside and kind == "SUPPORT" and re.fullmatch(r"\d+\s+[01]\s+\d+", value):
                        medics, nearby, fieldops = map(int, value.split())
                        facts.update(allied_medics=medics, nearby_medic=bool(nearby), allied_fieldops=fieldops)
                    elif inside and kind == "PHASE" and re.fullmatch(r"[A-Za-z ]{1,24}", value):
                        facts["game_state"] = value
                    elif inside and kind == "ROLE_PENDING" and value in VALID_ROLES:
                        facts["pending_role"] = value.removeprefix("ROLE_")
                    elif inside and kind == "ROLE_LATCHED" and value in VALID_ROLES:
                        facts["latched_role"] = value.removeprefix("ROLE_")
                    elif inside and kind == "SKILL":
                        parts = value.split()
                        if len(parts) == 1 and _INT_TOK.fullmatch(parts[0]):
                            facts["bot_skill"] = int(parts[0])
                        elif len(parts) >= 5 and all(tok == "null" or _NUM_TOK.fullmatch(tok) for tok in parts[:5]):
                            aim = int(parts[0]) if _INT_TOK.fullmatch(parts[0]) else None
                            profile = int(parts[1]) if _INT_TOK.fullmatch(parts[1]) else None
                            move = int(parts[2]) if _INT_TOK.fullmatch(parts[2]) else (
                                float(parts[2]) if _NUM_TOK.fullmatch(parts[2]) else None)
                            reaction = float(parts[3]) if _NUM_TOK.fullmatch(parts[3]) else None
                            fov = float(parts[4]) if _NUM_TOK.fullmatch(parts[4]) else None
                            primary = aim if aim is not None else profile
                            if primary is not None:
                                facts["bot_skill"] = primary
                            sp = {k: v for k, v in (
                                ("aim", aim), ("profile", profile), ("move", move),
                                ("reaction_sec", reaction), ("fov", fov),
                            ) if v is not None}
                            if sp:
                                facts["skill_profile"] = sp
                    elif inside and kind == "STYLE" and value in PLAYSTYLES:
                        facts["playstyle"] = value
                    elif inside and kind == "DANGER" and _DANGER_LINE.fullmatch(value):
                        xs, ys, cnt_s = value.split()
                        sec = coarse_sector((float(xs), float(ys)))
                        cnt = int(cnt_s)
                        if sec and cnt >= 1:
                            dangers = facts.setdefault("native_danger_sectors", [])
                            existing = next((d for d in dangers if d["sector"] == sec), None)
                            if existing is not None:
                                existing["deaths"] = max(existing["deaths"], cnt)
                            elif len(dangers) < 4:
                                dangers.append({"sector": sec, "deaths": cnt})
                    elif inside and kind == "MOUNTED" and value in ("0", "1"):
                        facts["mounted"] = value == "1"
                    elif inside and kind == "DETOUR":
                        parts = value.split()
                        if len(parts) >= 2 and _DETOUR_ID.fullmatch(parts[0]) and _DETOUR_STATUS.fullmatch(parts[1]):
                            det: dict = {"id": parts[0], "status": parts[1]}
                            if len(parts) >= 3 and re.fullmatch(r"\d{1,6}(?:\.\d{1,2})?", parts[2]):
                                det["distance"] = int(round(float(parts[2])))
                            facts["detour"] = det
                    elif inside and kind == "DETOUR_DIAG":
                        m_diag = _DETOUR_DIAG_LINE.fullmatch(value)
                        if m_diag:
                            facts["detour_diag"] = {
                                "stage": m_diag.group(1),
                                "reason": m_diag.group(2),
                                "danger_deaths": int(m_diag.group(3)),
                                "map_deaths": int(m_diag.group(4)),
                            }
                    elif inside and kind == "HAZARD" and re.fullmatch(r"[A-Za-z0-9_:-]{1,64}", value):
                        label = value.replace("_", " ").strip()
                        hazards = facts.setdefault("hazard_sectors", [])
                        if label and label not in hazards and len(hazards) < 4:
                            hazards.append(label)
                    elif inside and kind == "OPTION":
                        name, _, label = value.partition(" ")
                        if OBJECTIVE.fullmatch(name) and re.fullmatch(r"[a-z0-9_]{1,80}", label):
                            facts["options"][name] = label.replace("_", " ")
                time.sleep(0.08)
            if time.monotonic() - self.last_load > 20:
                self.last_load = time.monotonic()
                self.rcon("bot script_runfile hikari_game_plugin.gm")
            return {**facts, "options": {}, "steering_ready": False}
        except (OSError, KeyError, ValueError):
            return {}

    def apply_with_ack(self, goal: str, map_id: str | None = None) -> GameActionResult:
        clean_map = str(map_id or "").strip().lower()
        if clean_map and not MAP_NAME.fullmatch(clean_map):
            clean_map = ""
        try:
            if goal != "stock" and not OBJECTIVE.fullmatch(goal):
                return GameActionResult(goal=str(goal), accepted=False, nonce="", reason="invalid_goal", map_id=clean_map)
            _, roster = self.roster()
            if "Hikari" not in roster:
                return GameActionResult(goal=goal, accepted=False, nonce="", reason="hikari_absent", map_id=clean_map)
            nonce = "req" + secrets.token_hex(8)
            cmd = f"bot hikari_choose {goal} {nonce}" + (f" {clean_map}" if clean_map else "")
            self.rcon(cmd)
            refuse_re = re.compile(rf"HIKARI_GAME_REFUSED\s+{re.escape(nonce)}\s+{re.escape(goal)}\s+([a-z0-9_]{{1,48}})")
            deadline = time.monotonic() + 0.8
            while time.monotonic() < deadline:
                tail = self.tail()
                if f"HIKARI_GAME_ACCEPTED {nonce} {goal}" in tail:
                    return GameActionResult(goal=goal, accepted=True, nonce=nonce, reason="accepted", map_id=clean_map)
                ref = refuse_re.search(tail)
                if ref and _REFUSE_REASON.fullmatch(ref.group(1)):
                    return GameActionResult(goal=goal, accepted=False, nonce=nonce, reason=ref.group(1), map_id=clean_map)
                time.sleep(0.08)
            return GameActionResult(goal=goal, accepted=False, nonce=nonce, reason="ack_timeout", map_id=clean_map)
        except (OSError, ValueError):
            return GameActionResult(goal=str(goal), accepted=False, nonce="", reason="transport_error", map_id=clean_map)

    def apply(self, goal: str, map_id: str | None = None) -> bool:
        return self.apply_with_ack(goal, map_id=map_id).accepted

    def set_style(self, style: str) -> bool:
        """Send Hikari's playstyle (health floor for her boosted objective); the next snapshot confirms it."""
        if style not in PLAYSTYLES:
            return False
        try:
            self.rcon(f"bot hikari_style {style}")
            return True
        except (OSError, ValueError):
            return False

    def fill(self, facts: dict) -> None:
        missing = facts.get("player_slots", 0) - facts.get("bot_count", 0) - 1
        if facts.get("spectator_connected") and 0 < missing < 32:
            try:
                self.rcon(f"bot ab {min(missing, 6)}")
            except (OSError, ValueError):
                pass


async def _obs_request(ws, request_type: str, request_id: str, request_data: dict | None = None) -> dict:
    payload = {"requestType": request_type, "requestId": request_id}
    if request_data:
        payload["requestData"] = request_data
    await ws.send(json.dumps({"op": 6, "d": payload}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("op") == 7 and (msg.get("d") or {}).get("requestId") == request_id:
            return msg.get("d") or {}


async def _obs_connect(config_path: Path | None = None):
    path = config_path or (Path(os.environ["APPDATA"]) / "obs-studio/plugin_config/obs-websocket/config.json")
    config = json.loads(path.read_text(encoding="utf8"))
    ws = await connect(f'ws://127.0.0.1:{int(config["server_port"])}')
    hello = json.loads(await ws.recv())["d"]
    identify = {"rpcVersion": 1, "eventSubscriptions": 0}
    if (auth := hello.get("authentication")):
        digest = hashlib.sha256((config["server_password"] + auth["salt"]).encode()).digest()
        secret = base64.b64encode(digest).decode()
        proof = hashlib.sha256((secret + auth["challenge"]).encode()).digest()
        identify["authentication"] = base64.b64encode(proof).decode()
    await ws.send(json.dumps({"op": 1, "d": identify}))
    if json.loads(await ws.recv()).get("op") != 2:
        await ws.close()
        return None
    return ws


async def obs_output_live() -> bool | None:
    try:
        async with asyncio.timeout(1.5):
            ws = await _obs_connect()
            if ws is None:
                return None
            async with ws:
                resp = await _obs_request(ws, "GetStreamStatus", "live")
                data = resp.get("responseData") or {}
                return bool(data.get("outputActive") and not data.get("outputReconnecting"))
    except Exception:
        return None


async def obs_game_screenshot(*, width: int = 640, height: int = 360, quality: int = 60,
                              timeout: float = 1.8, config_path: Path | None = None) -> dict:
    """Capture only the fixed 'ET Legacy - Game' OBS source when actively showing; never desktop or program output."""
    try:
        async with asyncio.timeout(max(0.2, min(4.0, float(timeout)))):
            ws = await _obs_connect(config_path=config_path)
            if ws is None:
                return {"ok": False, "reason": "auth_failed"}
            async with ws:
                active = await _obs_request(ws, "GetSourceActive", "active", {"sourceName": GAME_VISION_SOURCE})
                active_data = active.get("responseData") or {}
                if not active_data.get("videoShowing"):
                    return {"ok": False, "reason": "source_inactive"}
                shot = await _obs_request(ws, "GetSourceScreenshot", "shot", {
                    "sourceName": GAME_VISION_SOURCE,
                    "imageFormat": "jpg",
                    "imageWidth": max(160, min(960, int(width))),
                    "imageHeight": max(90, min(540, int(height))),
                    "imageCompressionQuality": max(30, min(85, int(quality))),
                })
                img = str((shot.get("responseData") or {}).get("imageData") or "").strip()
                if not img.startswith("data:image/"):
                    return {"ok": False, "reason": "empty_image"}
                return {"ok": True, "source": GAME_VISION_SOURCE, "dataUrl": img}
    except Exception as exc:
        return {"ok": False, "reason": exc.__class__.__name__}
