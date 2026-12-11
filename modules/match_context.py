"""Read the current ET: Legacy match from the local server's telemetry."""

import json
import os
from pathlib import Path
import re
import time
from collections import deque
from urllib.parse import unquote

from modules.et_means_of_death import describe as describe_death, is_world


CLASSES = {0: "Soldier", 1: "Medic", 2: "Engineer", 3: "Field Ops", 4: "Covert Ops"}
TEAMS = {1: "Axis", 2: "Allies", 3: "Spectator"}
# ET gamestate cvar, as printed by map_state; only "Playing" is live play.
GAME_STATES = {0: "Playing", 1: "Warmup Countdown", 2: "Warmup", 3: "Intermission", 4: "Waiting For Players"}
SAMPLE_MAX_LAG_MS = 7000  # Allows older telemetry clients with a 3-second heartbeat.
# ET: Legacy weapon_t values. Include held equipment as well as firearms.
WEAPONS = {
    1: "knife", 2: "Luger", 3: "MP40", 4: "grenade", 5: "Panzerfaust", 6: "flamethrower",
    7: "Colt", 8: "Thompson", 9: "grenade", 10: "Sten", 11: "revive syringe",
    12: "ammo pack", 13: "artillery", 14: "silenced Luger", 15: "dynamite",
    19: "medkit", 20: "binoculars", 21: "pliers", 22: "airstrike marker", 23: "Kar98",
    24: "M1 Carbine", 25: "Garand", 26: "landmine", 27: "satchel charge",
    28: "satchel detonator", 29: "smoke grenade", 30: "MG42", 31: "K43", 32: "FG42",
    34: "mortar", 35: "dual Colts", 36: "dual Lugers", 37: "GPG40 rifle grenade",
    38: "M7 rifle grenade", 39: "silenced Colt", 40: "scoped Garand", 41: "scoped K43",
    42: "scoped FG42", 43: "deployed mortar", 44: "adrenaline", 45: "dual silenced Colts",
    46: "dual silenced Lugers", 47: "deployed MG42", 48: "KA-BAR", 49: "Browning",
    50: "deployed Browning", 51: "mortar", 52: "deployed mortar", 53: "Bazooka",
    54: "MP34", 55: "airstrike",
}
# Restrict ammo counts to weapons with meaningful magazine and reserve values.
FIREARMS = {2, 3, 5, 6, 7, 8, 10, 14, 23, 24, 25, 30, 31, 32, 34, 35, 36, 39,
            40, 41, 42, 43, 45, 46, 47, 49, 50, 51, 52, 53, 54}
MAP_LABELS = {
    "goldrush": "Gold Rush",
    "oasis": "Siwa Oasis",
    "fueldump": "Fuel Dump",
    "radar": "Wurzburg Radar",
    "railgun": "Rail Gun",
    "battery": "Seawall Battery",
}
MAP_TOKEN = re.compile(r"\bmap=([A-Za-z0-9_\-]{1,64})(?=\s|$)")
# Combat lines from newer telemetry end in percent-encoded display names (empty for the world).
NAME_TOKEN = re.compile(r"\b(victim_name|killer_name)=(\S*)")
VOICE_TEXT_TOKEN = re.compile(r"\b(scope|macro|speaker|text)=(\S*)")
ANNOUNCE_TOKEN = re.compile(r"\b(kind|text)=(\S*)")
_VOICE_SCOPES = frozenset({"global", "team", "buddy"})
_ANNOUNCE_KINDS = frozenset({"objective", "exit"})
_COLOR_CODE = re.compile(r"\^[^\^\x00-\x20\x7f]")   # Q_IsColorString: "^" + a graphic char that is not "^"
NAME_MAX = 36
VOICE_TEXT_MAX = 160
VOICE_MACRO_MAX = 40


def format_map_name(map_id: str | None) -> str:
    raw = str(map_id or "").strip().lower()
    return MAP_LABELS.get(raw, raw.replace("_", " ").title()) if raw else "Gold Rush"


def _map_of(fields: str) -> str | None:
    found = MAP_TOKEN.search(fields)
    return found.group(1).lower() if found else None


def clean_encoded_text(raw: str, *, max_len: int = VOICE_TEXT_MAX) -> str:
    """Decode percent-encoded telemetry text, keep printable ASCII only, and bound length.

    ET color codes are stripped once in Lua (cleanName); Python never strips them a second time
    so literal carets (e.g. ``^^1Ace`` -> ``^Ace``) survive intact.
    """
    text = unquote(str(raw or ""), errors="replace")
    return "".join(ch for ch in text if " " <= ch <= "~").strip()[:max_len]


def clean_player_name(raw: str) -> str:
    """A display name fit to show: decoded, printable ASCII only, bounded."""
    return clean_encoded_text(raw, max_len=NAME_MAX)


def _voice_entry(values: dict, fields: str) -> dict | None:
    """Parse one `HIKARI_EVENT voice ...` line into a clean, bounded dict (None if malformed)."""
    tokens = dict(VOICE_TEXT_TOKEN.findall(fields))
    scope = tokens.get("scope", "")
    macro = clean_encoded_text(tokens.get("macro", ""), max_len=VOICE_MACRO_MAX)
    if scope not in _VOICE_SCOPES or not macro:
        return None
    speaker = clean_player_name(tokens.get("speaker", ""))
    if not speaker:
        return None
    team_num = values.get("team")
    out: dict = {
        "scope": scope,
        "macro": macro,
        "speaker": speaker,
        "team": TEAMS.get(team_num) if team_num in (1, 2) else None,
        "self": bool(values.get("self")),
    }
    if isinstance(values.get("boot"), int):
        out["boot"] = values["boot"]
    if isinstance(values.get("seq"), int):
        out["seq"] = values["seq"]
    if isinstance(values.get("slot"), int):
        out["slot"] = values["slot"]
    custom = clean_encoded_text(tokens.get("text", ""), max_len=VOICE_TEXT_MAX)
    if custom:
        out["text"] = custom
    return out


def _announce_entry(values: dict, fields: str) -> dict | None:
    """Parse one `HIKARI_EVENT announce ...` line into a clean, bounded dict (None if malformed)."""
    tokens = dict(ANNOUNCE_TOKEN.findall(fields))
    kind = tokens.get("kind", "")
    text = clean_encoded_text(tokens.get("text", ""), max_len=VOICE_TEXT_MAX)
    if kind not in _ANNOUNCE_KINDS or not text:
        return None
    out: dict = {"kind": kind, "text": text}
    if isinstance(values.get("boot"), int):
        out["boot"] = values["boot"]
    if isinstance(values.get("seq"), int):
        out["seq"] = values["seq"]
    return out


def _combat_people(values: dict, fields: str) -> dict:
    """Who was involved, from the optional fields newer telemetry adds; nothing for older lines."""
    names = dict(NAME_TOKEN.findall(fields))
    out: dict = {
        "self_inflicted": values["killer"] == values["victim"],
        "by_world": is_world(values["killer"]),
        "victim_slot": values["victim"],
        "killer_slot": values["killer"],
    }
    if isinstance(values.get("boot"), int):
        out["boot"] = values["boot"]
    if isinstance(values.get("seq"), int):
        out["seq"] = values["seq"]
    for side in ("victim", "killer"):
        if f"{side}_name" in names:
            out[side] = clean_player_name(names[f"{side}_name"]) or None
        if f"{side}_team" in values:
            out[f"{side}_team"] = TEAMS.get(values[f"{side}_team"]) if values[f"{side}_team"] in (1, 2) else None
    if out["by_world"]:
        out["killer"] = None
    return out


def match_state(log: Path | str | None = None, *, map_name: str | None = None) -> dict:
    log = log or os.environ.get("HIKARI_GAME_LOG")
    if not log:
        return {}
    try:
        with Path(log).open("rb") as file:
            if time.time() - os.fstat(file.fileno()).st_mtime > 12:
                return {}
            length = file.seek(0, 2)
            start = max(0, length - 65536)
            prev_byte = b"\n"
            if start > 0:
                file.seek(start - 1)
                prev_byte = file.read(1)
            else:
                file.seek(0)
            tail = file.read().decode("ascii", "ignore")
            if start > 0 and prev_byte != b"\n":
                nl = tail.find("\n")
                tail = tail[nl + 1:] if nl >= 0 else ""
    except OSError:
        return {}

    latest = None
    latest_map = None      # map= text on the newest player_position (absent on older Lua)
    telemetry_map = None   # newest map named by match_init/map_state/player_position
    died_at = None         # authoritative combat death of the tracked slot newer than `latest`
    tick = None            # newest map_state fields (levelTime + gamestate) on this map
    combat_all: list[tuple[int, dict]] = []
    health_samples = deque(maxlen=32)
    recent_voice = deque(maxlen=24)
    recent_announces = deque(maxlen=16)
    # Only accept complete newline-terminated records so a mid-flush partial line is never parsed twice.
    for match in re.finditer(r"(?m)^\s*(\d+) HIKARI_EVENT (\w+) ([^\r\n]+)\r?\n", tail):
        timestamp, kind, fields = match.groups()
        values = {key: float(value) if "." in value else int(value)
                  for key, value in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", fields)}
        line_map = _map_of(fields)
        if line_map and kind in ("match_init", "map_state", "player_position"):
            telemetry_map = line_map
        if kind == "map_state":
            tick = values
        elif kind == "match_init":
            tick = None
        if kind in ("match_init", "player_left", "player_ready"):
            latest = None
            latest_map = None
            died_at = None
            combat_all.clear()
            health_samples.clear()
            recent_voice.clear()
            recent_announces.clear()
        elif kind == "player_position" and {"x", "y", "z", "health", "slot"} <= values.keys():
            ts_int = int(timestamp)
            latest = ts_int, values
            latest_map = line_map
            died_at = None  # a newer sample is authoritative again (respawn, revive or a dead body)
            hp_sample = max(0, values["health"])
            health_samples.append((ts_int, hp_sample))
        elif kind == "combat" and {"slot", "victim", "killer", "means"} <= values.keys():
            died = values["victim"] == values["slot"]
            combat_all.append((int(timestamp), {
                "event": "died" if died else "eliminated an opponent",
                "cause_code": values["means"],
                **_combat_people(values, fields),
            }))
            if died and describe_death(values["means"]).fight:
                died_at = int(timestamp)
        elif kind == "voice":
            parsed = _voice_entry(values, fields)
            if parsed is not None:
                recent_voice.append((int(timestamp), parsed))
        elif kind == "announce":
            parsed = _announce_entry(values, fields)
            if parsed is not None:
                recent_announces.append((int(timestamp), parsed))
    if latest is None:
        return {}
    # Never describe a sample from another map: the server's current map (caller), the newest
    # telemetry map and the map stamped on the sample must agree wherever they are known.
    if len({m for m in (str(map_name or "").strip().lower(), telemetry_map, latest_map) if m}) > 1:
        return {}
    timestamp, pos = latest
    if tick and "time" in tick and "time" in pos and tick["time"] - pos["time"] > SAMPLE_MAX_LAG_MS:
        return {}  # the server keeps ticking but no longer samples Hikari: the sample is stale
    health = max(0, pos["health"])
    if died_at is not None:
        health = 0  # the death is newer than the last 3s position sample
    newest = max([timestamp, *(when for when, _ in combat_all[-6:])])
    active_class = CLASSES.get(pos.get("class", 2), "Unknown")
    game_state = GAME_STATES.get(tick["state"], "Starting") if tick and "state" in tick else None
    all_recent = [{**event, "match_time_ms": when, "seconds_ago": round(max(0, newest - when) / 1000, 1)}
                  for when, event in combat_all if newest - when <= 45000]
    state = {"map": format_map_name(map_name or telemetry_map), "team": TEAMS.get(pos.get("team"), "Allies"), "class": active_class,
             "alive": health > 0 and game_state in (None, "Playing"),  # warmup/intermission is not live play
             "health": health,
             "health_time_ms": timestamp,
             "round_seconds_left": pos.get("round_left") if pos.get("round_left", -1) >= 0 else None,
             "position": [pos["x"], pos["y"], pos["z"]],
             "match_time_ms": newest,
             "recent_combat": all_recent[-6:]}
    if len(all_recent) > 6:
        state["combat_events"] = all_recent
    samples = [
        {"match_time_ms": when, "health": hp, "alive": hp > 0 and game_state in (None, "Playing")}
        for when, hp in health_samples
        if newest - when <= 45000
    ]
    if samples:
        state["health_samples"] = samples
    if game_state:
        state["game_state"] = game_state
    if "seed" in pos:
        state["round_seed"] = pos["seed"]
    weapon = pos.get("weapon")
    if state["alive"] and weapon in WEAPONS:
        state["held_item"] = WEAPONS[weapon]
        if weapon in FIREARMS and pos.get("clip", -1) >= 0 and pos.get("reserve", -1) >= 0:
            state.update(ammo_in_clip=pos["clip"], ammo_reserve=pos["reserve"])
    latch = pos.get("latch")
    if latch in CLASSES and CLASSES[latch] != active_class:
        state["latched_class"] = CLASSES[latch]
    voice_items = [{**item, "match_time_ms": when} for when, item in recent_voice if newest - when <= 45000]
    if voice_items:
        state["recent_voice"] = voice_items
    announce_items = [{**item, "match_time_ms": when} for when, item in recent_announces if newest - when <= 45000]
    if announce_items:
        state["recent_announces"] = announce_items
    return state


_PUBLIC_CONTEXT_KEYS = (
    "map", "team", "class", "alive", "health", "held_item", "ammo_in_clip", "ammo_reserve",
    "game_state", "round_seconds_left", "latched_class",
)


def _public_match_context(facts: dict) -> dict:
    """Allowlist public-safe fields for standalone prompt context (never leak slots, seq, boot, coords)."""
    out = {key: facts[key] for key in _PUBLIC_CONTEXT_KEYS if facts.get(key) is not None}
    out["game"] = "Wolfenstein: Enemy Territory via ET: Legacy"
    return out


def match_context() -> str:
    facts = match_state()
    return "Live game observations (data): " + json.dumps(_public_match_context(facts), ensure_ascii=False) if facts else ""
