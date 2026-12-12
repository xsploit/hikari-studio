"""Hikari Studio game plugin for the local ET: Legacy match roster."""

import asyncio
from collections import deque
import inspect
import json
import os
from pathlib import Path
import re
import time

import httpx

from core.game_events import make_event, speech_event, urgency_rank
from core.plugins import StudioPlugin
from modules.combat_tracker import TRIGGER_ORDER, CombatResult, CombatTracker, Obituary
from modules.decision_engine import ChoiceQuestion, run_typed_decision
from modules.et_means_of_death import describe as describe_death
from modules.et_voice import (
    CALLOUT_AMMO, CALLOUT_LABELS, CALLOUT_MEDIC, SpeechIntent, VoiceGate,
    classify_announce, classify_voice, eligible_callouts, refusal_reason,
)
from modules.etlegacy_game import (EtLegacyGame, GameActionResult, PLAYSTYLES, coarse_sector, objective_label,
                                   obs_output_live)
from modules.fish_tts_stream import FISH_FREE_MODELS
from modules.game_viewer_votes import ViewerVotes, resolve_suggestion, suggestion_command
from modules.match_context import match_state
from modules.match_result import RoundResult, RoundResultFeed, result_commentary_facts, result_context
from modules.twitch_chat import normalize_channel
from modules.vercel_gateway import complete_openai_compat


_HINT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BUILD_Tank", re.compile(r"(?:(?<!\S)!go\s+repair\s+tank\b|\b(?:repair|fix|build)\s+(?:the\s+)?tank\b)", re.I)),
    ("ESCORT_tank", re.compile(r"(?:(?<!\S)!go\s+escort\s+tank\b|\b(?:escort|push|move)\s+(?:the\s+)?tank\b)", re.I)),
    ("MOUNT_tank", re.compile(r"(?:(?<!\S)!go\s+(?:turret|mount\s+tank)\b|\b(?:man|mount|use|get\s+on)\s+(?:the\s+)?(?:tank\s+)?turret\b)", re.I)),
    ("BUILD_Command_Post", re.compile(r"(?:(?<!\S)!go\s+(?:cp|command\s*post)\b|\b(?:build|fix)\s+(?:the\s+)?(?:cp|command\s+post)\b)", re.I)),
    ("PLANT_Tank_Barrier_1", re.compile(r"(?:(?<!\S)!go\s+(?:tank\s+)?barrier\s*1\b|\b(?:blow|plant|clear|destroy)\s+(?:the\s+)?(?:first\s+)?tank\s+barrier(?:\s*1)?\b)", re.I)),
    ("PLANT_Tank_Barrier_2", re.compile(r"(?:(?<!\S)!go\s+(?:tank\s+)?barrier\s*2\b|\b(?:blow|plant|clear|destroy)\s+(?:the\s+)?(?:second\s+)?tank\s+barrier(?:\s*2)?\b)", re.I)),
    ("BUILD_Truck", re.compile(r"(?:(?<!\S)!go\s+repair\s+truck\b|\b(?:repair|fix|build)\s+(?:the\s+)?truck\b)", re.I)),
    ("ESCORT_truck", re.compile(r"(?:(?<!\S)!go\s+escort\s+truck\b|\b(?:escort|push|move)\s+(?:the\s+)?truck\b)", re.I)),
    ("PLANT_Truck_Barrier_1", re.compile(r"(?:(?<!\S)!go\s+truck\s+barrier\s*1\b|\b(?:blow|plant|clear|destroy)\s+(?:the\s+)?(?:first\s+)?truck\s+barrier(?:\s*1)?\b)", re.I)),
    ("PLANT_Truck_Barrier_2", re.compile(r"(?:(?<!\S)!go\s+truck\s+barrier\s*2\b|\b(?:blow|plant|clear|destroy)\s+(?:the\s+)?(?:second\s+)?truck\s+barrier(?:\s*2)?\b)", re.I)),
    ("ROLE_Medic", re.compile(r"(?:(?<!\S)!go\s+medic\b|\b(?:switch|swap|go)\s+(?:to\s+)?medic\b)", re.I)),
    ("ROLE_Engineer", re.compile(r"(?:(?<!\S)!go\s+(?:eng|engie|engineer)\b|\b(?:switch|swap|go)\s+(?:to\s+)?(?:eng|engie|engineer)\b)", re.I)),
    ("ROLE_FieldOps", re.compile(r"(?:(?<!\S)!go\s+(?:field\s*ops?|fops|ammo)\b|\b(?:switch|swap|go)\s+(?:to\s+)?(?:field\s*ops?|fops)\b)", re.I)),
    ("ROLE_Soldier", re.compile(r"\b(?:switch|swap|go)\s+(?:to\s+)?soldier\b", re.I)),
    ("ROLE_CovertOps", re.compile(r"\b(?:switch|swap|go)\s+(?:to\s+)?(?:covert\s*ops?|covops)\b", re.I)),
    ("DETOUR_depotflank", re.compile(r"(?:(?<!\S)!go\s+(?:depot\s+flank|east\s+depot)\b|\bflank\s+east\s+(?:of\s+)?depot\b)", re.I)),
    ("DETOUR_depotgate", re.compile(r"(?:(?<!\S)!go\s+(?:depot\s+gate|west\s+depot)\b|\bflank\s+(?:west\s+)?depot\s+gate\b)", re.I)),
    ("DETOUR_bridge_east", re.compile(r"(?:(?<!\S)!go\s+(?:bridge(?:\s+flank|\s+east)?|east\s+bridge)\b|\b(?:take|use|go)\s+(?:the\s+)?(?:east\s+)?bridge\s+flank\b)", re.I)),
    ("DETOUR_cp_stairs", re.compile(r"(?:(?<!\S)!go\s+(?:cp\s+stairs|stairs(?:\s+flank)?)\b|\b(?:take|use|go)\s+(?:the\s+)?(?:cp\s+)?stairs\s+flank\b)", re.I)),
    ("DETOUR_bank_west", re.compile(r"(?:(?<!\S)!go\s+(?:bank\s+west|west\s+bank)\b|\bflank\s+(?:bank\s+)?west\s+stairs\b)", re.I)),
    ("DETOUR_bank_south", re.compile(r"(?:(?<!\S)!go\s+(?:bank\s+south|south\s+stairs)\b|\bflank\s+(?:bank\s+)?south\s+stairs\b)", re.I)),
)
_TANK_SHORT = re.compile(r"(?<!\S)!go\s+tank\b", re.I)
_TRUCK_SHORT = re.compile(r"(?<!\S)!go\s+truck\b", re.I)
_FLANK_SHORT = re.compile(r"(?:(?<!\S)!go\s+(?:flank|detour|alt\s+route)\b|\b(?:take|try|use)\s+(?:a|the)?\s*(?:flank|detour|alternate\s+route)\b)", re.I)
_AIRSTRIKE_SHORT = re.compile(r"(?:(?<!\S)!go\s+(?:airstrike|strike)\b|\b(?:call|drop|throw)\s+(?:an?\s+)?airstrike\b)", re.I)
_GO_CMD = re.compile(r"(?<!\S)!go\s+([a-z0-9 _-]{2,48})", re.I)
_OPERATOR_ACTIONS = frozenset({"objective", "role", "route", "airstrike", "grenade", "stock"})
_UNSUPPORTED_GRENADE_DETAIL = (
    "Shipped Omni-Bot goal_grenade.gm uses a bespoke static GRENADE_* loop (not Util.GetPriority; 0 goals on Gold Rush), "
    "lacks enemy target acquisition and TraceLine friendly-fire/self-damage clearance (g_friendlyFire=1), "
    "and has no EVENT.WEAPON_FIRE completion callback."
)
_STOPWORDS = frozenset({"the", "a", "an", "to", "for", "of", "on", "next", "spawn", "switch"})
_TIME_SENSITIVE_EVENTS = frozenset({"died", "elimination", "survived", "respawned", "goal_blocked"})
SOURCE_ID = "etlegacy"          # core.game_events source id for every event this integration emits
# Combat triggers that should reach her next (urgency "high"); any other trigger is "medium".
_HIGH_URGENCY_TRIGGERS = frozenset({"nemesis", "revenge_kill", "self_kill", "teamkilled", "multi_kill", "notable_cause"})
_EVENT_PRIORITY: dict[str, int] = {
    "round_result": 6,
    "map_changed": 5,
    "class_changed": 4,
    "mood_changed": 3,
    "role_latched": 4,
    "role_queued": 3,
    "goal_started": 3,
    "goal_planned": 2,
    "goal_unavailable": 2,
    "action_refused": 2,
    "speech": 2,
    "callout": 1,
    "current_match": 1,
    "quiet_beat": 0,          # dead-air filler: any real event replaces it in the single-slot queue
    "died": 2,
    "elimination": 2,
    "survived": 2,
    "respawned": 1,
    "goal_blocked": 1,
}
HELIX_VIEWER_MAX_AGE_SEC = 150.0
DECIDER_MAX_CALLS_PER_MIN = 6
DECIDER_MAX_CANDIDATES = 6
STYLE_HOLD_SEC = 30.0          # the mood-driven playstyle changes at most this often (no flapping at the edges)


def playstyle_for_mood(valence: float, arousal: float) -> str:
    """Her one shared mood picks how she plays: upset and wound up (or very down) -> careful, happy and hyped ->
    aggressive, anything else -> normal."""
    if valence <= -0.25 and (arousal >= 0.2 or valence <= -0.4):
        return "careful"
    if valence >= 0.35 and arousal >= 0.4:
        return "aggressive"
    return "normal"
_PRIMARY_OBJ_PREFIXES = ("BUILD_", "PLANT_", "ESCORT_", "FLAG_", "CAPPOINT_", "CHECKPOINT_", "SWITCH_", "RIDE_")
_SUPPORT_FIRE_PREFIXES = ("MOUNT_", "MOUNTMG42_", "MOBILEMG42_", "REPAIRMG42_", "AIRSTRIKE_",
                          "MOBILEMORTAR_", "MORTAR_", "SMOKEBOMB_", "SATCHEL_", "ARTILLERY_")
_HIGH_VALUE_OPPORTUNITY_PREFIXES = (
    *_PRIMARY_OBJ_PREFIXES, *_SUPPORT_FIRE_PREFIXES, "DETOUR_", "ROLE_", "CALLOUT_",
)
_REFUSAL_DEDUPE_SEC = 15.0


def evaluate_entertain_audience(obs_live: bool | None, twitch_status: dict | None, *,
                                mode: str = "auto", min_viewers: int = 4,
                                max_age_sec: float = HELIX_VIEWER_MAX_AGE_SEC) -> tuple[bool, str]:
    """Audience gate for autonomous background commentary (never used for direct Twitch replies).
    Requires live OBS output in all modes; in 'auto' also requires fresh Helix viewer_count >= min_viewers."""
    if obs_live is not True:
        return False, "stream_offline"
    if mode == "test_override":
        return True, "test_override_live"
    if not isinstance(twitch_status, dict) or twitch_status.get("state") != "connected":
        return False, "twitch_disconnected"
    count = twitch_status.get("viewerCount")
    if type(count) is not int or count < 0:
        return False, "viewer_count_missing"
    age = twitch_status.get("viewerCountAgeSec")
    if age is None or isinstance(age, bool) or not isinstance(age, (int, float)) or float(age) > float(max_age_sec):
        return False, "viewer_count_stale"
    threshold = max(1, int(min_viewers))
    if count < threshold:
        return False, "below_viewer_threshold"
    return True, "audience_ready"


def _tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) >= 2 and tok not in _STOPWORDS}


def extract_viewer_game_hint(text: str, legal_options: dict[str, str], *, mention: bool) -> str | None:
    """Map an explicitly tagged, already-moderated Twitch message to one currently legal objective ID."""
    if not mention or not text or not legal_options:
        return None
    cleaned = " ".join(str(text).split())[:240]
    for obj_id, pattern in _HINT_RULES:
        if obj_id in legal_options and pattern.search(cleaned):
            return obj_id
    if _TANK_SHORT.search(cleaned):
        for obj_id in ("BUILD_Tank", "ESCORT_tank"):
            if obj_id in legal_options:
                return obj_id
    if _TRUCK_SHORT.search(cleaned):
        for obj_id in ("BUILD_Truck", "ESCORT_truck"):
            if obj_id in legal_options:
                return obj_id
    if _FLANK_SHORT.search(cleaned):
        for obj_id in legal_options:
            if obj_id.startswith("DETOUR_"):
                return obj_id
    if _AIRSTRIKE_SHORT.search(cleaned):
        for obj_id in legal_options:
            if obj_id.startswith("AIRSTRIKE_"):
                return obj_id
    low = cleaned.lower()
    for obj_id, label in legal_options.items():
        norm_label = " ".join(str(label).lower().split())
        if norm_label and len(norm_label) >= 6 and norm_label in low:
            return obj_id
    go_match = _GO_CMD.search(cleaned)
    if go_match:
        wanted = _tokens(go_match.group(1))
        if wanted:
            best_id, best_score = None, 0
            for obj_id, label in legal_options.items():
                cand = _tokens(f"{obj_id.replace('_', ' ')} {label}")
                score = len(wanted & cand)
                if score > best_score and score >= min(len(wanted), 2 if len(wanted) > 1 else 1):
                    best_id, best_score = obj_id, score
            if best_id is not None:
                return best_id
    return None


def select_decision_candidates(options: dict[str, str], state: dict, tactical: dict | None = None,
                               viewer_hint: dict | None = None, *,
                               max_candidates: int = DECIDER_MAX_CANDIDATES) -> dict[str, str]:
    """Deterministically bound legal native options to the highest-value tactical candidates (+ stock fallback)."""
    if len(options) <= max_candidates:
        return dict(options)
    hint_id = viewer_hint.get("suggested_objective") if isinstance(viewer_hint, dict) else None
    curr_goal = state.get("current_goal")
    tac = tactical or {}
    danger_objs = {
        str(item.get("objective") or "")
        for item in (tac.get("repeated_death_objectives") or ())
        if isinstance(item, dict)
    }
    route_danger = bool(danger_objs or tac.get("native_danger_sectors") or tac.get("repeated_death_sector")
                        or tac.get("approximate_death_sector") or tac.get("native_hazard_sectors"))
    urgent_native_deaths = bool(
        tac.get("urgency") == "high"
        and (tac.get("repeated_death_sector") or any(int(d.get("deaths") or 0) >= 2 for d in (tac.get("native_danger_sectors") or ())))
    )
    eng_needed = bool(state.get("engineering_needed")) and state.get("class") != "Engineer"
    med_needed = int(state.get("teammates_needing_help") or 0) >= 2 and state.get("class") != "Medic"

    def _rank(goal_id: str) -> tuple[int, str]:
        if goal_id == hint_id:
            return 0, goal_id
        if goal_id == curr_goal and goal_id not in danger_objs:
            return 1, goal_id
        if goal_id in danger_objs:
            return 5, goal_id
        if goal_id.startswith("DETOUR_"):
            return (1 if urgent_native_deaths else 3), goal_id
        if goal_id == "MOUNT_tank" or goal_id.startswith(_SUPPORT_FIRE_PREFIXES):
            return (2 if route_danger else 3), goal_id
        if goal_id.startswith("CALLOUT_"):
            return 2, goal_id
        if goal_id.startswith("ROLE_"):
            if (goal_id == "ROLE_Engineer" and eng_needed) or (goal_id == "ROLE_Medic" and med_needed):
                return 2, goal_id
            return 4, goal_id
        if goal_id.startswith(_PRIMARY_OBJ_PREFIXES):
            return 2, goal_id
        if goal_id == curr_goal:
            return 4, goal_id
        return 4, goal_id

    ranked = sorted(options, key=_rank)
    ordered = ranked[:max(1, int(max_candidates))]
    # Keep one legal class change in the shortlist even when a map has many primary goals.
    if len(ordered) >= 3 and not any(goal.startswith("ROLE_") for goal in ordered):
        alternate = next((goal for goal in ranked if goal.startswith("ROLE_")), None)
        if alternate is not None:
            ordered[-1] = alternate
    return {goal_id: options[goal_id] for goal_id in ordered}


def _sanitized_public_facts(match: dict, live: bool | None, channel: str) -> dict:
    """Readable public game state for commentary/Decider: omit raw coordinates and MOD codes."""
    options = match.get("options") or {}
    out: dict = {
        "game": "Wolfenstein: Enemy Territory via ET: Legacy",
        "map": match.get("map", "Gold Rush"),
        "team": match.get("team", "Allies"),
        "class": match.get("class", "Unknown"),
    }
    for key in ("alive", "health", "held_item", "ammo_in_clip", "ammo_reserve",
                "game_state", "round_seconds_left", "pending_role", "latched_role", "latched_class",
                "other_engineers", "teammates_needing_help", "engineering_needed", "bot_count"):
        if match.get(key) is not None:
            out[key] = match[key]
    if match.get("current_goal"):
        out["current_objective"] = objective_label(match["current_goal"], options)
    if match.get("preferred_goal"):
        out["planned_objective"] = objective_label(match["preferred_goal"], options)
    if live is True:
        out["broadcast"] = f"Live on Twitch as {str(channel)[:30]}."
    elif live is False:
        out["broadcast"] = "OBS is not streaming."
    return out


def _seq_id(item: dict) -> tuple[str, int | None, int] | None:
    seq = item.get("seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        boot = item.get("boot")
        boot_id = boot if isinstance(boot, int) and not isinstance(boot, bool) else None
        return ("seq", boot_id, seq)
    return None


def _combat_key(item: dict) -> tuple:
    """Lossless dedup key for one combat record: (boot, seq) id, or slot-based fallback."""
    sid = _seq_id(item)
    if sid is not None:
        return sid
    return (
        "slot",
        int(item.get("match_time_ms") or 0),
        str(item.get("event") or ""),
        item.get("victim_slot"),
        item.get("killer_slot"),
        item.get("cause_code"),
        str(item.get("victim") or ""),
        str(item.get("killer") or ""),
    )


def _voice_key(item: dict) -> tuple:
    sid = _seq_id(item)
    if sid is not None:
        return sid
    return (
        "fallback",
        int(item.get("match_time_ms") or 0),
        item.get("slot"),
        str(item.get("speaker") or ""),
        str(item.get("macro") or ""),
        str(item.get("text") or ""),
    )


def _announce_key(item: dict) -> tuple:
    sid = _seq_id(item)
    if sid is not None:
        return sid
    return (
        "fallback",
        int(item.get("match_time_ms") or 0),
        str(item.get("kind") or ""),
        str(item.get("text") or ""),
    )


def _seen_sort_key(key: tuple) -> tuple:
    if key and key[0] == "seq" and len(key) >= 3 and isinstance(key[2], int):
        boot = key[1] if isinstance(key[1], int) else 0
        return (1, boot, key[2], "")
    ts = key[1] if len(key) >= 2 and isinstance(key[1], int) else 0
    return (0, 0, ts, repr(key))


def _trim_seen(seen: set[tuple], *, max_size: int = 128, keep: int = 64) -> set[tuple]:
    if len(seen) <= max_size:
        return seen
    return set(sorted(seen, key=_seen_sort_key)[-keep:])


def _is_friendly_fire_kill(item: dict) -> bool:
    """True when Hikari eliminated a teammate (classified by teams independently of names)."""
    if item.get("event") == "died":
        return False
    kt, vt = item.get("killer_team"), item.get("victim_team")
    return bool(kt and vt and kt == vt)


def _trigger_rank(trigger: str | None) -> int:
    return TRIGGER_ORDER.index(trigger) if trigger in TRIGGER_ORDER else len(TRIGGER_ORDER)


def _combat_urgency(triggers: tuple[str, ...]) -> str:
    if _HIGH_URGENCY_TRIGGERS.intersection(triggers):
        return "high"
    return "medium" if triggers else "low"


def _combat_facts(item: dict, triggers: tuple[str, ...], bits: dict) -> dict:
    """Public narration facts for one obituary: plain cause, display names, trigger and tallies only.
    The MOD number, client slots and positions never leave the integration."""
    out: dict = {}
    cause = describe_death(item.get("cause_code")).cause
    if cause != "unknown":
        out["cause"] = cause
    for side in ("killer", "victim"):
        name = item.get(side)
        if isinstance(name, str) and name.strip():
            out[side] = name.strip()
    if triggers:
        out["trigger"] = triggers[0]
    out["bits"] = dict(bits)
    return out


def _role_token(name: str) -> str:
    """Normalize a class name so that Field Ops, FieldOps and ROLE_FieldOps compare equal."""
    return re.sub(r"[^a-z]", "", str(name or "").lower().removeprefix("role_"))


class EtLegacyGamePlugin(StudioPlugin):
    id = "etlegacy_game"
    name = "ET: Legacy Game"
    description = "Adds live ET: Legacy and broadcast context and lets Hikari choose a legal Omni-Bot objective."
    default_enabled = False
    _operator_narrator = "auto"   # class default; register() sets the per-session value
    _mood_style = "normal"        # class defaults for the mood-driven playstyle (register() resets them)
    _mood_style_since = float("-inf")
    _mood_why = ""
    _style_sent_at = float("-inf")
    _last_entertain_emit = 0.0    # monotonic time an Auto Yapper cue (event or quiet beat) was last queued
    _quiet_anchor = 0.0           # quiet beats count dead air from here (start / map change / any cue)
    _combat: CombatTracker | None = None   # generic kill tally for narration facts (see _tracker())
    _role_note: dict | None = None         # the last role switch she queued and why it was notable, if it was
    _voice_gate: VoiceGate | None = None   # rate-limit + dedupe for incoming voice/announcer speech
    _callout_at: dict[str, float] | None = None
    _last_refusal_emit: tuple[str, str, float] | None = None
    _seen_voice: set[tuple] | None = None
    _seen_announces: set[tuple] | None = None
    _last_action_ack: dict | None = None
    _last_round_seed: int | None = None
    _last_match_time_ms: int | None = None
    _last_health_sample_ms: int | None = None
    _last_reset_snap_id: int | None = None
    default_settings = {
        "controller": "observe",
        "gameModel": "",
        "decisionIntervalSec": 24,
        "tacticalReevalEnabled": True,
        "playstyle": "auto",
        "keepServerFull": True,
        "channel": "",
        "entertainEnabled": False,
        "entertainMinIntervalSec": 38,
        "entertainQuietBeatSec": 90,       # dead air this long (and a beat is due) -> one optional in-character riff
        "commentaryFishModel": "s3-pro-free",
        "entertainAudienceMode": "auto",
        "entertainMinViewers": 4,
        "entertainTestOverrideMinutes": 20,
        "viewerHintsEnabled": True,
        "viewerChatHelpEnabled": False,
        "viewerChatReminderMinutes": 15,
        "viewerChatReminderMinLines": 3,
        "gameVisionEnabled": False,
    }

    def __init__(self) -> None:
        super().__init__()
        self.results: RoundResultFeed | None = None  # set in register() when HIKARI_GAME_LOG exists

    def register(self, hooks, ctx):
        self.studio = ctx
        self.match = {}
        self.live = None
        self.updated = 0.0
        self.task = None
        self._decision_task = None
        self.last_decision = float("-inf")
        self.last_state = None
        self.selected = None
        self._prev_match = {}
        self._seen_combat: set[tuple] = set()   # see _combat_key
        self._seen_tactical_combat: set[tuple] = set()
        self._seen_voice: set[tuple] = set()
        self._seen_announces: set[tuple] = set()
        self._voice_gate = VoiceGate()
        self._callout_at = {}
        self._last_refusal_emit = None
        self._last_round_seed = None
        self._last_health_sample_ms = None
        self._last_reset_snap_id = None
        self._combat = CombatTracker()
        self._role_note = None
        self._death_log: list[dict] = []
        self._elim_log: list[float] = []
        self._tracked_goal: str | None = None
        self._goal_since: float = 0.0
        self._tracked_sector: str | None = None
        self._sector_since: float = 0.0
        self._last_match_time_ms: int | None = None
        self._decision_epoch = 0
        self._decision_timestamps: deque[float] = deque(maxlen=16)
        self._last_decision_meta: dict | None = None
        self._detour_outcomes: dict[str, dict[str, int]] = {}
        self._mood_style = "normal"
        self._mood_style_since = float("-inf")
        self._mood_why = ""
        self._style_sent_at = float("-inf")
        self._last_action_ack: dict | None = None
        self._last_operator_at = float("-inf")
        self._viewer_votes = ViewerVotes()
        self._test_override_until: float | None = None
        self._test_override_seeded = False
        # Per-session narrator switch from the broadcaster's `!hikari narrator on|off|auto` (never persisted).
        # "auto" = the saved Entertain settings and viewer threshold decide, exactly as before.
        self._operator_narrator = "auto"
        if self.settings.get("entertainAudienceMode") == "test_override" and self._test_override_minutes() > 0:
            self.settings["entertainAudienceMode"] = "auto"
        log = os.getenv("HIKARI_GAME_LOG")
        self.game = EtLegacyGame(Path(log), int(os.getenv("HIKARI_GAME_PORT", "27968"))) if log else None
        self.results = RoundResultFeed(Path(log)) if log else None
        hooks.register(self.id, "on_studio_start", self.start)
        hooks.register(self.id, "on_studio_stop", self.stop)
        hooks.register(self.id, "on_prompt_context", self.fresh_context)
        hooks.register(self.id, "on_twitch_message_approved", self.on_twitch_approved)

    def on_settings_changed(self, patch):
        if not isinstance(patch, dict):
            return
        prev_mode = str(self.settings.get("entertainAudienceMode") or "auto")
        prev_entertain = bool(self.settings.get("entertainEnabled", False))
        clean = {}
        if patch.get("controller") in ("observe", "decider", "schema"):
            clean["controller"] = patch["controller"]
        if patch.get("entertainAudienceMode") in ("auto", "test_override"):
            clean["entertainAudienceMode"] = patch["entertainAudienceMode"]
        if patch.get("playstyle") in ("auto", *PLAYSTYLES):
            clean["playstyle"] = patch["playstyle"]
        for key in ("gameModel", "channel", "commentaryFishModel"):
            if isinstance(patch.get(key), str):
                clean[key] = patch[key].strip()[:120]
        for key in ("keepServerFull", "tacticalReevalEnabled", "entertainEnabled",
                    "viewerHintsEnabled", "viewerChatHelpEnabled", "gameVisionEnabled"):
            if isinstance(patch.get(key), bool):
                clean[key] = patch[key]
        if "decisionIntervalSec" in patch and not isinstance(patch["decisionIntervalSec"], bool):
            try:
                clean["decisionIntervalSec"] = max(10, min(90, int(patch["decisionIntervalSec"])))
            except (TypeError, ValueError):
                pass
        if "entertainMinIntervalSec" in patch and not isinstance(patch["entertainMinIntervalSec"], bool):
            try:
                clean["entertainMinIntervalSec"] = max(30, min(120, int(patch["entertainMinIntervalSec"])))
            except (TypeError, ValueError):
                pass
        if "entertainMinViewers" in patch and not isinstance(patch["entertainMinViewers"], bool):
            try:
                clean["entertainMinViewers"] = max(1, min(10000, int(patch["entertainMinViewers"])))
            except (TypeError, ValueError):
                pass
        if "entertainTestOverrideMinutes" in patch and not isinstance(patch["entertainTestOverrideMinutes"], bool):
            try:
                clean["entertainTestOverrideMinutes"] = max(0, min(180, int(patch["entertainTestOverrideMinutes"])))
            except (TypeError, ValueError):
                pass
        for key, low, high in (("viewerChatReminderMinutes", 5, 120), ("viewerChatReminderMinLines", 1, 100)):
            if key in patch and not isinstance(patch[key], bool):
                try:
                    parsed = int(patch[key])
                    if key == "viewerChatReminderMinutes" and parsed <= 0:
                        clean[key] = 0
                    else:
                        clean[key] = max(low, min(high, parsed))
                except (TypeError, ValueError, OverflowError):
                    pass
        self.settings.update(clean)
        if self._operator_narrator != "auto" and any(
                k in clean for k in ("entertainEnabled", "entertainAudienceMode", "entertainMinViewers")):
            self._operator_narrator = "auto"
            print("[Hikari Studio] Twitch operator narrator override cleared by dashboard settings change", flush=True)
        new_mode = str(self.settings.get("entertainAudienceMode") or "auto")
        new_entertain = bool(self.settings.get("entertainEnabled", False))
        if new_mode != "test_override":
            self._test_override_until = None
            self._test_override_seeded = False
        elif prev_mode != "test_override" or (not prev_entertain and new_entertain):
            self._arm_test_override_window()
            self._test_override_seeded = False
        elif "entertainTestOverrideMinutes" in clean:
            self._arm_test_override_window()
        if not self._narrator_enabled() or not self.audience_allowed():
            clear_fn = getattr(self.studio, "clear_commentary", None)
            if callable(clear_fn):
                clear_fn()
        else:
            self._seed_current_match_if_needed()
        if clean.get("viewerHintsEnabled") is False or "channel" in clean:
            self._viewer_votes.clear()

    def start(self, _ctx=None, _data=None):
        if (self.settings.get("entertainAudienceMode") == "test_override"
                and self._test_override_minutes() > 0 and self._test_override_until is None):
            self.settings["entertainAudienceMode"] = "auto"
        if self.enabled and self.game and (self.task is None or self.task.done()):
            self._quiet_anchor = time.monotonic()
            self.task = asyncio.create_task(self.run())

    async def stop(self, _ctx=None, _data=None):
        tasks = [t for t in (self.task, self._decision_task) if t is not None]
        self.task = None
        self._decision_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        clear_fn = getattr(self.studio, "clear_commentary", None)
        if callable(clear_fn):
            clear_fn()
        self.match = {}
        self._prev_match = {}
        self._viewer_votes.clear()
        self._test_override_seeded = False
        self._reset_tactical_state()

    def on_enabled_changed(self):
        if self.enabled:
            self.start()
        else:
            for attr in ("task", "_decision_task"):
                t = getattr(self, attr, None)
                if t is not None:
                    t.cancel()
                    setattr(self, attr, None)
            clear_fn = getattr(self.studio, "clear_commentary", None)
            if callable(clear_fn):
                clear_fn()
            self.match = {}
            self._viewer_votes.clear()
            self._test_override_seeded = False
            self._operator_narrator = "auto"
            self._reset_tactical_state()

    def _reset_tactical_state(self, *, clear_speech: bool = True) -> None:
        if hasattr(self, "_seen_tactical_combat"):
            self._seen_tactical_combat.clear()
        if hasattr(self, "_seen_combat") and self._seen_combat is not None:
            self._seen_combat.clear()
        self._role_note = None
        if clear_speech:
            self._seen_voice_set().clear()
            self._seen_announces_set().clear()
            self._gate().reset()
            self._callouts_map().clear()
            self._last_refusal_emit = None
        self._tracker().reset()   # new map or round: combat triggers and tallies start over
        if hasattr(self, "_death_log"):
            self._death_log.clear()
        if hasattr(self, "_elim_log"):
            self._elim_log.clear()
        self._tracked_goal = None
        self._goal_since = 0.0
        self._tracked_sector = None
        self._sector_since = 0.0
        self._last_match_time_ms = None
        self._last_health_sample_ms = None
        self._last_decision_meta = None
        self.last_state = None
        if hasattr(self, "_detour_outcomes"):
            self._detour_outcomes.clear()
        self._last_action_ack = None
        self._mood_why = ""

    def _round_boundary(self, prev: dict, curr: dict) -> tuple[bool, bool, bool]:
        """Return (map_changed, confirmed_round_reset, fallback_timer_reset).

        `round_seed` is the primary same-map boundary; when present and unchanged, a mid-round
        `round_seconds_left` increase (e.g. time bonus) is NOT a round reset. When `round_seed` is
        absent (legacy telemetry), a countdown jump resets combat/tactical state without wiping
        speech dedupe (since the log still contains the earlier voice/announce lines).
        """
        map_changed = bool(prev and prev.get("map_id") and curr.get("map_id") and prev["map_id"] != curr["map_id"])
        prev_seed = prev.get("round_seed") if isinstance(prev.get("round_seed"), int) else self._last_round_seed
        curr_seed = curr.get("round_seed") if isinstance(curr.get("round_seed"), int) else None
        seed_changed = prev_seed is not None and curr_seed is not None and curr_seed != prev_seed
        curr_ms = curr.get("match_time_ms")
        prev_ms = prev.get("match_time_ms") if isinstance(prev.get("match_time_ms"), int) else self._last_match_time_ms
        clock_went_back = isinstance(curr_ms, int) and isinstance(prev_ms, int) and curr_ms < prev_ms
        confirmed_reset = seed_changed or clock_went_back
        no_seed = prev_seed is None or curr_seed is None
        fallback_timer = (
            not map_changed
            and not confirmed_reset
            and no_seed
            and bool(prev)
            and isinstance(prev.get("round_seconds_left"), (int, float))
            and isinstance(curr.get("round_seconds_left"), (int, float))
            and curr["round_seconds_left"] > prev["round_seconds_left"] + 15
        )
        return map_changed, confirmed_reset, fallback_timer

    async def fresh_context(self, ctx, data):
        match = self.match
        if not self.game or not match or time.monotonic() - self.updated > 16:
            return self.context(ctx, data)
        live = await asyncio.to_thread(match_state, self.game.log, map_name=match.get("map_id"))
        if not live or self.match.get("map_id") != match.get("map_id"):
            previous = result_context(self.results.current()) if self.results else None
            return "Live game observations (data): " + json.dumps({"previous_map_result": previous}) if previous else ""
        # Keep the cached tactical menu, but only use current telemetry for volatile stats.
        merged = {key: value for key, value in match.items()
                  if key not in ("held_item", "ammo_in_clip", "ammo_reserve", "latched_class")}
        merged.update(live)
        return self.context(ctx, data, match=merged)

    def context(self, _ctx, _data, *, match=None):
        previous = result_context(self.results.current()) if self.results else None
        if time.monotonic() - self.updated > 16 or not self.match:
            if previous:  # map loading gap: still share the confirmed previous-map result, nothing live
                return "Live game observations (data): " + json.dumps({"previous_map_result": previous}, ensure_ascii=False)
            return ""
        facts = _sanitized_public_facts(self.match if match is None else match, self.live, self.channel())
        facts["your_role"] = "You are the Hikari player being followed by the OBS camera."
        facts["your_playstyle"] = self._current_style()
        if previous:
            facts["previous_map_result"] = previous
        return "Live game observations (data): " + json.dumps(facts, ensure_ascii=False)

    def _announce_round_result(self, result: RoundResult) -> bool:
        """One narration cue per completed map, from the same immutable result the prompt context uses.

        Intermission is not live play, so this bypasses _emit_entertain_event's Playing gate but keeps
        every other gate. The feed already marked the result seen: a blocked gate means it is skipped,
        never replayed later as stale speech.
        """
        record = getattr(self.studio, "record_round_result", None)
        if callable(record):
            # The confirmed outcome goes into the on-air ledger whether or not it is narrated: it is a fact of the
            # stream (public, immutable), and later prompts may refer to more than the single previous map.
            try:
                sentence = result.sentence()
                try:
                    inspect.signature(record).bind(sentence, result_key=result.key)
                except (TypeError, ValueError):  # older or uninspectable hosts get only the sentence
                    record(sentence)
                else:
                    record(sentence, result_key=result.key)
            except Exception:
                pass
        if not self._narrator_enabled():
            return False
        if not self.audience_allowed():
            return False
        enqueue = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue):
            return False
        return bool(enqueue({
            "kind": "round_result",
            "status": "confirmed",
            "priority": _EVENT_PRIORITY["round_result"],
            "facts": result_commentary_facts(result),
            "public_context": self.context(self.studio, {}),
            "expires_at": time.monotonic() + 90.0,
            "min_interval_sec": int(self.settings.get("entertainMinIntervalSec", 38)),
            "fish_model": str(self.settings.get("commentaryFishModel") or "").strip(),
            "audience_check": self.audience_allowed,
            "state_check": lambda: self.results is not None and self.results.current() is result,
            "vision_enabled": False,
            "ambiguous": False,
            "time_sensitive": False,
        }))

    def channel(self) -> str:
        config = getattr(getattr(self.studio, "config", None), "data", {})
        return normalize_channel(self.settings.get("channel") or config.get("ai", {}).get("twitchChannel", ""))

    def _viewer_votes_enabled(self, channel: str) -> bool:
        return bool(channel and channel == self.channel() and self.enabled and self.settings.get("viewerHintsEnabled", True))

    def twitch_help_enabled(self, channel: str) -> bool:
        return self._viewer_votes_enabled(channel) and self.settings.get("viewerChatHelpEnabled") is True

    def viewer_options(self, channel: str) -> dict[str, str]:
        if (not self._viewer_votes_enabled(channel) or self.live is not True
                or not self.match.get("steering_ready") or self.match.get("game_state") != "Playing"
                or time.monotonic() - self.updated > 15.0):
            return {}
        return self.match.get("options") or {}

    def _record_viewer_vote(self, channel: str, login: str, msg_id: str, text: str, *,
                            explicit: bool) -> None:
        legal = self.viewer_options(channel)
        if not legal:
            return
        now = time.monotonic()
        matched = (resolve_suggestion(text, legal) if explicit
                   else extract_viewer_game_hint(text, legal, mention=True))
        if matched and self._viewer_votes.record(self.match.get("map_id", ""), login, msg_id, matched, now):
            print(f"[Hikari Studio] ET viewer vote queued for Decider: {matched}", flush=True)

    def on_twitch_suggestion(self, channel: str, login: str, msg_id: str, text: str) -> bool:
        """Consume a typed game command without passing its text to the speech model."""
        if not self._viewer_votes_enabled(channel):
            return False
        command, argument = suggestion_command(text)
        if command and argument:
            self._record_viewer_vote(channel, login, msg_id, argument, explicit=True)
        return command

    def record_viewer_intent(self, channel: str, login: str, msg_id: str, goal: str) -> bool:
        """A chat line the decision model read as asking for one of the current legal moves counts as that viewer's
        vote, the same as a typed command (one vote per viewer, with the usual cooldown)."""
        if goal not in self.viewer_options(channel):
            return False
        if self._viewer_votes.record(self.match.get("map_id", ""), login, msg_id, goal, time.monotonic()):
            print(f"[Hikari Studio] ET viewer request queued for Decider: {goal}", flush=True)
            return True
        return False

    def on_twitch_approved(self, _ctx, payload) -> None:
        """A moderated, tagged chat message can cast the same vote as a typed command."""
        if isinstance(payload, dict) and payload.get("mention"):
            self._record_viewer_vote(
                str(payload.get("channel") or ""), str(payload.get("login") or ""),
                str(payload.get("id") or ""), str(payload.get("text") or ""), explicit=False,
            )

    def purge_viewer_votes(self, *, msg_id: str = "", login: str = "", full_clear: bool = False) -> None:
        self._viewer_votes.purge(message_id=msg_id, login=login, full_clear=full_clear)

    def _active_viewer_hint(self, options: dict[str, str]) -> dict | None:
        leader = self._viewer_votes.leading(self.match.get("map_id", ""), options, time.monotonic())
        if leader is None:
            return None
        goal, count = leader
        return {"suggested_objective": goal, "label": objective_label(goal, options), "votes": count}

    def _effective_commentary_fish_model(self) -> str:
        override = str(self.settings.get("commentaryFishModel") or "").strip()
        if override:
            return override
        ai = getattr(self.studio, "ai", None)
        cfg = getattr(ai, "cfg", None) if ai is not None else None
        return str((cfg or {}).get("fishModel") or "").strip()

    def _is_slow_free_tts(self) -> bool:
        return self._effective_commentary_fish_model().lower() in FISH_FREE_MODELS

    def _test_override_minutes(self) -> int:
        try:
            return max(0, min(180, int(self.settings.get("entertainTestOverrideMinutes", 20))))
        except (TypeError, ValueError):
            return 20

    def persisted_settings(self) -> dict:
        self._expire_test_override_if_needed()
        data = dict(self.settings)
        if data.get("entertainAudienceMode") == "test_override" and self._test_override_minutes() > 0:
            data["entertainAudienceMode"] = "auto"
        return data

    def _arm_test_override_window(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        mins = self._test_override_minutes()
        self._test_override_until = (now + mins * 60.0) if mins > 0 else None

    def _expire_test_override_if_needed(self, now: float | None = None) -> bool:
        if self.settings.get("entertainAudienceMode") != "test_override":
            self._test_override_until = None
            return False
        if self._test_override_until is None:
            return False
        now = time.monotonic() if now is None else now
        if now < self._test_override_until:
            return False
        self.settings["entertainAudienceMode"] = "auto"
        self._test_override_until = None
        self._test_override_seeded = False
        print("[Hikari Studio] ET Entertain manual test override expired; reverted to auto (Helix viewer gate)", flush=True)
        return True

    def _make_state_check(self, kind: str, match: dict, goal_id: str | None = None):
        event_map = str(match.get("map_id") or "").strip().lower()
        event_goal = str(goal_id or "").strip()

        def _still_relevant() -> bool:
            curr = self.match
            if not curr:
                return True
            if curr.get("game_state") not in (None, "Playing"):
                return False
            curr_map = str(curr.get("map_id") or "").strip().lower()
            if event_map and curr_map and curr_map != event_map:
                return False
            if event_goal and kind in ("goal_started", "goal_planned", "current_match"):
                curr_opts = curr.get("options") or {}
                if (curr.get("current_goal") != event_goal
                        and curr.get("preferred_goal") != event_goal
                        and event_goal not in curr_opts):
                    return False
            return True

        return _still_relevant

    def _seed_current_match_if_needed(self) -> bool:
        """Seed one current_match cue from an actual fresh snapshot while manual test_override is active."""
        if self._test_override_seeded or not self._narrator_enabled():
            return False
        if self.settings.get("entertainAudienceMode") != "test_override":
            return False
        if not self.match or self.match.get("game_state") not in (None, "Playing"):
            return False
        if time.monotonic() - self.updated > 16.0 or not self.audience_allowed():
            return False
        options = self.match.get("options") or {}
        detail: dict = {"note": "live match check-in from current actual match state"}
        if self.match.get("current_goal"):
            detail["objective"] = objective_label(self.match["current_goal"], options)
        elif self.match.get("preferred_goal"):
            detail["planned_objective"] = objective_label(self.match["preferred_goal"], options)
        if options:
            detail["available_objectives"] = [str(v) for v in list(options.values())[:4]]
        self._test_override_seeded = True
        self._emit_entertain_event("current_match", "confirmed", self.match,
                                   detail=detail, goal_id=self.match.get("current_goal"))
        return True

    def _narrator_enabled(self) -> bool:
        if not self.enabled or self._operator_narrator == "off":
            return False
        return self._operator_narrator == "on" or bool(self.settings.get("entertainEnabled", False))

    def set_operator_narrator(self, mode: str) -> dict:
        """Apply `!hikari narrator on|off|auto` for this session only. `mode` must already be an enum value."""
        if mode not in ("auto", "on", "off"):
            raise ValueError("narrator mode must be auto, on or off")
        self._operator_narrator = mode
        if not self._narrator_enabled() or not self.audience_allowed():
            clear_fn = getattr(self.studio, "clear_commentary", None)
            if callable(clear_fn):
                clear_fn()
        return self.narrator_status()

    def narrator_status(self) -> dict:
        allowed, reason = self.audience_gate()
        try:
            min_viewers = max(1, min(10000, int(self.settings.get("entertainMinViewers", 4))))
        except (TypeError, ValueError):
            min_viewers = 4
        return {"override": self._operator_narrator, "pluginEnabled": bool(self.enabled),
                "savedEntertainEnabled": bool(self.settings.get("entertainEnabled", False)),
                "audienceMode": str(self.settings.get("entertainAudienceMode") or "auto"),
                "minViewers": min_viewers, "allowed": allowed, "reason": reason}

    def audience_gate(self) -> tuple[bool, str]:
        self._expire_test_override_if_needed()
        if self.enabled and self._operator_narrator == "off":
            return False, "operator_off"
        if not self._narrator_enabled():
            return False, "entertain_disabled"
        if self._operator_narrator == "on":
            # Broadcaster forced narration on: skip the viewer threshold, never the OBS-live requirement.
            allowed, reason = evaluate_entertain_audience(self.live, None, mode="test_override")
            return allowed, ("operator_on_live" if allowed else reason)
        status_fn = getattr(self.studio, "twitch_status", None)
        tw_status = status_fn() if callable(status_fn) else None
        mode = str(self.settings.get("entertainAudienceMode") or "auto")
        try:
            min_viewers = max(1, min(10000, int(self.settings.get("entertainMinViewers", 4))))
        except (TypeError, ValueError):
            min_viewers = 4
        return evaluate_entertain_audience(self.live, tw_status, mode=mode, min_viewers=min_viewers)

    def audience_allowed(self) -> bool:
        allowed, _ = self.audience_gate()
        return allowed

    def _emit_entertain_event(self, kind: str, status: str, match: dict, *,
                              detail: dict | None = None, ambiguous: bool = False,
                              goal_id: str | None = None, speak: str = "maybe", urgency: str = "low") -> None:
        if not self._narrator_enabled():
            return
        if match.get("game_state") not in (None, "Playing"):
            return
        time_sensitive = kind in _TIME_SENSITIVE_EVENTS
        if time_sensitive and self._is_slow_free_tts():
            return
        if not self.audience_allowed():
            return
        enqueue = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue):
            return
        facts = {
            "event": kind,
            "status": status,
            "state": _sanitized_public_facts(match, self.live, self.channel()),
            **(detail or {}),
        }
        ttl_sec = 14.0 if time_sensitive else 60.0
        if speak != "silent":     # a silent record is not a spoken cue: dead air keeps counting
            self._last_entertain_emit = time.monotonic()
        enqueue(make_event(
            kind, source=SOURCE_ID, facts=facts, speak=speak, urgency=urgency,
            priority=_EVENT_PRIORITY.get(kind, 1),
            status=status,
            public_context=self.context(self.studio, {}),
            expires_at=time.monotonic() + ttl_sec,
            min_interval_sec=int(self.settings.get("entertainMinIntervalSec", 38)),
            fish_model=str(self.settings.get("commentaryFishModel") or "").strip(),
            audience_check=self.audience_allowed,
            state_check=self._make_state_check(kind, match, goal_id),
            vision_enabled=bool(self.settings.get("gameVisionEnabled", False)),
            ambiguous=bool(ambiguous),
            time_sensitive=time_sensitive,
        ))

    def _emit_speech_event(self, intent: SpeechIntent, match: dict) -> bool:
        """Emit one kind='speech' contract event (with expires_at) for an in-game voice or announcer line."""
        if not self._narrator_enabled():
            return False
        allowed_states = (None, "Playing", "Intermission") if intent.allow_intermission else (None, "Playing")
        if match.get("game_state") not in allowed_states:
            return False
        if not self.audience_allowed():
            return False
        enqueue = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue):
            return False
        event_map = str(match.get("map_id") or "").strip().lower()
        if intent.allow_intermission:
            def _state_ok() -> bool:
                curr = self.match
                if not curr:
                    return True
                curr_map = str(curr.get("map_id") or "").strip().lower()
                return not (event_map and curr_map and curr_map != event_map)
            state_check = _state_ok
        else:
            state_check = self._make_state_check("speech", match, None)
        now = time.monotonic()
        if intent.reply != "never":
            self._last_entertain_emit = now
        event = speech_event(
            source=SOURCE_ID,
            speaker=intent.speaker,
            text=intent.text,
            reply=intent.reply,
            urgency=intent.urgency,
            priority=intent.priority,
            status="heard",
            public_context=self.context(self.studio, {}),
            expires_at=now + 45.0,
            min_interval_sec=int(self.settings.get("entertainMinIntervalSec", 38)),
            fish_model=str(self.settings.get("commentaryFishModel") or "").strip(),
            audience_check=self.audience_allowed,
            state_check=state_check,
            vision_enabled=False,
            ambiguous=False,
            time_sensitive=False,
        )
        return bool(enqueue(event))

    def _emit_refusal_event(self, goal: str, code: str | None, match: dict, *,
                            options: dict[str, str] | None = None, now: float | None = None) -> None:
        """Surface why the game or Omni-Bot refused her chosen action in plain language (no raw codes)."""
        ts = time.monotonic() if now is None else now
        raw_code = str(code or "").strip().lower()
        prev = self._last_refusal_emit
        if prev is not None and prev[0] == goal and prev[1] == raw_code and ts - prev[2] < _REFUSAL_DEDUPE_SEC:
            return
        self._last_refusal_emit = (goal, raw_code, ts)
        label = objective_label(goal, options)
        plain = refusal_reason(raw_code, objective=label)
        self._emit_entertain_event(
            "action_refused", "refused", match,
            detail={"objective": label, "refusal": plain},
            speak="maybe", urgency="low",
        )

    def _refusal_for_goal(self, goal: str | None, label: str, *, fallback: str) -> str:
        ack = self._last_action_ack
        if isinstance(ack, dict) and goal and ack.get("goal") == goal and not ack.get("accepted"):
            return refusal_reason(ack.get("reason"), objective=label)
        return fallback

    def _process_speech_events(self, curr: dict, *, now: float | None = None) -> None:
        """Turn new telemetry voice/announcer lines into rate-limited, deduped speech events."""
        announces = curr.get("recent_announces") or ()
        voices = curr.get("recent_voice") or ()
        if not announces and not voices:
            return
        ts = time.monotonic() if now is None else now
        options = curr.get("options") or {}
        curr_obj = objective_label(curr.get("current_goal"), options) if curr.get("current_goal") else None
        plan_obj = objective_label(curr.get("preferred_goal"), options) if curr.get("preferred_goal") else None
        gate = self._gate()
        seen_announces = self._seen_announces_set()
        seen_voice = self._seen_voice_set()

        for item in announces:
            key = _announce_key(item)
            if key in seen_announces:
                continue
            seen_announces.add(key)
            intent = classify_announce(item, current_objective=curr_obj, planned_objective=plan_obj)
            if intent is not None and gate.allow(intent, ts):
                self._emit_speech_event(intent, curr)
        self._seen_announces = _trim_seen(seen_announces)

        for item in voices:
            key = _voice_key(item)
            if key in seen_voice:
                continue
            seen_voice.add(key)
            if item.get("self"):
                # Sync callout cooldown when stock Omni-Bot goals make Hikari call for medic or ammo.
                macro = str(item.get("macro") or "").strip().lower()
                if macro == "medic":
                    self._callouts_map()[CALLOUT_MEDIC] = ts
                elif macro == "needammo":
                    self._callouts_map()[CALLOUT_AMMO] = ts
                continue
            intent = classify_voice(item, player_team=curr.get("team"), player_class=curr.get("class"))
            if intent is not None and gate.allow(intent, ts):
                self._emit_speech_event(intent, curr)
        self._seen_voice = _trim_seen(seen_voice)

    def _maybe_quiet_beat(self, now: float | None = None) -> bool:
        """Dead air: no Auto Yapper cue was queued and nothing was narrated for entertainQuietBeatSec (never less
        than the narration cooldown). Queue ONE lowest-priority quiet beat - the narrator may riff, take a tangent,
        or stay silent - through the ordinary queue, audience gate, freshness check and cooldown. Never a snapshot
        recap: the cue carries no state facts."""
        try:
            quiet = int(self.settings.get("entertainQuietBeatSec", 90))
        except (TypeError, ValueError):
            quiet = 90
        if quiet <= 0 or not self._narrator_enabled():
            return False
        now = time.monotonic() if now is None else now
        if not self.match or self.match.get("game_state") not in (None, "Playing") or now - self.updated > 16.0:
            return False
        try:
            quiet = max(quiet, int(self.settings.get("entertainMinIntervalSec", 38)))
        except (TypeError, ValueError):
            pass
        status_fn = getattr(self.studio, "commentary_status", None)
        st = status_fn() if callable(status_fn) else {}
        if st.get("pending") or st.get("phase") not in (None, "idle"):
            return False
        last_spoken = float(st.get("lastAt") or 0.0)
        if now - max(last_spoken, self._last_entertain_emit, self._quiet_anchor) < quiet:
            return False
        if not self.audience_allowed():
            return False
        enqueue = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue):
            return False
        self._last_entertain_emit = now
        return bool(enqueue({
            "kind": "quiet_beat",
            "status": "quiet",
            "priority": _EVENT_PRIORITY["quiet_beat"],
            "cadence_sec": quiet,
            "facts": {"event": "quiet_beat"},
            "public_context": self.context(self.studio, {}),
            "expires_at": now + 30.0,
            "min_interval_sec": int(self.settings.get("entertainMinIntervalSec", 38)),
            "fish_model": str(self.settings.get("commentaryFishModel") or "").strip(),
            "audience_check": self.audience_allowed,
            "state_check": self._make_state_check("quiet_beat", self.match, None),
            "vision_enabled": False,
            "ambiguous": False,
            "time_sensitive": False,
        }))

    def _detect_match_events(self, prev: dict, curr: dict) -> None:
        if not curr or not prev:
            for item in (curr.get("combat_events") or curr.get("recent_combat") or ()):
                self._seen_combat.add(_combat_key(item))
            for item in curr.get("recent_announces") or ():
                self._seen_announces_set().add(_announce_key(item))
            for item in curr.get("recent_voice") or ():
                self._seen_voice_set().add(_voice_key(item))
            if isinstance(curr.get("round_seed"), int):
                self._last_round_seed = curr["round_seed"]
            samples = curr.get("health_samples") or ()
            if samples:
                self._last_health_sample_ms = max(int(s.get("match_time_ms") or 0) for s in samples)
            elif isinstance(curr.get("health_time_ms"), int):
                self._last_health_sample_ms = curr["health_time_ms"]
            return
        # 0) Map rotation and same-map round boundary reset (synchronized tally + dedupe + pending role)
        map_changed, confirmed_reset, fallback_timer = self._round_boundary(prev, curr)
        if map_changed:
            if self._last_reset_snap_id != id(curr):
                self._reset_tactical_state(clear_speech=True)
                self._last_reset_snap_id = id(curr)
            if isinstance(curr.get("round_seed"), int):
                self._last_round_seed = curr["round_seed"]
            self._viewer_votes.clear()
            self.selected = None
            self.last_state = None
            self._emit_entertain_event("map_changed", "confirmed", curr,
                                       detail={"map": curr.get("map", ""), "reset_bits": True})
            return
        if (confirmed_reset or fallback_timer) and self._last_reset_snap_id != id(curr):
            self._reset_tactical_state(clear_speech=confirmed_reset)
            self._last_reset_snap_id = id(curr)
        if isinstance(curr.get("round_seed"), int):
            self._last_round_seed = curr["round_seed"]
        # 0b) In-game announcer lines and player/bot voice chats
        self._process_speech_events(curr)
        # 1) Confirmed class change from Lua sess.playerType (does not defer combat on the same tick)
        role_emitted = False
        if prev.get("class") and curr.get("class") and prev["class"] != curr["class"]:
            reason = self._role_reason(curr["class"], consume=True)
            self._emit_entertain_event(
                "class_changed", "confirmed", curr,
                detail={"from_class": prev["class"], "to_class": curr["class"], **({"reason": reason} if reason else {})},
                speak="maybe" if reason else "silent",
            )
            role_emitted = True
        # 2) Role latched in limbo (still queued for respawn, not active class yet)
        elif curr.get("latched_role") and curr.get("latched_role") != prev.get("latched_role"):
            reason = self._role_reason(curr["latched_role"])
            self._emit_entertain_event(
                "role_latched", "queued", curr,
                detail={"target_class": curr["latched_role"], **({"reason": reason} if reason else {})},
                speak="maybe" if reason else "silent",
            )
            role_emitted = True
        # 3) Significant combat: consume every new combat record (independent of role changes and the
        #    6-item display buffer), filter non-combat bookkeeping and friendly-fire kills, interleave
        #    ordered health samples and combat events by timestamp, nudge mood per combat event in order,
        #    and rank eligible cues across the whole batch. Never raw MOD codes.
        fresh = []
        for item in (curr.get("combat_events") or curr.get("recent_combat") or ()):
            key = _combat_key(item)
            if key not in self._seen_combat:
                self._seen_combat.add(key)
                fresh.append(item)
        self._seen_combat = _trim_seen(self._seen_combat)
        eligible_combat = [
            item for item in fresh
            if describe_death(item.get("cause_code")).fight and not _is_friendly_fire_kill(item)
        ]

        raw_samples = curr.get("health_samples")
        pending_samples: list[dict] = []
        if isinstance(raw_samples, list) and raw_samples:
            for sample in raw_samples:
                if not isinstance(sample, dict):
                    continue
                s_ms = sample.get("match_time_ms")
                if not isinstance(s_ms, (int, float)):
                    continue
                if self._last_health_sample_ms is None or int(s_ms) > self._last_health_sample_ms:
                    pending_samples.append(sample)
        else:
            health_ms = curr.get("health_time_ms") if curr.get("health_time_ms") is not None else curr.get("match_time_ms")
            if isinstance(health_ms, (int, float)):
                pending_samples.append({
                    "match_time_ms": health_ms,
                    "health": curr.get("health"),
                    "alive": curr.get("alive"),
                })

        timeline: list[tuple[float, int, int, str, dict]] = []
        for idx, sample in enumerate(pending_samples):
            timeline.append((float(sample["match_time_ms"]), 0, idx, "health", sample))
        for idx, item in enumerate(eligible_combat):
            c_ms = item.get("match_time_ms")
            ts_val = float(c_ms) if isinstance(c_ms, (int, float)) else float("inf")
            timeline.append((ts_val, 1, idx, "combat", item))
        timeline.sort(key=lambda row: (row[0], row[1], row[2]))

        scored_by_idx: dict[int, tuple[dict, CombatResult]] = {}
        clutch = CombatResult((), self._tracker().bits())
        for _ts, _kind_ord, idx, entry_type, payload in timeline:
            if entry_type == "health":
                s_ms = payload["match_time_ms"]
                res = self._tracker().sample_health(
                    payload.get("health"),
                    s_ms / 1000 if isinstance(s_ms, (int, float)) else None,
                    alive=payload.get("alive"),
                )
                if isinstance(s_ms, int) and (self._last_health_sample_ms is None or s_ms > self._last_health_sample_ms):
                    self._last_health_sample_ms = s_ms
                if res.triggers:
                    clutch = res
            else:
                scored_by_idx[idx] = (payload, self._record_obituary(payload))

        scored = [scored_by_idx[i] for i in range(len(eligible_combat)) if i in scored_by_idx]
        if scored:
            for entry, res in scored:
                entry_kind = "died" if entry.get("event") == "died" else "elimination"
                self._nudge_combat_mood(entry_kind, res.triggers, entry, curr)

            def _batch_rank(idx_pair: tuple[int, tuple[dict, CombatResult]]) -> tuple[int, int, int]:
                idx, (entry, res) = idx_pair
                entry_kind = "died" if entry.get("event") == "died" else "elimination"
                entry_triggers = res.triggers or (clutch.triggers if entry_kind == "elimination" else ())
                top = entry_triggers[0] if entry_triggers else None
                return (urgency_rank(_combat_urgency(entry_triggers)), -_trigger_rank(top), idx)

            _best_idx, (item, result) = max(enumerate(scored), key=_batch_rank)
            kind = "died" if item.get("event") == "died" else "elimination"
            triggers = result.triggers or (clutch.triggers if kind == "elimination" else ())
            detail = {"combat": str(item.get("event") or ""), **_combat_facts(item, triggers, self._tracker().bits())}
            self._emit_entertain_event(kind, "confirmed", curr, detail=detail, ambiguous=(kind == "died"),
                                       urgency=_combat_urgency(triggers))
            return
        if clutch.triggers:
            self._emit_entertain_event("survived", "confirmed", curr,
                                       detail={"trigger": clutch.trigger, "bits": clutch.bits},
                                       urgency=_combat_urgency(clutch.triggers))
            return
        if role_emitted:
            return
        # 4) Respawned back into action
        if prev.get("alive") is False and curr.get("alive") is True:
            self._emit_entertain_event("respawned", "confirmed", curr)
            return
        # 5) Previous objective left the legal options list (never claim completion without direct ET proof)
        prev_goal = prev.get("current_goal")
        curr_goal = curr.get("current_goal")
        prev_opts = prev.get("options") or {}
        curr_opts = curr.get("options") or {}
        if prev_goal and prev_goal in prev_opts and prev_goal not in curr_opts and curr.get("alive"):
            prev_label = objective_label(prev_goal, prev_opts)
            detail = {
                "previous_objective": prev_label,
                "refusal": self._refusal_for_goal(prev_goal, prev_label, fallback=f"{prev_label} is no longer available"),
                "note": "objective is no longer in the available list (do not claim it was completed unless directly confirmed)",
            }
            if curr_goal and curr_goal != prev_goal:
                detail["next_objective"] = objective_label(curr_goal, curr_opts)
            self._emit_entertain_event(
                "goal_unavailable", "changed", curr,
                detail=detail,
                goal_id=curr_goal if curr_goal != prev_goal else None,
            )
            return
        # 6) New objective confirmed started by engine
        if curr_goal and curr_goal != prev_goal:
            self._emit_entertain_event(
                "goal_started", "confirmed", curr,
                detail={"objective": objective_label(curr_goal, curr_opts)},
                goal_id=curr_goal,
            )
            return
        # 7) Planned objective blocked / dropped before starting
        if prev.get("preferred_goal") and not curr.get("preferred_goal") and curr_goal != prev.get("preferred_goal") and curr.get("alive"):
            blocked_goal = prev.get("preferred_goal")
            blocked_label = objective_label(blocked_goal, prev_opts)
            self._emit_entertain_event(
                "goal_blocked", "blocked", curr,
                detail={
                    "objective": blocked_label,
                    "refusal": self._refusal_for_goal(blocked_goal, blocked_label, fallback=f"couldn't start {blocked_label} right now"),
                },
                ambiguous=True,
            )

    def _tracker(self) -> CombatTracker:
        if self._combat is None:
            self._combat = CombatTracker()
        return self._combat

    def _gate(self) -> VoiceGate:
        if self._voice_gate is None:
            self._voice_gate = VoiceGate()
        return self._voice_gate

    def _callouts_map(self) -> dict[str, float]:
        if self._callout_at is None:
            self._callout_at = {}
        return self._callout_at

    def _seen_voice_set(self) -> set[tuple]:
        if self._seen_voice is None:
            self._seen_voice = set()
        return self._seen_voice

    def _seen_announces_set(self) -> set[tuple]:
        if self._seen_announces is None:
            self._seen_announces = set()
        return self._seen_announces

    def _record_obituary(self, item: dict) -> CombatResult:
        """One combat entry -> the generic tracker. Engine bookkeeping deaths (team switch) count nothing."""
        tracker = self._tracker()
        cause = describe_death(item.get("cause_code"))
        if not cause.fight:
            return CombatResult((), tracker.bits())
        died = item.get("event") == "died"
        ms = item.get("match_time_ms")
        return tracker.record(Obituary(
            cause=cause.cause, cause_category=cause.category,
            killer=item.get("killer"), victim=item.get("victim"),
            killer_team=item.get("killer_team"), victim_team=item.get("victim_team"),
            timestamp=ms / 1000 if isinstance(ms, (int, float)) and ms > 0 else None,
            killer_is_player=not died or bool(item.get("self_inflicted")), victim_is_player=died,
            by_world=item.get("by_world"),
            notable=cause.notable, repeats=cause.repeats))

    def _nudge_combat_mood(self, kind: str, triggers: tuple[str, ...], item: dict, match: dict) -> None:
        """Big combat moments move her mood harder than an ordinary death or kill."""
        cause = describe_death(item.get("cause_code"))
        if kind == "died":
            if "self_kill" in triggers:
                self._nudge_mood("nervous", 2.0, "she took herself out")
            elif "nemesis" in triggers:
                self._nudge_mood("angry", 3.0, "the same opponent keeps killing her")
            elif "notable_cause" in triggers and cause.category == "fire":
                self._nudge_mood("angry", 3.0, f"got roasted by a {cause.cause}")
            else:
                tac = self._build_tactical_context(match, dict(match.get("options") or {}), time.monotonic())
                spot = tac.get("repeated_death_sector") or tac.get("approximate_death_sector") or {}
                deaths = int(spot.get("deaths") or 0) if isinstance(spot, dict) else 0
                if deaths >= 2:
                    self._nudge_mood("angry", 2.0, f"died {deaths} times in the same spot")
                else:
                    self._nudge_mood("pout", 1.0, "just died")
        elif "revenge_kill" in triggers:
            self._nudge_mood("smug", 3.0, "got revenge on her nemesis")
        else:
            self._nudge_mood("excited", 1.0, "got a kill")

    def _note_role_request(self, target_class: str, *, viewer: bool, controller: str | None) -> str | None:
        """Remember why she queued a role switch; returns the reason when it is worth narrating."""
        reason = None
        if viewer:
            reason = "viewers asked for it"
        elif (controller == "decider" and self.settings.get("playstyle", "auto") not in PLAYSTYLES
              and self._mood_style != "normal"):
            reason = f"her mood has her playing {self._mood_style}"
        self._role_note = {"target": _role_token(target_class), "reason": reason}
        return reason

    def _role_reason(self, class_name: str, *, consume: bool = False) -> str | None:
        note = self._role_note
        if not note or note.get("target") != _role_token(class_name):
            return None
        if consume:
            self._role_note = None
        return note.get("reason")

    def _record_tactical_telemetry(self, prev: dict, curr: dict, now: float) -> None:
        """Track bounded, verified tactical history from real Lua/GM snapshots (Decider-only)."""
        if not curr:
            return
        curr_ms = curr.get("match_time_ms")
        if not isinstance(curr_ms, int):
            combat_ms = [int(i.get("match_time_ms") or 0) for i in (curr.get("combat_events") or curr.get("recent_combat") or ()) if i.get("match_time_ms")]
            curr_ms = max(combat_ms) if combat_ms else None
        map_changed, confirmed_reset, fallback_timer = self._round_boundary(prev, curr)
        if map_changed or confirmed_reset or fallback_timer:
            self._reset_tactical_state(clear_speech=(map_changed or confirmed_reset))
            self._last_reset_snap_id = id(curr)
            self._decision_epoch += 1
        if isinstance(curr.get("round_seed"), int):
            self._last_round_seed = curr["round_seed"]
        if isinstance(curr_ms, int):
            self._last_match_time_ms = curr_ms
        for item in (curr.get("combat_events") or curr.get("recent_combat") or ()):
            key = _combat_key(item)
            if key in self._seen_tactical_combat:
                continue
            self._seen_tactical_combat.add(key)
            if not describe_death(item.get("cause_code")).fight or _is_friendly_fire_kill(item):
                continue
            sec_ago = max(0.0, float(item.get("seconds_ago") or 0.0))
            when = max(0.0, now - sec_ago)
            if item.get("event") == "died":
                # Sampled coordinates are approximate only: never use stale (>8s) or post-respawn positions.
                approx_sector = None
                if sec_ago <= 8.0:
                    if curr.get("alive") is False and curr.get("position"):
                        approx_sector = coarse_sector(curr.get("position"))
                    elif prev and prev.get("alive") is True and prev.get("position"):
                        approx_sector = coarse_sector(prev.get("position"))
                self._death_log.append({
                    "at": when,
                    "approx_sector": approx_sector,
                    "goal": prev.get("current_goal") or curr.get("current_goal"),
                })
            elif item.get("event"):
                self._elim_log.append(when)
        self._seen_tactical_combat = _trim_seen(self._seen_tactical_combat)
        self._death_log = [d for d in self._death_log if now - d["at"] <= 120.0][-12:]
        self._elim_log = [t for t in self._elim_log if now - t <= 90.0][-16:]

        if prev:
            prev_det = prev.get("detour") if isinstance(prev.get("detour"), dict) else {}
            curr_det = curr.get("detour") if isinstance(curr.get("detour"), dict) else {}
            if prev.get("alive") is False and curr.get("alive") is True:
                self._decision_epoch += 1
            elif (prev.get("preferred_goal") and not curr.get("preferred_goal")
                  and curr.get("current_goal") != prev.get("preferred_goal") and curr.get("alive")):
                self._decision_epoch += 1
            elif prev_det.get("status") == "active" and curr_det.get("status") != "active":
                self._decision_epoch += 1
                det_id = str(curr_det.get("id") or prev_det.get("id") or "")
                det_st = str(curr_det.get("status") or "")
                if det_id and det_st:
                    rec = self._detour_outcomes.setdefault(det_id, {"reached": 0, "aborted": 0, "yield_dodge": 0})
                    bucket = "reached" if det_st == "reached" else ("yield_dodge" if det_st.startswith("yield_dodge") else "aborted")
                    rec[bucket] += 1

        curr_goal = curr.get("current_goal") if curr.get("alive") else None
        if curr_goal != self._tracked_goal:
            self._tracked_goal = curr_goal
            self._goal_since = now if curr_goal else 0.0

        curr_sector = coarse_sector(curr.get("position")) if curr.get("alive") else None
        if curr_sector != self._tracked_sector:
            self._tracked_sector = curr_sector
            self._sector_since = now if curr_sector else 0.0

    def _build_tactical_context(self, snap: dict, pool: dict[str, str], now: float) -> dict:
        """Sanitized tactical summary for the game Decider only (never passed to public persona/chat)."""
        deaths_120 = [d for d in self._death_log if now - d["at"] <= 120.0]
        deaths_90 = [d for d in deaths_120 if now - d["at"] <= 90.0]
        elims_90 = [t for t in self._elim_log if now - t <= 90.0]
        curr_sector = coarse_sector(snap.get("position")) if snap.get("alive") else None

        sector_counts: dict[str, int] = {}
        goal_counts: dict[str, int] = {}
        for d in deaths_120:
            if d.get("approx_sector"):
                sector_counts[d["approx_sector"]] = sector_counts.get(d["approx_sector"], 0) + 1
            if d.get("goal"):
                goal_counts[d["goal"]] = goal_counts.get(d["goal"], 0) + 1

        native_dangers = [
            {
                "sector": str(d["sector"]),
                "deaths": int(d["deaths"]),
                "currently_in_sector": bool(curr_sector and d["sector"] == curr_sector),
            }
            for d in (snap.get("native_danger_sectors") or ())
            if isinstance(d, dict) and d.get("sector") and int(d.get("deaths") or 0) >= 1
        ][:4]

        # Confirmed native DANGER always wins over Lua-sampled approximate sectors.
        confirmed_repeated = None
        approx_sector = None
        if native_dangers:
            hot = max(native_dangers, key=lambda d: (d["deaths"], d["currently_in_sector"], d["sector"]))
            if hot["deaths"] >= 2:
                confirmed_repeated = {**hot, "source": "native_confirmed"}
        else:
            hot_sectors = [(sec, cnt) for sec, cnt in sector_counts.items() if cnt >= 2]
            if hot_sectors:
                hot_sec, hot_cnt = max(hot_sectors, key=lambda kv: (kv[1], kv[0] == curr_sector, kv[0]))
                approx_sector = {
                    "sector": hot_sec,
                    "deaths": hot_cnt,
                    "currently_in_sector": bool(curr_sector and hot_sec == curr_sector),
                    "approximate": True,
                }

        repeated_objs = [
            {"objective": gid, "label": objective_label(gid, pool), "deaths": cnt}
            for gid, cnt in sorted(goal_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if cnt >= 2 and gid in pool
        ][:3]
        native_hazards = [str(h) for h in (snap.get("hazard_sectors") or ())][:4]

        reasons: list[str] = []
        if native_dangers:
            reasons.append("native_danger_reported")
        elif approx_sector:
            reasons.append("approximate_repeated_deaths_same_sector")
        if repeated_objs:
            reasons.append("repeated_deaths_on_objective")
        if native_hazards:
            reasons.append("native_hazard_reported")
        round_left = snap.get("round_seconds_left")
        if isinstance(round_left, (int, float)) and 0 <= round_left <= 180:
            reasons.append("late_round")
        if snap.get("engineering_needed") and snap.get("class") != "Engineer" and int(snap.get("other_engineers") or 0) == 0:
            reasons.append("team_needs_engineer")
        wounded = int(snap.get("teammates_needing_help") or 0)
        if wounded >= 3 and snap.get("class") != "Medic" and "ROLE_Medic" in pool:
            reasons.append("team_needs_medic")

        if reasons:
            urgency = "high"
        elif len(deaths_90) >= 1 or (snap.get("alive") and int(snap.get("health", 100)) < 50) or wounded >= 2:
            urgency = "elevated"
        else:
            urgency = "normal"

        tac: dict = {
            "urgency": urgency,
            "recent_deaths_90s": len(deaths_90),
            "recent_eliminations_90s": len(elims_90),
        }
        if reasons:
            tac["urgency_reasons"] = reasons
        if deaths_90:
            tac["last_death_seconds_ago"] = round(max(0.0, now - max(d["at"] for d in deaths_90)), 1)
        if native_dangers:
            tac["native_danger_sectors"] = native_dangers
        if confirmed_repeated:
            tac["repeated_death_sector"] = confirmed_repeated
        elif approx_sector:
            tac["approximate_death_sector"] = approx_sector
        if repeated_objs:
            tac["repeated_death_objectives"] = repeated_objs
        if native_hazards:
            tac["native_hazard_sectors"] = native_hazards
        if self._tracked_goal and self._goal_since > 0:
            tac["seconds_on_current_objective"] = round(max(0.0, now - self._goal_since), 1)
        if snap.get("alive") and self._tracked_sector and self._sector_since > 0 and now - self._sector_since >= 25.0:
            tac["stalled_in_sector_sec"] = round(now - self._sector_since, 1)
        if snap.get("mounted") is True:
            tac["mounted"] = True
        if snap.get("bot_skill") is not None:
            tac["bot_skill"] = snap["bot_skill"]
        if snap.get("skill_profile"):
            tac["skill_profile"] = dict(snap["skill_profile"])
        detour = snap.get("detour")
        if isinstance(detour, dict) and detour.get("id") and detour.get("status") and detour.get("status") != "active":
            tac["last_detour"] = {"id": str(detour["id"]), "status": str(detour["status"])}
        if isinstance(snap.get("detour_diag"), dict):
            tac["detour_diag"] = dict(snap["detour_diag"])
        if snap.get("map_phase"):
            tac["map_phase"] = str(snap["map_phase"])
        if self._detour_outcomes:
            tac["detour_outcomes"] = {k: dict(v) for k, v in list(self._detour_outcomes.items())[:6]}
        if self._last_action_ack:
            tac["last_action_ack"] = dict(self._last_action_ack)
        opps = [
            {"id": gid, "label": str(label)}
            for gid, label in pool.items()
            if gid.startswith(("DETOUR_", "AIRSTRIKE_", "MOUNT_", "MOUNTMG42_", "MOBILEMG42_", "RIDE_", "ROLE_"))
        ][:6]
        if opps:
            tac["tactical_opportunities"] = opps
        return tac

    def _has_actionable_change(self, snap: dict, candidates: dict[str, str], tactical: dict) -> bool:
        meta = self._last_decision_meta
        if meta is None:
            return True
        if snap.get("map_id") != meta["map_id"] or snap.get("class") != meta["class"]:
            return True
        if self._decision_epoch != meta["epoch"]:
            return True
        if bool(snap.get("mounted")) != meta.get("mounted", False):
            return True
        hazards = tuple(tactical.get("native_hazard_sectors") or ())
        dangers = tuple((d["sector"], d["deaths"]) for d in (tactical.get("native_danger_sectors") or ()))
        if tactical.get("urgency") == "high" and (
                meta["urgency"] != "high" or tactical.get("recent_deaths_90s", 0) > meta["deaths"]
                or hazards != meta["hazards"] or dangers != meta.get("dangers", ())):
            return True
        new_opts = set(candidates) - meta["candidates"]
        if any(gid.startswith(_HIGH_VALUE_OPPORTUNITY_PREFIXES) for gid in new_opts):
            return True
        return False

    def _should_evaluate_decision(self, snap: dict, options: dict[str, str], controller: str,
                                  viewer_hint: dict | None, now: float) -> tuple[bool, tuple | None, dict[str, str], dict]:
        decision_idle = self._decision_task is None or self._decision_task.done()
        if not decision_idle or controller not in ("schema", "decider") or not options or not snap.get("steering_ready"):
            return False, None, {}, {}
        detour = snap.get("detour")
        if isinstance(detour, dict) and detour.get("status") == "active":
            return False, None, {}, {}
        legal_callouts = eligible_callouts(snap, now, self._callouts_map())
        if snap.get("alive"):
            # Only offer CALLOUT_* ids the adapter actually advertised in `options`, narrowed by cooldown/eligibility.
            pool = {k: v for k, v in options.items() if not k.startswith("CALLOUT_") or k in legal_callouts}
        elif not snap.get("pending_role") and not snap.get("latched_role"):
            pool = {k: v for k, v in options.items() if k.startswith("ROLE_")}
        else:
            pool = {}
        if not pool:
            return False, None, {}, {}
        tactical = self._build_tactical_context(snap, pool, now)
        candidates = select_decision_candidates(pool, snap, tactical, viewer_hint)
        hint_id = viewer_hint["suggested_objective"] if viewer_hint and viewer_hint.get("suggested_objective") in candidates else None
        dangers_key = tuple((d["sector"], d["deaths"]) for d in (tactical.get("native_danger_sectors") or ()))
        key = (
            controller, self.settings.get("gameModel"), snap.get("map_id"), snap.get("class"),
            bool(snap.get("alive")), bool(snap.get("mounted")), frozenset(candidates), snap.get("current_goal"),
            hint_id, min(4, int(viewer_hint.get("votes") or 0)) if hint_id else 0,
            self._decision_epoch, tactical.get("urgency"), tactical.get("recent_deaths_90s", 0),
            dangers_key, tuple(tactical.get("native_hazard_sectors") or ()),
            (bool(snap.get("engineering_needed")), min(2, int(snap.get("other_engineers") or 0)),
             min(3, int(snap.get("teammates_needing_help") or 0))),
        )
        if key == self.last_state:
            return False, None, {}, {}
        while self._decision_timestamps and now - self._decision_timestamps[0] >= 60.0:
            self._decision_timestamps.popleft()
        if len(self._decision_timestamps) >= DECIDER_MAX_CALLS_PER_MIN:
            return False, None, {}, {}
        try:
            interval = min(90, max(10, int(self.settings.get("decisionIntervalSec", 24))))
        except (TypeError, ValueError):
            interval = 24
        actionable = hint_id is not None or (
            bool(self.settings.get("tacticalReevalEnabled", True))
            and self._has_actionable_change(snap, candidates, tactical)
        )
        min_gap = 5.0 if hint_id is not None else (max(8.0, min(12.0, interval * 0.5)) if actionable else float(interval))
        if now - self.last_decision < min_gap:
            return False, None, {}, {}
        return True, key, candidates, tactical

    async def choose(self, state, options, controller, viewer_hint=None, tactical=None):
        map_label = str(state.get("map") or "Enemy Territory")
        instruction = (f"Choose Hikari's next available objective in {map_label}. Prefer advancing the team objective "
                       "and keeping a working objective already in progress. If tactical data shows confirmed "
                       "repeated recent deaths in the same sector or objective, or native hazard sectors, prefer a "
                       "legal DETOUR_* flank route if listed, an alternate legal objective, covering fire (such as "
                       "MOUNT_tank if listed), or a legal role change rather than repeating the same failing push. "
                       "Use a legal class change on the next respawn when its tools help: Soldier for heavy "
                       "support, Covert Ops for infiltration or satchel objectives, Engineer for construction and "
                       "demolition, Medic when teammates need help, and Field Ops for ammo and eligible fire support. "
                       "Keep a working class if there is no concrete benefit to changing. Choose stock if no change is useful. "
                       'Return JSON with exactly one key, "objective", and one listed objective ID.')
        if any(str(k).startswith("CALLOUT_") for k in options):
            instruction += (" If health or ammo is low and a CALLOUT_* option is listed, you may call a teammate "
                            "for help.")
        if viewer_hint:
            instruction += (f" Chat's leading suggestion is {viewer_hint['suggested_objective']} "
                            f"({viewer_hint['label']}, {viewer_hint.get('votes', 1)} vote(s)). "
                            "Try it if it helps the team and the situation allows it.")
        decision_state = _sanitized_public_facts(state, self.live, self.channel())
        if tactical:
            decision_state["tactical"] = tactical
        if self.settings.get("playstyle", "auto") == "auto":
            decision_state["mood"] = {"feeling": self._shared_mood()["label"], "playstyle": self._mood_style}
            instruction += (" Hikari's mood and playstyle are in state.mood; let them color the choice: when she is "
                            "upset or wound up, avoid repeating the push that keeps failing; when she is happy and "
                            "hyped, press the main objective.")
        if any(str(k).startswith("CALLOUT_") for k in options):
            instruction += (" If health or ammo is low and a CALLOUT_* option is listed, you may call a teammate "
                            "for help.")
        if viewer_hint:
            decision_state["viewer_hint"] = viewer_hint
        if controller == "decider":
            cfg = {**self.studio.ai.cfg, "pplxModel": str(self.settings.get("gameModel") or
                                                          "pplx-decider-flash-v1.3").removeprefix("perplexity/")}
            question = ChoiceQuestion("objective", instruction, tuple(options.items()))
            result = await run_typed_decision(cfg, "pplx", decision_state, [question])
            return result.get("objective")

        request = [{"role": "system", "content": instruction},
                   {"role": "user", "content": json.dumps({"state": decision_state, "options": options})}]
        endpoint, headers, payload = self.studio.ai.gateway.chat_request(
            request, stream=False, model_override=str(self.settings.get("gameModel") or "") or None,
            reasoning=True, max_tokens=70, temperature=0,
        )
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "hikari_game_objective", "strict": True,
                "schema": {"type": "object", "properties": {"objective": {"type": "string", "enum": list(options)}},
                           "required": ["objective"], "additionalProperties": False},
            },
        }
        try:
            raw = await complete_openai_compat(endpoint, headers, payload)
        except RuntimeError as exc:
            if "HTTP 400" not in str(exc):
                raise
            payload["response_format"] = {"type": "json_object"}
            raw = await complete_openai_compat(endpoint, headers, payload)
        result = json.loads(raw)
        return result.get("objective") if isinstance(result, dict) and set(result) == {"objective"} else None

    def _shared_mood(self) -> dict:
        """Studio's one mood (fed by chat, her own lines and game events); calm baseline when unavailable."""
        get = getattr(getattr(self.studio, "decisions", None), "get_mood_state", None)
        state = get() if callable(get) else None
        return state if isinstance(state, dict) else {"valence": 0.0, "arousal": 0.0, "label": "calm, at baseline"}

    def _nudge_mood(self, emotion: str, weight: float, why: str) -> None:
        nudge = getattr(getattr(self.studio, "decisions", None), "nudge_mood", None)
        if callable(nudge):
            nudge(emotion, weight)
            self._mood_why = why

    def _current_style(self) -> str:
        fixed = self.settings.get("playstyle", "auto")
        return fixed if fixed in PLAYSTYLES else self._mood_style

    async def _update_mood(self, snap: dict) -> None:
        """Shared mood -> the bot's playstyle, plus one spoken cue when the playstyle changes.

        playstyle "auto" follows the mood; a fixed playstyle setting pins it and keeps the mood out of prompts.
        The bot reports its style in every snapshot, so a restarted server is re-synced within ~10 seconds.
        """
        now = self.updated
        if self.settings.get("playstyle", "auto") not in PLAYSTYLES:
            mood = self._shared_mood()
            target = playstyle_for_mood(float(mood.get("valence") or 0.0), float(mood.get("arousal") or 0.0))
            if target != self._mood_style and now - self._mood_style_since >= STYLE_HOLD_SEC:
                self._mood_style, self._mood_style_since = target, now
                why = self._mood_why or "her mood shifted"
                print(f"[Hikari Studio] ET playstyle: {target} (feeling {mood.get('label')}; {why})", flush=True)
                self._emit_entertain_event("mood_changed", "confirmed", snap, detail={
                    "mood": {"feeling": mood.get("label"), "playstyle": target, "why": why}})
        desired = self._current_style()
        if snap.get("playstyle") != desired and now - self._style_sent_at >= 10.0:
            self._style_sent_at = now
            await asyncio.to_thread(self.game.set_style, desired)

    async def _run_decision(self, snap: dict, options: dict, controller: str, key: tuple,
                            viewer_hint: dict | None, tactical: dict | None = None):
        try:
            choices = {"stock": "Use the native Omni-Bot objective", **options}
            async with asyncio.timeout(9):
                goal = await self.choose(snap, choices, controller, viewer_hint=viewer_hint, tactical=tactical)
            if not isinstance(goal, str) or goal not in choices:
                raise ValueError("Model returned an unknown objective")
            current = await asyncio.to_thread(self.game.snapshot)
            is_role = goal.startswith("ROLE_")
            is_callout = goal.startswith("CALLOUT_")
            live_callouts = eligible_callouts(current, time.monotonic(), self._callouts_map()) if is_callout else {}
            if (self.enabled and controller == self.settings.get("controller")
                    and current.get("map_id") == snap.get("map_id") and current.get("steering_ready")
                    and not (isinstance(current.get("detour"), dict) and current["detour"].get("status") == "active")
                    and (is_role or current.get("alive"))
                    and (goal == "stock" or (goal in current.get("options", {})
                                             and (not is_callout or goal in live_callouts)))):
                apply_ack = getattr(self.game, "apply_with_ack", None)
                if callable(apply_ack):
                    ack = await asyncio.to_thread(apply_ack, goal, current.get("map_id"))
                else:
                    ok = await asyncio.to_thread(self.game.apply, goal)
                    ack = GameActionResult(goal=goal, accepted=bool(ok), nonce="", reason="accepted" if ok else "refused",
                                           map_id=str(current.get("map_id") or ""))
                self._last_action_ack = ack.to_dict()
                if ack.accepted:
                    if not is_callout:
                        self.selected = None if goal == "stock" else goal
                    self.last_state = key
                    detail = {}
                    if viewer_hint and viewer_hint.get("suggested_objective") == goal:
                        self._viewer_votes.consume(goal)
                        detail["viewer_votes"] = viewer_hint.get("votes", 1)
                    print(f"[Hikari Studio] ET objective accepted ({controller}): {goal}", flush=True)
                    if is_callout:
                        self._callouts_map()[goal] = time.monotonic()
                        self._emit_entertain_event(
                            "callout", "confirmed", current,
                            detail={
                                "callout": "medic" if goal == CALLOUT_MEDIC else "ammo",
                                "action": CALLOUT_LABELS.get(goal, "call for help"),
                            },
                            speak="maybe", urgency="low",
                        )
                    elif is_role:
                        target = goal.removeprefix("ROLE_")
                        reason = self._note_role_request(target, viewer="viewer_votes" in detail, controller=controller)
                        self._emit_entertain_event(
                            "role_queued", "queued", current,
                            detail={**detail, "target_class": target, **({"reason": reason} if reason else {})},
                            speak="maybe" if reason else "silent",
                        )
                    elif goal != "stock":
                        self._emit_entertain_event(
                            "goal_planned", "planned", current,
                            detail={**detail, "objective": objective_label(goal, current.get("options"))},
                            goal_id=goal,
                        )
                else:
                    print(f"[Hikari Studio] ET objective refused ({controller}): {goal} reason={ack.reason}", flush=True)
                    self._emit_refusal_event(goal, ack.reason, current,
                                             options={**options, **(current.get("options") or {})})
        except asyncio.CancelledError:
            raise
        except (RuntimeError, ValueError, TimeoutError, OSError, httpx.HTTPError) as exc:
            print(f"[Hikari Studio] ET objective choice skipped ({type(exc).__name__})", flush=True)

    def operator_inventory(self, snap: dict | None = None) -> dict:
        """Read-only legal inventory for private Studio operator controls (no raw coordinates or RCON exposure)."""
        m = snap if isinstance(snap, dict) else self.match
        opts = dict((m or {}).get("options") or {})
        objectives = {k: str(v) for k, v in opts.items() if not k.startswith(("ROLE_", "DETOUR_", "AIRSTRIKE_", "CALLOUT_"))}
        roles = {k: str(v) for k, v in opts.items() if k.startswith("ROLE_")}
        routes = {k: str(v) for k, v in opts.items() if k.startswith("DETOUR_")}
        airstrikes = {k: str(v) for k, v in opts.items() if k.startswith("AIRSTRIKE_")}
        callouts = {k: str(v) for k, v in opts.items() if k.startswith("CALLOUT_")}
        return {
            "ok": True,
            "enabled": bool(self.enabled),
            "mapId": str((m or {}).get("map_id") or ""),
            "map": str((m or {}).get("map") or ""),
            "mapPhase": str((m or {}).get("map_phase") or ""),
            "class": str((m or {}).get("class") or ""),
            "alive": bool((m or {}).get("alive")),
            "currentGoal": (m or {}).get("current_goal"),
            "selectedGoal": self.selected,
            "detour": dict(m["detour"]) if isinstance((m or {}).get("detour"), dict) else None,
            "detourDiag": dict(m["detour_diag"]) if isinstance((m or {}).get("detour_diag"), dict) else None,
            "inventory": {
                "objectives": objectives,
                "roles": roles,
                "routes": routes,
                "airstrikes": airstrikes,
                "callouts": callouts,
            },
            "unsupported": {
                "grenade": {"reason": "unsupported_grenade_binding", "detail": _UNSUPPORTED_GRENADE_DETAIL},
            },
            "viewerSuggestion": self._active_viewer_hint(opts),
            "lastActionAck": dict(self._last_action_ack) if self._last_action_ack else None,
        }

    async def operator_request(self, action: str, target: str = "") -> tuple[dict, int]:
        """Private operator typed steering against current live legal inventory only (never raw RCON/player text)."""
        act = str(action or "").strip().lower()
        tgt = str(target or "").strip()
        if act not in _OPERATOR_ACTIONS:
            return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "invalid_action"}, 400
        if act == "grenade":
            return {
                "ok": False, "accepted": False, "action": "grenade", "target": "",
                "reason": "unsupported_grenade_binding", "detail": _UNSUPPORTED_GRENADE_DETAIL,
            }, 400
        if not self.enabled or self.game is None:
            return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "plugin_disabled"}, 409
        now = time.monotonic()
        if now - self._last_operator_at < 2.0:
            return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "operator_cooldown"}, 429
        current = await asyncio.to_thread(self.game.snapshot)
        if not current:
            return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "match_unavailable"}, 503
        self.match = current
        self.updated = time.monotonic()
        det = current.get("detour")
        if act != "stock" and isinstance(det, dict) and det.get("status") == "active":
            return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "detour_active"}, 409
        options = current.get("options") or {}
        if act == "stock":
            goal = "stock"
        elif act == "role":
            if not tgt.startswith("ROLE_") or tgt not in options:
                return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "role_not_currently_legal"}, 409
            goal = tgt
        elif act == "route":
            if not tgt.startswith("DETOUR_") or tgt not in options:
                diag = current.get("detour_diag") if isinstance(current.get("detour_diag"), dict) else {}
                ref = f"route_{diag['reason']}" if diag.get("reason") else "route_not_currently_legal"
                return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": ref, "detourDiag": diag or None}, 409
            goal = tgt
        elif act == "airstrike":
            if not tgt.startswith("AIRSTRIKE_") or tgt not in options:
                return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "airstrike_not_currently_legal"}, 409
            goal = tgt
        else:
            if not tgt or tgt.startswith(("ROLE_", "DETOUR_", "AIRSTRIKE_", "CALLOUT_")) or tgt not in options:
                return {"ok": False, "accepted": False, "action": act, "target": tgt, "reason": "objective_not_currently_legal"}, 409
            goal = tgt
        apply_ack = getattr(self.game, "apply_with_ack", None)
        if callable(apply_ack):
            ack = await asyncio.to_thread(apply_ack, goal, current.get("map_id"))
        else:
            ok = await asyncio.to_thread(self.game.apply, goal)
            ack = GameActionResult(goal=goal, accepted=bool(ok), nonce="", reason="accepted" if ok else "refused",
                                   map_id=str(current.get("map_id") or ""))
        self._last_action_ack = ack.to_dict()
        self._last_operator_at = time.monotonic()
        if ack.accepted:
            self.selected = None if goal == "stock" else goal
            self._viewer_votes.clear()
            if goal.startswith("ROLE_"):
                self._note_role_request(goal.removeprefix("ROLE_"), viewer=False, controller=None)
                self._emit_entertain_event("role_queued", "queued", current,
                                           detail={"target_class": goal.removeprefix("ROLE_")}, speak="silent")
            elif goal != "stock":
                self._emit_entertain_event("goal_planned", "planned", current,
                                           detail={"objective": objective_label(goal, options)}, goal_id=goal)
        else:
            self._emit_refusal_event(goal, ack.reason, current, options=options)
        return {
            "ok": ack.accepted, "accepted": ack.accepted, "action": act, "target": goal,
            "reason": ack.reason, "ack": ack.to_dict(), "inventory": self.operator_inventory(current)["inventory"],
        }, (200 if ack.accepted else 409)

    async def run(self):
        while self.enabled:
            prev = self._prev_match
            snap, self.live = await asyncio.gather(
                asyncio.to_thread(self.game.snapshot), obs_output_live())
            self.match = snap
            self.updated = time.monotonic()
            self._expire_test_override_if_needed()
            if self.results is not None:
                finished = await asyncio.to_thread(self.results.poll)
                if finished is not None:
                    print(f"[Hikari Studio] ET round result: {finished.map_id} {finished.outcome}", flush=True)
                    self._announce_round_result(finished)
            if snap.get("options_complete"):
                self._record_tactical_telemetry(prev, snap, self.updated)
                self._detect_match_events(prev, snap)
                self._prev_match = snap
                self._seed_current_match_if_needed()
                self._maybe_quiet_beat()
                await self._update_mood(snap)
            if self.match and self.settings["keepServerFull"]:
                await asyncio.to_thread(self.game.fill, self.match)

            controller = self.settings.get("controller")
            options = self.match.get("options", {})
            if controller not in ("schema", "decider") and self.selected:
                await asyncio.to_thread(self.game.apply, "stock")
                self.selected = None
            viewer_hint = self._active_viewer_hint(options)
            should_eval, key, candidates, tactical = self._should_evaluate_decision(
                self.match, options, controller, viewer_hint, self.updated
            )
            if should_eval and key is not None:
                self.last_decision = self.updated
                self._decision_timestamps.append(self.updated)
                self._last_decision_meta = {
                    "map_id": self.match.get("map_id"),
                    "class": self.match.get("class"),
                    "epoch": self._decision_epoch,
                    "urgency": tactical.get("urgency"),
                    "deaths": tactical.get("recent_deaths_90s", 0),
                    "hazards": tuple(tactical.get("native_hazard_sectors") or ()),
                    "dangers": tuple((d["sector"], d["deaths"]) for d in (tactical.get("native_danger_sectors") or ())),
                    "mounted": bool(self.match.get("mounted")),
                    "candidates": frozenset(candidates),
                }
                self._decision_task = asyncio.create_task(
                    self._run_decision(dict(self.match), dict(candidates), controller, key, viewer_hint, tactical=tactical)
                )
            await asyncio.sleep(5)
