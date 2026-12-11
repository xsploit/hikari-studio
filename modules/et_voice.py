"""ET: Legacy voice chat, announcer lines, callout eligibility, and plain-language refusal reasons.

ET-specific: only the ET integration imports this. Pure, zero-I/O logic with explicit timestamps so
the boundaries stay Rust-portable and deterministic in tests. Raw macro ids, slot numbers, and engine
refusal codes stop here and never leave the integration in public event facts.

Verified against ET: Legacy master (commit 3d04da06a2dafe9865073f6302afb6180f6d2e60):
    Voice macros:
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/etmain/scripts/wm_allies_chat.voice
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/etmain/scripts/wm_axis_chat.voice
    Voice commands & hooks:
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/g_cmds.c
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/g_cmds_ext.c
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/g_lua.c
    Announce & exit prints:
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/g_script_actions.c
        https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/g_main.c
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re


SOURCE_VOICE_URL = (
    "https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/"
    "etmain/scripts/wm_allies_chat.voice"
)

CALLOUT_MEDIC = "CALLOUT_Medic"
CALLOUT_AMMO = "CALLOUT_Ammo"
CALLOUT_LABELS: dict[str, str] = {
    CALLOUT_MEDIC: "call for medic",
    CALLOUT_AMMO: "call for ammo",
}
CALLOUT_LOW_HEALTH = 55
CALLOUT_LOW_AMMO_RESERVE = 20
CALLOUT_HEAVY_LOW_AMMO_RESERVE = 1
CALLOUT_COOLDOWN_SEC = 25.0
_HEAVY_WEAPONS = frozenset({"panzerfaust", "bazooka", "mortar", "deployed mortar"})


@dataclass(frozen=True, slots=True)
class VoiceMacro:
    text: str
    category: str                  # "chatter" | "need" | "tactical" | "order"
    need_class: str | None = None  # class that can fill a teammate's call


@dataclass(frozen=True, slots=True)
class SpeechIntent:
    speaker: str
    text: str
    reply: str                     # "never" | "maybe" | "always"
    urgency: str                   # "low" | "medium" | "high"
    priority: int
    channel: str                   # "voice" | "announce" (internal for VoiceGate)
    allow_intermission: bool = False


def _chatter(text: str) -> VoiceMacro:
    return VoiceMacro(text, "chatter")


def _need(text: str, need_class: str) -> VoiceMacro:
    return VoiceMacro(text, "need", need_class)


def _tactical(text: str) -> VoiceMacro:
    return VoiceMacro(text, "tactical")


def _order(text: str) -> VoiceMacro:
    return VoiceMacro(text, "order")


# All 78 stock ET: Legacy voice chat macros (keyed case-insensitively on lookup).
VOICE_MACROS: dict[str, VoiceMacro] = {
    # Statements / status
    "pathcleared": _chatter("Path cleared."),
    "enemyweak": _chatter("The enemy is weakened."),
    "allclear": _chatter("All clear."),
    "incoming": _tactical("Incoming!"),
    "fireinthehole": _tactical("Fire in the hole!"),
    "ondefense": _chatter("I'm on defense."),
    "onoffense": _chatter("I'm on offense."),
    "takingfire": _tactical("Taking fire!"),
    "minescleared": _chatter("Mines cleared."),
    "enemydisguised": _tactical("Enemy in disguise."),
    # Requests / class needs
    "medic": _need("Need a Medic!", "Medic"),
    "needammo": _need("I need ammo!", "Field Ops"),
    "needbackup": _tactical("I need backup!"),
    "needengineer": _need("We need an engineer!", "Engineer"),
    "coverme": _tactical("Covering fire!"),
    "holdfire": _chatter("Hold your fire!"),
    "whereto": _chatter("Where to?"),
    "needops": _need("We need Covert Ops!", "Covert Ops"),
    # Commands
    "followme": _order("Follow me!"),
    "letsgo": _chatter("Let's go!"),
    "move": _chatter("Move!"),
    "clearpath": _chatter("Clear the path!"),
    "defendobjective": _order("Defend our objective!"),
    "disarmdynamite": _need("Disarm the dynamite!", "Engineer"),
    "clearmines": _need("Clear the mines!", "Engineer"),
    "reinforcedefense": _order("Reinforce the defense!"),
    "reinforceoffense": _order("Reinforce the offense!"),
    # Misc / generic bot chatter
    "affirmative": _chatter("Affirmative!"),
    "negative": _chatter("No!"),
    "thanks": _chatter("Thanks!"),
    "welcome": _chatter("You're welcome."),
    "sorry": _chatter("Sorry!"),
    "oops": _chatter("Oops!"),
    "hi": _chatter("Hi!"),
    "bye": _chatter("Bye."),
    "greatshot": _chatter("Great shot!"),
    "cheer": _chatter("Hahaa!"),
    "goodgame": _chatter("Good game!"),
    # Global / class announcements
    "iamsoldier": _chatter("I'm a soldier."),
    "iammedic": _chatter("I'm a medic."),
    "iamengineer": _chatter("I'm an engineer."),
    "iamfieldops": _chatter("I'm a field ops."),
    "iamcovertops": _chatter("I'm a covert ops."),
    # Objectives
    "destroyprimary": _order("Destroy primary objective!"),
    "destroysecondary": _order("Destroy secondary objective!"),
    "destroyconstruction": _order("Destroy construction!"),
    "repairvehicle": _need("Repair the vehicle!", "Engineer"),
    "destroyvehicle": _order("Disable the vehicle!"),
    "escortvehicle": _order("Escort the vehicle!"),
    "commandacknowledged": _chatter("Command acknowledged!"),
    "commanddeclined": _chatter("Command declined!"),
    "commandcompleted": _chatter("Command completed!"),
    "constructioncommencing": _chatter("I'm constructing!"),
    # Fireteam commands
    "ftattack": _order("Attack!"),
    "ftfallback": _order("Fall back!"),
    "ftcoverme": _order("Cover me!"),
    "ftcoveringfire": _order("Covering fire!"),
    "ftmortar": _need("Deploy mortar!", "Soldier"),
    "fthealsquad": _need("Heal the squad!", "Medic"),
    "fthealme": _need("Heal me!", "Medic"),
    "ftreviveteammate": _need("Revive team mate!", "Medic"),
    "ftreviveme": _need("Revive me!", "Medic"),
    "ftdestroyobjective": _need("Destroy the objective!", "Engineer"),
    "ftrepairobjective": _need("Repair objective!", "Engineer"),
    "ftconstructobjective": _need("Construct objective!", "Engineer"),
    "ftdisarmdynamite": _need("Disarm the dynamite!", "Engineer"),
    "ftdeploylandmines": _need("Deploy landmines!", "Engineer"),
    "ftdisarmlandmines": _need("Disarm landmines!", "Engineer"),
    "ftcallairstrike": _need("Call an airstrike!", "Field Ops"),
    "ftcallartillery": _need("Call in artillery!", "Field Ops"),
    "ftresupplysquad": _need("Resupply the squad!", "Field Ops"),
    "ftresupplyme": _need("Resupply me!", "Field Ops"),
    "ftexplorearea": _order("Explore the area!"),
    "ftchecklandmines": _order("Check for landmines!"),
    "ftsatchelobjective": _need("Destroy the objective!", "Covert Ops"),
    "ftinfiltrate": _need("Infiltrate!", "Covert Ops"),
    "ftgoundercover": _need("Go undercover!", "Covert Ops"),
    "ftprovidesnipercover": _need("Provide sniper cover!", "Covert Ops"),
}


def _norm_token(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def describe_voice(macro_id: str | None) -> VoiceMacro | None:
    """Resolve an ET voice macro id (case-insensitive) to its plain-English line and role metadata."""
    key = _norm_token(macro_id)
    return VOICE_MACROS.get(key) if key else None


def classify_voice(
    item: dict,
    *,
    player_team: str | None = None,
    player_class: str | None = None,
    player_name: str = "Hikari",
) -> SpeechIntent | None:
    """Turn one parsed `recent_voice` record into a SpeechIntent, or None when it should be ignored."""
    if not isinstance(item, dict) or item.get("self"):
        return None
    speaker = str(item.get("speaker") or "").strip()
    if not speaker or speaker.lower() == player_name.lower():
        return None
    scope = str(item.get("scope") or "").strip().lower()
    if scope not in ("global", "team", "buddy"):
        return None
    speaker_team = item.get("team")
    same_team = bool(player_team and speaker_team and str(speaker_team).lower() == str(player_team).lower())
    # In ET: Legacy, team/buddy voice chats only reach teammates (g_cmds.c G_VoiceTo).
    if scope in ("team", "buddy") and player_team and speaker_team and not same_team:
        return None

    macro = describe_voice(item.get("macro"))
    custom = str(item.get("text") or "").strip()
    if macro is None:
        if not custom:
            return None
        spoken_text = custom
    else:
        spoken_text = custom or macro.text

    # Default: generic bot chatter, unverified-recipient buddy commands, and non-actionable calls
    # stay context-only ("never"). Only verified team-wide needs matching Hikari's class enter "maybe".
    reply, urgency, priority = "never", "low", 0
    if macro is not None and same_team and scope == "team":
        if macro.category == "need" and macro.need_class and _norm_token(player_class) == _norm_token(macro.need_class):
            reply, urgency, priority = "maybe", "medium", 2

    return SpeechIntent(
        speaker=speaker,
        text=spoken_text,
        reply=reply,
        urgency=urgency,
        priority=priority,
        channel="voice",
    )


_ORDINAL_1 = re.compile(r"(?:\bfirst\b|#\s*1\b|\b1\b)", re.I)
_ORDINAL_2 = re.compile(r"(?:\bsecond\b|#\s*2\b|\b2\b)", re.I)
_QUALIFIERS = ("north", "south", "east", "west", "main", "side", "foot", "oasis")
_CONFLICT_PAIRS = (("north", "south"), ("east", "west"), ("main", "side"))
_PRECISE_OBJECTIVES: tuple[tuple[frozenset[str], frozenset[str], frozenset[str]], ...] = (
    # (objective_markers, required_announce_words, forbidden_announce_words)
    (frozenset({"tank", "barrier"}), frozenset({"tank", "barrier"}), frozenset()),
    (frozenset({"truck", "barrier"}), frozenset({"truck", "barrier"}), frozenset()),
    (frozenset({"command", "post"}), frozenset({"command", "post"}), frozenset()),
    (frozenset({"fuel", "dump"}), frozenset({"fuel", "dump"}), frozenset()),
    (frozenset({"water", "pump"}), frozenset({"pump"}), frozenset()),
    (frozenset({"gun", "controls"}), frozenset({"gun", "controls"}), frozenset()),
    (frozenset({"railgun", "controls"}), frozenset({"railgun"}), frozenset()),
    (frozenset({"anti", "tank", "gun"}), frozenset({"gun"}), frozenset({"controls"})),
    (frozenset({"foot", "bridge"}), frozenset({"foot", "bridge"}), frozenset()),
    (frozenset({"bridge"}), frozenset({"bridge"}), frozenset({"foot"})),
    (frozenset({"radar"}), frozenset({"radar"}), frozenset()),
    (frozenset({"gold"}), frozenset({"gold"}), frozenset()),
    (frozenset({"generator"}), frozenset({"generator"}), frozenset()),
    (frozenset({"wall"}), frozenset({"wall"}), frozenset()),
    (frozenset({"ramp"}), frozenset({"ramp"}), frozenset()),
    (frozenset({"bunker"}), frozenset({"bunker"}), frozenset()),
    (frozenset({"tug"}), frozenset({"tug"}), frozenset()),
    (frozenset({"truck"}), frozenset({"truck"}), frozenset({"barrier"})),
    (frozenset({"tank"}), frozenset({"tank"}), frozenset({"barrier", "bridge", "anti", "gun"})),
)


def _ordinals(text: str) -> set[int]:
    found: set[int] = set()
    if _ORDINAL_1.search(text):
        found.add(1)
    if _ORDINAL_2.search(text):
        found.add(2)
    return found


def _precise_objective_match(announce_text: str, objective: str | None) -> bool:
    """True only when an announcement precisely identifies Hikari's objective (including ordinals/sides)."""
    if not objective or not announce_text:
        return False
    obj_low = str(objective).lower()
    msg_low = str(announce_text).lower()
    obj_words = _words(obj_low)
    msg_words = _words(msg_low)
    if not obj_words or not msg_words:
        return False

    # Ordinals (e.g. Barrier #1 vs Barrier #2): if objective names one, announcement must match it exactly.
    obj_ords = _ordinals(obj_low)
    msg_ords = _ordinals(msg_low)
    if obj_ords and obj_ords != msg_ords:
        return False
    if msg_ords and obj_ords and not (obj_ords <= msg_ords):
        return False

    # Side/variant qualifiers (e.g. north vs south gun, main vs side entrance, foot vs tank bridge).
    obj_quals = {q for q in _QUALIFIERS if q in obj_words}
    msg_quals = {q for q in _QUALIFIERS if q in msg_words}
    if obj_quals and not (obj_quals <= msg_quals):
        return False
    if "old" in obj_words and "city" in obj_words and not ({"old", "city"} <= msg_words):
        return False
    for a, b in _CONFLICT_PAIRS:
        if (a in obj_words and b in msg_words) or (b in obj_words and a in msg_words):
            return False

    for markers, required, forbidden in _PRECISE_OBJECTIVES:
        if markers <= obj_words:
            return (required <= msg_words) and not (forbidden & msg_words)
    return False


def _concerns_player_or_objective(
    text: str,
    current_objective: str | None,
    planned_objective: str | None,
    player_name: str,
) -> bool:
    """True only when an announcer line explicitly names Hikari or precisely matches her active objective."""
    if player_name and re.search(rf"\b{re.escape(player_name)}\b", text, re.I):
        return True
    return any(_precise_objective_match(text, obj) for obj in (current_objective, planned_objective))


def _format_exit_announce(raw: str) -> str:
    text = str(raw or "").strip()
    low = text.lower().rstrip(".")
    if low == "timelimit hit":
        return "Time limit reached, the round is over."
    if low == "wolf endround":
        return "The round has ended."
    return text


def classify_announce(
    item: dict,
    *,
    current_objective: str | None = None,
    planned_objective: str | None = None,
    player_name: str = "Hikari",
) -> SpeechIntent | None:
    """Turn one parsed `recent_announces` record into an Announcer SpeechIntent."""
    if not isinstance(item, dict):
        return None
    kind = str(item.get("kind") or "").strip().lower()
    raw_text = str(item.get("text") or "").strip()
    if kind not in ("objective", "exit") or not raw_text:
        return None
    if kind == "exit":
        return SpeechIntent(
            speaker="Announcer",
            text=_format_exit_announce(raw_text),
            reply="maybe",
            urgency="medium",
            priority=3,
            channel="announce",
            allow_intermission=True,
        )
    direct = _concerns_player_or_objective(raw_text, current_objective, planned_objective, player_name)
    return SpeechIntent(
        speaker="Announcer",
        text=raw_text,
        reply="always" if direct else "maybe",
        urgency="high" if direct else "medium",
        priority=4 if direct else 3,
        channel="announce",
    )


class VoiceGate:
    """Rate-limit and deduplicate incoming speech events so spam storms cannot flood Hikari.

    Three independent budgets prevent lower-priority chatter from ever starving higher-value lines:
    1) announcer lines, 2) reply-eligible teammate voice (``reply != 'never'``), and 3) context-only
    chatter (``reply == 'never'``). Pure state machine with explicit ``now`` timestamps.
    """

    def __init__(
        self,
        *,
        dedupe_window_sec: float = 12.0,
        cross_speaker_dedupe_sec: float = 6.0,
        per_speaker_sec: float = 5.0,
        voice_window_sec: float = 30.0,
        voice_max_per_window: int = 4,
        voice_reply_cooldown_sec: float = 15.0,
        voice_reply_max_per_window: int = 3,
        announce_window_sec: float = 30.0,
        announce_max_per_window: int = 6,
    ) -> None:
        self.dedupe_window_sec = float(dedupe_window_sec)
        self.cross_speaker_dedupe_sec = float(cross_speaker_dedupe_sec)
        self.per_speaker_sec = float(per_speaker_sec)
        self.voice_window_sec = float(voice_window_sec)
        self.voice_max_per_window = int(voice_max_per_window)
        self.voice_reply_cooldown_sec = float(voice_reply_cooldown_sec)
        self.voice_reply_max_per_window = int(voice_reply_max_per_window)
        self.announce_window_sec = float(announce_window_sec)
        self.announce_max_per_window = int(announce_max_per_window)
        self.reset()

    def reset(self) -> None:
        self._seen_exact: dict[tuple[str, str, str], float] = {}
        self._seen_text: dict[tuple[str, str], float] = {}
        self._speaker_at: dict[str, float] = {}
        self._voice_chatter_times: deque[float] = deque()
        self._voice_reply_times: deque[float] = deque()
        self._announce_times: deque[float] = deque()
        self._last_voice_reply_at: float = float("-inf")

    def allow(self, intent: SpeechIntent, now: float) -> bool:
        norm_text = " ".join(intent.text.lower().split())
        norm_speaker = intent.speaker.lower()
        exact_key = (intent.channel, norm_speaker, norm_text)
        text_key = (intent.channel, norm_text)

        # 1) Exact duplicate from same speaker within dedupe window.
        prev_exact = self._seen_exact.get(exact_key)
        if prev_exact is not None and now - prev_exact < self.dedupe_window_sec:
            return False

        # 2) Same line from any speaker within short burst window (e.g. multiple bots yelling "Medic!").
        prev_text = self._seen_text.get(text_key)
        if prev_text is not None and now - prev_text < self.cross_speaker_dedupe_sec:
            return False

        if intent.channel == "announce":
            while self._announce_times and now - self._announce_times[0] >= self.announce_window_sec:
                self._announce_times.popleft()
            if intent.reply != "always" and len(self._announce_times) >= self.announce_max_per_window:
                return False
            self._announce_times.append(now)
        elif intent.reply != "never":
            # Actionable teammate voice keeps its own budget so chatter bursts can never drop it.
            if now - self._last_voice_reply_at < self.voice_reply_cooldown_sec:
                return False
            while self._voice_reply_times and now - self._voice_reply_times[0] >= self.voice_window_sec:
                self._voice_reply_times.popleft()
            if len(self._voice_reply_times) >= self.voice_reply_max_per_window:
                return False
            self._voice_reply_times.append(now)
            self._last_voice_reply_at = now
        else:
            # Context-only chatter has per-speaker cooldown + its own sliding window cap.
            prev_speaker = self._speaker_at.get(norm_speaker)
            if prev_speaker is not None and now - prev_speaker < self.per_speaker_sec:
                return False
            while self._voice_chatter_times and now - self._voice_chatter_times[0] >= self.voice_window_sec:
                self._voice_chatter_times.popleft()
            if len(self._voice_chatter_times) >= self.voice_max_per_window:
                return False
            self._speaker_at[norm_speaker] = now
            self._voice_chatter_times.append(now)

        self._seen_exact[exact_key] = now
        self._seen_text[text_key] = now
        if len(self._seen_exact) > 64:
            cutoff = now - self.dedupe_window_sec
            self._seen_exact = {k: t for k, t in self._seen_exact.items() if t >= cutoff}
            self._seen_text = {k: t for k, t in self._seen_text.items() if t >= cutoff}
        return True


def _low_ammo_threshold(held_item: object) -> int:
    name = str(held_item or "").strip().lower()
    if name in _HEAVY_WEAPONS:
        return CALLOUT_HEAVY_LOW_AMMO_RESERVE
    return CALLOUT_LOW_AMMO_RESERVE


def eligible_callouts(
    state: dict,
    now: float,
    last_callout_at: dict[str, float] | None = None,
    *,
    cooldown_sec: float = CALLOUT_COOLDOWN_SEC,
) -> dict[str, str]:
    """Return currently sensible callout options (`CALLOUT_Medic`, `CALLOUT_Ammo`) respecting cooldown."""
    if not isinstance(state, dict) or state.get("alive") is not True:
        return {}
    if state.get("game_state") not in (None, "Playing"):
        return {}
    cooldowns = last_callout_at or {}
    out: dict[str, str] = {}

    cls = _norm_token(state.get("class"))
    health = state.get("health")
    if (
        cls != "medic"
        and isinstance(health, (int, float))
        and not isinstance(health, bool)
        and 0 < health <= CALLOUT_LOW_HEALTH
        and state.get("nearby_medic") is not True
        and state.get("allied_medics") != 0
        and now - cooldowns.get(CALLOUT_MEDIC, float("-inf")) >= cooldown_sec
    ):
        out[CALLOUT_MEDIC] = CALLOUT_LABELS[CALLOUT_MEDIC]

    reserve = state.get("ammo_reserve")
    if (
        cls != "fieldops"
        and isinstance(reserve, int)
        and not isinstance(reserve, bool)
        and 0 <= reserve <= _low_ammo_threshold(state.get("held_item"))
        and state.get("allied_fieldops") != 0
        and now - cooldowns.get(CALLOUT_AMMO, float("-inf")) >= cooldown_sec
    ):
        out[CALLOUT_AMMO] = CALLOUT_LABELS[CALLOUT_AMMO]

    return out


_LEADING_VERB = re.compile(
    r"^(?:build|repair|fix|clear|destroy|blow|plant|breach|escort|steal|secure|man|capture|flip|push|ride)\s+(?:the\s+)?",
    re.I,
)


def _subject_noun(objective: str | None) -> str:
    """Turn an objective label like 'build tank bridge' into 'the tank bridge' for natural phrasing."""
    text = " ".join(str(objective or "").strip().split())
    if not text:
        return ""
    # Guard against raw internal ids ever sneaking in.
    if "_" in text and re.fullmatch(r"[A-Za-z0-9_]+", text):
        return ""
    noun = _LEADING_VERB.sub("", text).strip()
    if not noun:
        return ""
    if not noun.lower().startswith(("the ", "a ", "an ", "our ")):
        noun = f"the {noun}"
    return noun


def _clean_action(objective: str | None) -> str:
    text = " ".join(str(objective or "").strip().split())
    if not text or ("_" in text and re.fullmatch(r"[A-Za-z0-9_]+", text)):
        return ""
    return text


_STATIC_REFUSALS: dict[str, str] = {
    "needs_engineer": "that needs an Engineer",
    "wrong_class": "her current class can't do that",
    "charge_not_ready": "her ability charge isn't ready yet",
    "no_ammo": "she's out of ammo for that",
    "already_mounted": "she's already on a mounted gun",
    "seat_taken": "someone else is already on that gun",
    "vehicle_disabled": "the vehicle is damaged and needs repairs first",
    "dead_or_limbo": "she's down right now and waiting to respawn",
    "role_pending": "a class switch is already queued for her next spawn",
    "role_cooldown": "she switched classes too recently",
    "role_unavailable": "that class isn't open or needed right now",
    "map_mismatch": "the map just changed",
    "no_bot": "she isn't spawned in the match right now",
    "hikari_absent": "she isn't spawned in the match right now",
    "detour_no_repeated_deaths": "there's no need to detour right now",
    "detour_episode_used": "she already tried flanking that spot",
    "detour_too_close_to_danger": "that flank is too close to where she kept dying",
    "detour_not_farther_than_alt": "the other route is safer than that flank",
    "detour_too_far_to_start": "she's too far away to start that flank",
    "detour_dead_or_mounted": "she can't flank while down or on a gun",
    "detour_stage_mismatch": "that flank isn't open in this part of the map",
    "detour_unsupported_map": "there are no alternate flank routes on this map",
    "detour_not_playing": "flank routes aren't active right now",
    "detour_none": "flank routes aren't active right now",
    "callout_cooldown": "she just called for help a moment ago",
    "already_medic": "she's already playing Medic",
    "already_fieldops": "she's already playing Field Ops",
    "health_ok": "her health isn't low enough to need a medic",
    "ammo_ok": "she still has enough ammo",
    "medic_nearby": "a Medic is already right nearby",
    "no_medic_alive": "there's no Medic up on her team right now",
    "no_fieldops_alive": "there's no Field Ops up on her team right now",
    "not_playing": "the round isn't live right now",
    "unknown_callout": "that callout isn't available",
    "operator_cooldown": "too soon after the last command",
    "detour_active": "she's already mid-flank",
}


def refusal_reason(code: str | None, *, objective: str | None = None) -> str:
    """Translate an internal game/Omni-Bot refusal code into plain language. Never echoes raw codes."""
    key = str(code or "").strip().lower()
    noun = _subject_noun(objective)
    action = _clean_action(objective)

    if key == "already_built":
        return f"{noun} is already built" if noun else "it is already built"
    if key == "already_destroyed":
        return f"{noun} is already destroyed" if noun else "it is already destroyed"
    if key == "objective_inactive":
        return f"{noun} isn't active right now" if noun else "that objective isn't active right now"
    if key == "goal_unavailable":
        return f"{noun} isn't available right now" if noun else "that objective isn't available right now"
    if key in _STATIC_REFUSALS:
        return _STATIC_REFUSALS[key]
    if key.startswith("detour_"):
        return "that flank route isn't available right now"
    return f"couldn't {action} right now" if action else "couldn't do that right now"
