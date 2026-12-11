"""Game event contract shared by every game integration and Hikari's narrator.

Any integration (the ET: Legacy plugin, the Neuro SDK bridge, a future game) describes something that
happened as a plain dict and hands it to ``studio.enqueue_commentary``. This module is the single
definition of the optional keys that tell the narrator *whether* to speak, *how soon*, and *why the
moment is notable*. It knows no game by name: game-specific vocabulary stays in the integration that
produces the event, and the narrator only ever reads the generic keys defined here.

Event shape (all keys except ``kind`` are optional, so legacy events stay valid unchanged)::

    {
        "kind": "died",                 # integration-defined event name
        "source": "etlegacy",           # integration id (plugin id, or "neuro:<game>")
        "priority": 2,                  # legacy ordering for the single-slot commentary queue
        "speak": "maybe",               # SPEAK_LANES
        "urgency": "high",              # URGENCY_LEVELS
        "cadence_sec": 90,              # optional: the producer already paces this kind to once per N seconds;
                                        # the narrator's per-kind cooldown never exceeds it (0 = no kind cooldown)
        "facts": {                      # public-safe facts only; shown to the language model
            "trigger": "nemesis",       # GENERIC_TRIGGERS (integrations may add documented ids)
            "cause": "flamethrower",    # plain language, never an engine code
            "killer": "[BOT]Morgan",
            "victim": "Hikari",
            "bits": {...},              # session tallies for callbacks (see BITS_KEYS)
            "reset_bits": True,         # optional: a new map / round / level began; forget running bits
        },
    }

Speech events (an announcer line, a bot's voice chat, a game character talking) use ``kind: "speech"``
with ``facts = {"speaker", "text", "reply"}`` where ``reply`` is one of REPLY_MODES. Hikari reacts to
speech; she never repeats it verbatim.
"""
from __future__ import annotations

from typing import Any

SPEAK_LANES = ("silent", "maybe", "always")
"""silent: record it, never prompt her to talk. maybe: she may comment (the legacy default).
always: she should react, subject only to urgency timing."""

URGENCY_LEVELS = ("low", "medium", "high", "critical")
"""low: wait for her current line and the normal cooldown (the legacy default). medium: may skip the
remaining cooldown. high: next after the current turn finishes (never mid-sentence), skipping the cooldown.
critical: next, ahead of high; live interruption is not yet supported, so it never cuts off anything in progress.
The queue compares urgency first, then the legacy ``priority``: Studio's own ``death_correction`` (urgency high) is a
fact correction and outranks any legacy event, whatever that event's priority."""

REPLY_MODES = ("never", "maybe", "always")
_REPLY_TO_SPEAK = {"never": "silent", "maybe": "maybe", "always": "always"}

DEFAULT_SPEAK = "maybe"
DEFAULT_URGENCY = "low"

GENERIC_TRIGGERS: dict[str, str] = {
    "notable_cause": "Died or killed in a way worth a reaction on its own; facts.cause says how.",
    "repeat_cause": "The same cause got her again this session or map; facts.cause says which.",
    "nemesis": "The same opponent has beaten her repeatedly; facts.killer names them.",
    "revenge_kill": "She took out her current nemesis.",
    "self_kill": "She killed herself.",
    "teamkilled": "A teammate killed her.",
    "kill_streak": "Several eliminations without dying.",
    "death_streak": "Several deaths without an elimination.",
    "multi_kill": "Several eliminations within a few seconds.",
    "clutch_survival": "Survived at very low health and recovered or won the fight.",
    "environment_death": "The world got her (a fall, drowning, being crushed); facts.cause says how.",
}
"""Game-agnostic reasons a moment is notable. Integrations may emit other ids, but should document
them next to their producer and prefer these so the narrator can treat every game the same way."""

BITS_KEYS = ("kills", "deaths", "kill_streak", "death_streak", "killed_by", "deaths_by_cause", "nemesis")
"""Known keys of ``facts["bits"]``: running tallies the narrator can call back to."""

_LANE_RANK = {name: i for i, name in enumerate(URGENCY_LEVELS)}


def urgency_rank(urgency: str) -> int:
    """Order urgency levels for comparison (low=0 .. critical=3); unknown values rank as the default."""
    return _LANE_RANK.get(urgency, _LANE_RANK[DEFAULT_URGENCY])


def effective_speak(event: dict[str, Any]) -> str:
    """The speak lane an event asks for, falling back to its speech reply mode, then the default."""
    lane = event.get("speak")
    if lane in SPEAK_LANES:
        return lane
    if event.get("kind") == "speech":
        facts = event.get("facts") if isinstance(event.get("facts"), dict) else {}
        reply = facts.get("reply")
        if reply in _REPLY_TO_SPEAK:
            return _REPLY_TO_SPEAK[reply]
    return DEFAULT_SPEAK


def effective_urgency(event: dict[str, Any]) -> str:
    """The urgency an event asks for, or the default when it names none (or an unknown level)."""
    urgency = event.get("urgency")
    return urgency if urgency in URGENCY_LEVELS else DEFAULT_URGENCY


def make_event(kind: str, *, source: str, facts: dict[str, Any] | None = None, speak: str | None = None,
               urgency: str | None = None, priority: int = 1, **extra: Any) -> dict[str, Any]:
    """Build a commentary event. Raises ValueError on an unknown lane so integration bugs fail loudly
    in tests instead of silently falling back to defaults on stream."""
    if not kind or not isinstance(kind, str):
        raise ValueError("event kind must be a non-empty string")
    if not source or not isinstance(source, str):
        raise ValueError("event source must be a non-empty string")
    if speak is not None and speak not in SPEAK_LANES:
        raise ValueError(f"unknown speak lane {speak!r}; expected one of {SPEAK_LANES}")
    if urgency is not None and urgency not in URGENCY_LEVELS:
        raise ValueError(f"unknown urgency {urgency!r}; expected one of {URGENCY_LEVELS}")
    event: dict[str, Any] = {**extra, "kind": kind, "source": source, "priority": int(priority),
                             "facts": dict(facts or {})}
    if speak is not None:
        event["speak"] = speak
    if urgency is not None:
        event["urgency"] = urgency
    return event


def speech_event(*, source: str, speaker: str, text: str, reply: str = "maybe",
                 urgency: str | None = None, priority: int = 1, **extra: Any) -> dict[str, Any]:
    """Build a speech event: someone in the game said something Hikari may react to."""
    if reply not in REPLY_MODES:
        raise ValueError(f"unknown reply mode {reply!r}; expected one of {REPLY_MODES}")
    speaker, text = str(speaker or "").strip(), str(text or "").strip()
    if not speaker or not text:
        raise ValueError("speech events need a speaker and text")
    return make_event("speech", source=source, urgency=urgency, priority=priority,
                      facts={"speaker": speaker, "text": text, "reply": reply}, **extra)
