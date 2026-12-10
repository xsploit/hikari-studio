"""Context harness: what each public inference is allowed to know, captured right before the request is built.

Provider-neutral. It runs at the existing Studio seams (the turn boundary before a Twitch reply, the moment
before a commentary request, the moment after a line was delivered) and makes no model call of its own: it reads
the synchronous `on_prompt_context` hook, the on-air ledger and the clock, nothing else.

Rules
  * Live game state (HP, alive, phase, timer) is only ever taken from a capture made NOW. A commentary event's
    own snapshot from when it was queued is never reused as live state when a provider is registered: a stale
    snapshot is how "I have 50 HP" got said while dead.
  * Three outcomes are told apart (LiveCapture.status):
      "live"        a registered provider returned current state                      -> use it
      "no_live"     a provider IS registered and says nothing current (empty, an error, or only the confirmed
                    previous map result)                                               -> no HP / phase at all
      "absent"      no provider is registered for the hook                            -> the event's own block
                    may be used, but only inside a short freshness gate
    Immutable facts survive every outcome: the event's own facts (the cue) and a confirmed previous map result.
  * A time-sensitive narration with no viable current state is cancelled (viable() is False).
  * Every capture and every delivered line leaves a receipt with stamps, sizes and short hashes - never text.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

LIVE_PREFIX = "Live game observations (data):"
LIVE_KEYS = ("health", "alive", "game_state", "round_seconds_left", "class", "team")   # any of these = live state
EVENT_FRESH_SEC = 4.0            # "absent" provider: how old an event's own block may be and still count as now
RECEIPTS_MAX = 64
ALIVE_ONLY_KINDS = frozenset({"goal_started", "goal_planned", "current_match"})   # cues that claim she is acting now


def sha12(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:12] if text else ""


def parse_live_block(block: str) -> dict[str, Any] | None:
    """The JSON object of a `Live game observations (data): {...}` block, or None."""
    if not isinstance(block, str) or not block.startswith(LIVE_PREFIX):
        return None
    try:
        obj = json.loads(block[len(LIVE_PREFIX):].strip())
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def has_live_state(block: str) -> bool:
    obj = parse_live_block(block)
    return bool(obj) and any(k in obj for k in LIVE_KEYS)


def previous_only(block: str) -> str:
    """The same kind of block reduced to the confirmed previous map result ("" when there is none)."""
    obj = parse_live_block(block)
    prev = obj.get("previous_map_result") if obj else None
    return f"{LIVE_PREFIX} " + json.dumps({"previous_map_result": prev}, ensure_ascii=False) if prev else ""


@dataclass
class LiveCapture:
    status: str = "absent"       # live | no_live | absent
    block: str = ""              # what goes into the prompt as the game block ("" = none)
    source: str = "none"         # fresh | previous_only | event | none
    captured_wall: float = 0.0
    captured_mono: float = 0.0
    event_age_sec: float | None = None
    receipt: dict[str, Any] = field(default_factory=dict)

    def viable(self, *, time_sensitive: bool) -> bool:
        """May this narration go ahead? A time-sensitive beat needs current state; anything else may run on
        immutable facts alone."""
        return self.status == "live" or (self.source == "event") or not time_sensitive

    def cancel_reason(self, kind: str, *, time_sensitive: bool) -> str:
        """Why this narration must not be generated ("" = go ahead).
          no_current_state   a time-sensitive beat and nothing current to say it from
          dead_since_event   an active-goal cue ("I'm heading to X") and the capture made now says she is dead:
                             the cue was queued while she was alive and its own guard does not look at death."""
        if not self.viable(time_sensitive=time_sensitive):
            return "no_current_state"
        if kind in ALIVE_ONLY_KINDS and self.status == "live":
            obj = parse_live_block(self.block.split("\n", 1)[0]) or {}
            if obj.get("alive") is False:
                return "dead_since_event"
        return ""


async def capture_live(hooks: Any, runtime: Any, *, lane: str, query: str = "", event_block: str = "",
                       event_captured_mono: float | None = None, now_mono: float | None = None,
                       now_wall: float | None = None) -> LiveCapture:
    """One capture of the public game context for `lane` ("twitch" | "commentary"), as late as possible."""
    mono = time.monotonic() if now_mono is None else now_mono
    wall = time.time() if now_wall is None else now_wall
    registered = bool(getattr(hooks, "has_enabled", lambda _n: True)("on_prompt_context"))
    fresh: list[str] = []
    if registered:
        try:
            fragments = await hooks.emit_async("on_prompt_context", runtime,
                                               {"query": query, "public": True, "source": lane, "recapture": True})
        except Exception:
            fragments = []
        fresh = [f for f in fragments if isinstance(f, str) and f.startswith(LIVE_PREFIX)]
    age = (mono - event_captured_mono) if event_captured_mono is not None else None
    cap = LiveCapture(captured_wall=wall, captured_mono=mono, event_age_sec=age)
    live = [f for f in fresh if has_live_state(f)]
    if live:
        cap.status, cap.block, cap.source = "live", "\n".join(fresh), "fresh"
    elif registered:
        # a provider exists and has nothing current: no HP / phase from anywhere. The confirmed previous map
        # result (fresh if the provider gave one, else the event's own copy) is immutable and may stay.
        keep = next((previous_only(f) for f in fresh if previous_only(f)), "") or previous_only(event_block)
        cap.status, cap.block, cap.source = "no_live", keep, ("previous_only" if keep else "none")
    elif event_block and age is not None and age <= EVENT_FRESH_SEC:
        cap.status, cap.block, cap.source = "absent", event_block, "event"
    else:
        keep = previous_only(event_block)
        cap.status, cap.block, cap.source = "absent", keep, ("previous_only" if keep else "none")
    obj = parse_live_block(cap.block.split("\n", 1)[0]) or {}
    cap.receipt = {"lane": lane, "at": round(wall, 3), "status": cap.status, "source": cap.source,
                   "eventAgeSec": round(age, 3) if age is not None else None, "chars": len(cap.block),
                   "sha": sha12(cap.block), "hasPreviousResult": bool(obj.get("previous_map_result")),
                   "alive": obj.get("alive") if cap.status == "live" else None}
    return cap


# ------------------------------------------------------------------ per-lane shaping of the game block
# What a spoken public line may lean on. A snapshot repeated every turn (HP, ammo, timers, the broadcast line) was
# being read out as if it were news: it is only kept where it answers something.
VOLATILE_KEYS = frozenset({"health", "ammo_in_clip", "ammo_reserve", "held_item", "round_seconds_left",
                           "broadcast", "position", "teammates_needing_help", "other_engineers", "bot_count"})
HEALTH_KEYS = frozenset({"health", "ammo_in_clip", "ammo_reserve", "held_item"})
BACKGROUND_KEYS = ("game", "map", "team", "class", "current_objective", "previous_map_result")
_GAME_QUERY = re.compile(
    r"\b(?:game|gaming|play(?:s|ing|ed)?|map|objectives?|obj|team|class|engineer|medic|soldier|field ?ops|covert"
    r"|axis|allies|kills?|killed|died|die|dead|death|respawn|spawn|score|win(?:ning)?|los(?:e|ing)|round|match"
    r"|enemy|enemies|guns?|weapons?|ammo|hp|health|alive|gold ?rush|wolfenstein|enemy territory|et|frag|bots?"
    r"|dynamite|tank|flag|losing|doing (?:in|on) (?:the )?(?:game|map)|what are you doing|where are you)\b", re.I)
_HEALTH_QUERY = re.compile(r"\b(?:hp|health|ammo|alive|dead|dying|hurt|low|bullets|weapon|gun)\b", re.I)


def is_game_question(text: str) -> bool:
    return bool(_GAME_QUERY.search(text or ""))


def _reshape(block: str, keep: Any) -> str:
    out: list[str] = []
    for line in (block or "").split("\n"):
        obj = parse_live_block(line)
        if obj is None:
            if line.strip():
                out.append(line)
            continue
        kept = keep(obj)
        if kept:
            out.append(f"{LIVE_PREFIX} " + json.dumps(kept, ensure_ascii=False))
    return "\n".join(out)


def reply_game_block(block: str, query: str) -> str:
    """The game block for a direct Twitch reply to `query`: the full current state (HP / ammo only when the
    viewer asks about them) for a game question, otherwise just what she is playing (map, team, class, objective,
    the last map result) as quiet background."""
    if is_game_question(query):
        drop = (VOLATILE_KEYS - HEALTH_KEYS - {"round_seconds_left", "teammates_needing_help", "other_engineers",
                                                "bot_count"}) | (frozenset() if _HEALTH_QUERY.search(query or "")
                                                                else HEALTH_KEYS)
        return _reshape(block, lambda o: {k: v for k, v in o.items() if k not in drop})
    return _reshape(block, lambda o: {k: o[k] for k in BACKGROUND_KEYS if k in o})


def narration_game_block(block: str) -> str:
    """The game block for Auto Yapper: no HP / ammo / timers / broadcast line - a standing snapshot is not news."""
    return _reshape(block, lambda o: {k: v for k, v in o.items() if k not in VOLATILE_KEYS})


def refresh_event_facts(facts: dict[str, Any] | None, cap: LiveCapture) -> dict[str, Any]:
    """A commentary event's facts for the cue, with its event-time `state` snapshot (HP, alive, phase) made
    current: replaced by the same keys from the fresh capture, or removed when there is no current state. What
    happened (event, status, detail, a confirmed result) is immutable and is kept as it is."""
    out = dict(facts or {})
    if "state" not in out:
        return out
    if cap.source == "event":                       # no provider registered, event still inside the freshness gate
        return out
    fresh = parse_live_block(cap.block.split("\n", 1)[0]) if cap.status == "live" else None
    old = out.pop("state")
    if fresh and isinstance(old, dict):
        out["state"] = {k: fresh[k] for k in old if k in fresh}
    return out


class Receipts:
    """Ring of safe, text-free records: what context each inference saw and what was delivered."""

    def __init__(self) -> None:
        self._ring: deque[dict[str, Any]] = deque(maxlen=RECEIPTS_MAX)
        self.counts: dict[str, int] = {}

    def add(self, kind: str, **fields: Any) -> dict[str, Any]:
        rec = {"kind": kind, **fields}
        self._ring.append(rec)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return rec

    def delivered(self, lane: str, text: str, *, stored: bool, route: str = "") -> dict[str, Any]:
        return self.add("delivered", lane=lane, at=round(time.time(), 3), chars=len(text or ""), sha=sha12(text),
                        ledger=bool(stored), route=route)

    def recent(self, n: int = 12) -> list[dict[str, Any]]:
        return list(self._ring)[-n:]

    def status(self) -> dict[str, Any]:
        return {"counts": dict(self.counts), "recent": self.recent()}


# ------------------------------------------------------------------ old public rows in the private transcript
LEGACY_PREFIX = "Twitch viewer @"        # what the pre-ephemeral build wrote into conversation_turns


def quarantined_ids(rows: list[tuple[int, str, str]], watermark_id: int = 0, *, head_known: bool = False) -> set[int]:
    """rows: (id, role, text-or-its-first-15-characters) oldest first. A row is old PUBLIC text when its id is at
    or below the watermark, or it is a user row starting with the old prefix, or it is an assistant row following
    such a row up to the next user row (also across the watermark). head_known=True ONLY when rows[0] is the first
    row of the table; any other slice fails closed: replies before its first user row are quarantined too."""
    out: set[int] = set()
    answering = not head_known
    for rid, role, text in rows:
        if rid <= watermark_id:
            out.add(rid)
            answering = True
            continue
        if role == "user":
            answering = (text or "").lstrip().startswith(LEGACY_PREFIX)
            if answering:
                out.add(rid)
        elif answering:
            out.add(rid)
    return out
