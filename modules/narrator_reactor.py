"""Narrator reactor: whether Hikari comments on an event, how soon, and from which comedic angle.

The Auto Yapper lane in ``server.py`` owns the queue, timing, voice and delivery. This module owns the decisions,
so they stay testable and the same for every game and event source:

* **Gate.** ``speak`` lanes from ``core.game_events`` (silent / maybe / always), a per-kind cooldown, and a rule
  that a status-only event (health, ammo, "I respawned", her loadout) with no trigger never prompts.
* **Urgency.** Which pending event wins the single queue slot, which ones skip the cooldown, which one may cut off
  her own narration.
* **Cue notes.** Plain facts about what happened (trigger, killer, cause), up to three running bits to call back
  to, and one joke angle drawn from a mood-weighted deck. Info, not direction: no line is ever scripted.
* **Line check.** Banned stock phrases and lexical repeats (word 3-gram Jaccard) against her recent narrator lines
  and any speech she is reacting to. One regeneration with a nudge, then the line is dropped.

It is game-agnostic: it reads only the contract keys (``speak``, ``urgency``, ``facts.trigger`` / ``cause`` /
``killer`` / ``victim`` / ``bits`` / ``reset_bits``, speech facts) plus generic signals such as how recently an
event kind prompted. It never branches on a game's name or its event kinds. Pure Python with no I/O: the clock,
the random source and the language-model calls are injected.
"""
from __future__ import annotations

import collections
import copy
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable

from core.game_events import GENERIC_TRIGGERS, effective_speak, effective_urgency, urgency_rank

DEFAULT_BANNED_PHRASES: tuple[str, ...] = (
    "okay, okay",
    "bold move",
    "don't panic, chat",
    "chat, don't panic",
    "i'm alive",
    "i'm still alive",
    "i respawned",
    "let's go, chat",
    "classic me",
    "plot twist",
)
"""Stock phrasing that made her narration repetitive on stream. Operators extend the list in settings."""

DEFAULT_NARRATOR_CFG: dict[str, Any] = {
    "reactorEnabled": True,            # off = the narrator behaves as it did before the reactor existed
    "bannedPhrases": list(DEFAULT_BANNED_PHRASES),
    "repeatSimilarity": 0.5,           # word 3-gram Jaccard at or above this counts as a repeat (0..1)
    "kindCooldownSec": 75,             # one event kind prompts at most once per this many seconds (0 = off)
}

RECENT_LINES = 20                      # her own narrator lines the repeat check compares against
MAX_BITS_IN_CUE = 3
MAX_BANNED_IN_CUE = 12
CALLBACK_TTL_SEC = 900.0               # a running bit older than this is no longer a callback

# Fact keys that only describe the standing situation. An event whose content is only these (and that carries no
# trigger) is status narration ("I'm alive, I've got 100 HP") and never prompts. Meta keys are ignored.
STATUS_FACT_KEYS = frozenset({
    "health", "hp", "max_health", "armor", "shield", "ammo", "clip", "stamina", "mana", "alive", "dead",
    "respawned", "spawned", "class", "loadout", "weapon", "inventory", "position", "location",
})
META_FACT_KEYS = frozenset({"event", "status", "state", "note", "trigger", "bits", "reset_bits"})

_SELF_NAMES = frozenset({"hikari", "you", "me", "self"})


@dataclass(frozen=True)
class Angle:
    id: str
    text: str                          # the suggestion shown to the model: an angle, never a line
    moods: frozenset[str]              # mood buckets that favour it (angry / smug / sad / neutral)
    callback: str = ""                 # running-bit template once spoken about a target ("{target}")


def _angle(id_: str, text: str, moods: str, callback: str = "") -> Angle:
    return Angle(id_, text, frozenset(moods.split()), callback)


ANGLES: tuple[Angle, ...] = (
    _angle("blame_map", "blame the map", "angry"),
    _angle("petty_grudge", "petty grudge against whoever got you", "angry",
           "you started a petty grudge against {target}"),
    _angle("fake_humble", "fake-humble brag", "smug"),
    _angle("bot_conspiracy", "conspiracy theory about the bots or the game being rigged", "angry neutral",
           "you floated a conspiracy theory about {target}"),
    _angle("overreaction", "dramatic overreaction to something small", "angry neutral"),
    _angle("deadpan", "deadpan understatement", "neutral sad"),
    _angle("bargain_chat", "bargain with chat", "sad"),
    _angle("vow_revenge", "vow revenge", "angry", "you vowed revenge on {target}"),
    _angle("rate_it", "rate the moment out of 10", "smug neutral"),
    _angle("the_plan", "pretend it was the plan all along", "smug"),
    _angle("roast_self", "roast yourself", "sad"),
    _angle("victory_lap", "tiny victory lap", "smug"),
    _angle("blame_gear", "blame your gear or your controls", "angry"),
    _angle("nature_doc", "narrate yourself like a nature documentary", "neutral"),
    _angle("villain", "mock-villain monologue", "smug angry"),
    _angle("bad_prediction", "overconfident prediction that will age badly", "smug"),
    _angle("chat_jinx", "accuse chat of jinxing it", "angry sad"),
    _angle("chat_ruling", "ask chat for an official ruling", "neutral"),
    _angle("history_books", "treat it as a historic moment for the archives", "smug"),
    _angle("not_my_fault", "make it clearly someone else's fault", "angry"),
    _angle("lower_bar", "quietly lower your expectations", "sad"),
    _angle("mundane", "compare it to something mundane from everyday life", "neutral"),
    _angle("suspense", "claim you were building suspense on purpose", "sad smug"),
    _angle("performance_review", "give the other player an unsolicited performance review", "smug angry",
           "you gave {target} a performance review"),
    _angle("existential", "sudden tiny existential crisis", "sad neutral"),
)

MOOD_WEIGHT = 3.0                      # an angle that suits her current mood is this many times as likely


# --------------------------------------------------------------------------------------------- contract helpers
# Urgency is part of the event contract, so these apply whether or not the reactor's own features are enabled.

def skips_cooldown(event: dict[str, Any]) -> bool:
    """medium and above may skip the remaining narration cooldown."""
    return urgency_rank(effective_urgency(event)) >= urgency_rank("medium")


def preempts(event: dict[str, Any]) -> bool:
    """critical: interrupt her current narration now (never a viewer reply)."""
    return effective_urgency(event) == "critical"


def queue_rank(event: dict[str, Any]) -> tuple[int, int]:
    """Order for the single-slot queue: urgency first, then the legacy priority."""
    try:
        priority = int(event.get("priority", 1))
    except (TypeError, ValueError):
        priority = 1
    return urgency_rank(effective_urgency(event)), priority


def should_replace(existing: dict[str, Any] | None, incoming: dict[str, Any]) -> bool:
    """Whether `incoming` takes the queue slot from a still-valid `existing` event (ties go to the newer one)."""
    return existing is None or queue_rank(incoming) >= queue_rank(existing)


# --------------------------------------------------------------------------------------------- text helpers

_TAG_RE = re.compile(r"\[[^\]]*\]")
_NON_WORD_RE = re.compile(r"[^\w\s']")


def normalize(text: str) -> str:
    """Lower-case words only: vocal tags like [laughs] and punctuation dropped, curly apostrophes made straight."""
    text = _TAG_RE.sub(" ", str(text or "")).replace("’", "'").replace("‘", "'").lower()
    return " ".join(_NON_WORD_RE.sub(" ", text).split())


def _shingles(words: list[str]) -> set[tuple[str, ...]]:
    if len(words) < 3:
        return {(w,) for w in words}
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def similarity(a: str, b: str) -> float:
    """Word 3-gram Jaccard similarity of two lines (word sets when either line is under three words)."""
    wa, wb = normalize(a).split(), normalize(b).split()
    if not wa or not wb:
        return 0.0
    if len(wa) < 3 or len(wb) < 3:
        sa, sb = set(wa), set(wb)
    else:
        sa, sb = _shingles(wa), _shingles(wb)
    return len(sa & sb) / len(sa | sb)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _ago(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return "just now"
    return "a minute ago" if minutes == 1 else f"{minutes} minutes ago"


def _clean(value: Any, limit: int = 60) -> str:
    return " ".join(str(value).split())[:limit] if isinstance(value, (str, int, float)) else ""


def _facts(event: dict[str, Any]) -> dict[str, Any]:
    facts = event.get("facts")
    return facts if isinstance(facts, dict) else {}


def _triggers(facts: dict[str, Any]) -> list[str]:
    raw = facts.get("trigger")
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    return [t for t in (_clean(x, 40) for x in items) if t]


def _trigger_meaning(trigger: str) -> str:
    """The plain meaning of a generic trigger, without the contract's notes for integrations ("facts.x says ...")."""
    return GENERIC_TRIGGERS[trigger].split(";")[0].strip().rstrip(".")


def mood_bucket(mood: dict[str, Any] | None) -> str:
    """angry / smug / sad / neutral from the shared mood (valence + arousal), with the label as a fallback."""
    if not isinstance(mood, dict):
        return "neutral"
    v, a = mood.get("valence"), mood.get("arousal")
    if isinstance(v, (int, float)) and isinstance(a, (int, float)):
        if v < -0.22:
            return "angry" if a > 0.28 else "sad"
        return "smug" if v > 0.22 else "neutral"
    label = str(mood.get("label") or "").lower()
    if any(w in label for w in ("angry", "tilted", "annoyed", "furious", "frustrated")):
        return "angry"
    if any(w in label for w in ("smug", "upbeat", "proud", "cocky", "hyped")):
        return "smug"
    if any(w in label for w in ("sad", "down", "gloomy", "sleepy")):
        return "sad"
    return "neutral"


# --------------------------------------------------------------------------------------------- results

@dataclass(frozen=True)
class Gate:
    prompt: bool                       # True = she may be prompted about this event
    reason: str                        # ok | silent | status_only | kind_cooldown
    speak: str
    urgency: str


@dataclass(frozen=True)
class LineVerdict:
    ok: bool
    reason: str = ""                   # banned | repeat
    match: str = ""                    # the banned phrase, or the earlier line it repeats


@dataclass(frozen=True)
class Attempt:
    """One generation attempt. `rejected` is set only when the line failed the check before anything was heard,
    so a second attempt is still possible."""
    text: str = ""
    rejected: LineVerdict | None = None


@dataclass(frozen=True)
class Cue:
    text: str                          # appended to the narrator cue ("" when the reactor is off)
    angle: Angle | None


# --------------------------------------------------------------------------------------------- the reactor

class NarratorReactor:
    """Per-session narrator state: kind cooldowns, the angle deck, running bits and her recent lines."""

    def __init__(self, cfg: dict[str, Any] | None = None, *, clock: Callable[[], float] = time.monotonic,
                 rng: random.Random | None = None, angles: Iterable[Angle] = ANGLES) -> None:
        self.cfg: dict[str, Any] = copy.deepcopy(DEFAULT_NARRATOR_CFG)
        self.clock = clock
        self.rng = rng if rng is not None else random.Random()
        self.angles: tuple[Angle, ...] = tuple(angles)
        self._deck: list[Angle] = []
        self._last_angle: Angle | None = None
        self._cue_angle: Angle | None = None
        self._kind_prompted: dict[str, float] = {}
        self._lines: collections.deque[str] = collections.deque(maxlen=RECENT_LINES)
        self._counts: dict[str, Any] = {}
        self._callbacks: collections.deque[tuple[float, str, str]] = collections.deque(maxlen=12)
        self._trigger_log: collections.deque[tuple[float, str, str]] = collections.deque(maxlen=12)
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=30)
        self.stats = {"silent": 0, "statusOnly": 0, "kindCooldown": 0, "regenerated": 0, "dropped": 0}
        self.update_config(cfg or {})

    # ------------------------------------------------------------------ settings
    @property
    def enabled(self) -> bool:
        return self.cfg.get("reactorEnabled") is not False

    def update_config(self, cfg: dict[str, Any]) -> None:
        """Apply an already sanitized `narrator` settings patch (core.config.sanitize_narrator_patch)."""
        if isinstance(cfg, dict):
            self.cfg.update({k: copy.deepcopy(v) for k, v in cfg.items() if k in DEFAULT_NARRATOR_CFG})

    def banned_phrases(self) -> list[str]:
        raw = self.cfg.get("bannedPhrases")
        return [p for p in raw if isinstance(p, str) and normalize(p)] if isinstance(raw, list) else []

    # ------------------------------------------------------------------ gate
    def gate(self, event: dict[str, Any]) -> Gate:
        """Record the event (bits, triggers, history) and decide whether it may prompt her. Silent events are
        recorded too, so later cues can call back to them; they just never start a line."""
        now = self.clock()
        speak, urgency = effective_speak(event), effective_urgency(event)
        self._observe(event, now)
        if speak == "silent":
            return self._deny("silent", speak, urgency)
        if not self.enabled or speak == "always":
            return Gate(True, "ok", speak, urgency)
        facts = _facts(event)
        has_trigger = bool(_triggers(facts))
        if not has_trigger and self._status_only(facts):
            return self._deny("status_only", speak, urgency)
        cooldown = float(self.cfg.get("kindCooldownSec") or 0)
        last = self._kind_prompted.get(str(event.get("kind") or ""))
        if (cooldown > 0 and last is not None and now - last < cooldown and not has_trigger
                and urgency_rank(urgency) < urgency_rank("high")):
            return self._deny("kind_cooldown", speak, urgency)
        return Gate(True, "ok", speak, urgency)

    def _deny(self, reason: str, speak: str, urgency: str) -> Gate:
        key = {"silent": "silent", "status_only": "statusOnly", "kind_cooldown": "kindCooldown"}[reason]
        self.stats[key] += 1
        if self._history:
            self._history[-1]["gate"] = reason
        return Gate(False, reason, speak, urgency)

    @staticmethod
    def _status_only(facts: dict[str, Any]) -> bool:
        """Only standing-situation facts: no content keys beyond status ones, and some status to report."""
        content = [k for k in facts if k not in META_FACT_KEYS]
        if any(str(k).lower() not in STATUS_FACT_KEYS for k in content):
            return False
        return bool(content) or isinstance(facts.get("state"), dict)

    def note_prompted(self, event: dict[str, Any]) -> None:
        """The narrator is about to prompt the model about `event` (starts that kind's cooldown)."""
        self._kind_prompted[str(event.get("kind") or "")] = self.clock()

    # ------------------------------------------------------------------ running bits
    def _observe(self, event: dict[str, Any], now: float) -> None:
        facts = _facts(event)
        if facts.get("reset_bits") is True:
            self._counts.clear()
            self._callbacks.clear()
            self._trigger_log.clear()
        bits = facts.get("bits")
        if isinstance(bits, dict):
            self._counts = copy.deepcopy(bits)
        who = self._target(facts)
        for trig in _triggers(facts):
            self._trigger_log.append((now, trig, who))
        self._history.append({"at": now, "kind": str(event.get("kind") or "")[:40],
                              "speak": effective_speak(event), "urgency": effective_urgency(event),
                              "trigger": _triggers(facts)[:2], "gate": "ok"})

    @staticmethod
    def _target(facts: dict[str, Any]) -> str:
        """The other party in the moment: the killer, else the victim, else the speaker (never Hikari)."""
        for key in ("killer", "victim", "speaker"):
            name = _clean(facts.get(key), 40)
            if name and name.lower() not in _SELF_NAMES:
                return name
        return ""

    def bits_for(self, event: dict[str, Any]) -> list[str]:
        """Up to MAX_BITS_IN_CUE callbacks, the ones about this moment's people / cause first."""
        now = self.clock()
        facts = _facts(event)
        names = {n.lower() for n in (_clean(facts.get(k), 40) for k in ("killer", "victim", "speaker")) if n}
        cause = _clean(facts.get("cause"), 40).lower()
        relevant: list[str] = []
        other: list[str] = []

        def add(text: str, about: str) -> None:
            if text and text not in relevant and text not in other:
                (relevant if about and (about.lower() in names or about.lower() == cause) else other).append(text)

        counts = self._counts
        killed_by = counts.get("killed_by") if isinstance(counts.get("killed_by"), dict) else {}
        for name, n in sorted(killed_by.items(), key=lambda kv: -_int(kv[1])):
            if _int(n) >= 2:
                add(f"{_clean(name, 40)} has beaten you {_int(n)} times", _clean(name, 40))
        by_cause = counts.get("deaths_by_cause") if isinstance(counts.get("deaths_by_cause"), dict) else {}
        for c, n in sorted(by_cause.items(), key=lambda kv: -_int(kv[1])):
            if _int(n) >= 2:
                add(f"{_ordinal(_int(n))} death by {_clean(c, 40)}", _clean(c, 40))
        nemesis = _clean(counts.get("nemesis"), 40)
        if nemesis:
            add(f"your nemesis this session: {nemesis}", nemesis)
        for key, text in (("kill_streak", "{n} eliminations without dying"),
                          ("death_streak", "{n} deaths without an elimination")):
            if _int(counts.get(key)) >= 3:
                add(text.format(n=_int(counts.get(key))), "")
        for at, text, target in reversed(self._callbacks):
            if now - at <= CALLBACK_TTL_SEC:
                add(f"{text} {_ago(now - at)}", target)
        own = {(t, self._target(facts)) for t in _triggers(facts)}       # this moment's trigger is not a callback
        for at, trig, who in reversed(self._trigger_log):
            if now - at <= CALLBACK_TTL_SEC and (trig, who) not in own:
                add(f"earlier: {trig.replace('_', ' ')}{f' ({who})' if who else ''} {_ago(now - at)}", who)
        return (relevant + other)[:MAX_BITS_IN_CUE]

    # ------------------------------------------------------------------ angle deck
    def draw_angle(self, mood: dict[str, Any] | None = None) -> Angle | None:
        """Mood-weighted draw without replacement; a fresh deck never starts with the angle just used."""
        if not self.angles:
            return None
        if not self._deck:
            self._deck = list(self.angles)
        pool = [a for a in self._deck if a is not self._last_angle] or list(self._deck)
        bucket = mood_bucket(mood)
        weights = [MOOD_WEIGHT if bucket in a.moods else 1.0 for a in pool]
        pick = self.rng.random() * sum(weights)
        chosen = pool[-1]
        for angle, w in zip(pool, weights):
            pick -= w
            if pick < 0:
                chosen = angle
                break
        self._deck.remove(chosen)
        self._last_angle = chosen
        return chosen

    # ------------------------------------------------------------------ cue
    def cue(self, event: dict[str, Any], facts: dict[str, Any] | None = None,
            mood: dict[str, Any] | None = None) -> Cue:
        """Reactor notes for the narrator cue: what happened, running bits, one angle, and what to avoid."""
        if not self.enabled:
            self._cue_angle = None
            return Cue("", None)
        facts = _facts(event) if facts is None else (facts if isinstance(facts, dict) else {})
        notes: list[str] = []
        happened = self.trigger_summary(facts)
        if happened:
            notes.append(f"What happened: {happened}")
        if event.get("kind") == "speech":
            speaker, text = _clean(facts.get("speaker"), 40), _clean(facts.get("text"), 240)
            if speaker and text:
                notes.append(f'{speaker} said: "{text}". React to it in your own words; never repeat or quote it.')
        bits = self.bits_for(dict(event, facts=facts))
        if bits:
            notes.append("Running bits you could call back to, only if one fits: " + "; ".join(bits) + ".")
        angle = self.draw_angle(mood)
        self._cue_angle = angle
        if angle is not None:
            notes.append(f"Angle idea, take it or leave it: {angle.text}.")
        notes.append("Don't report raw status (your health, ammo, being alive, respawning, your loadout) unless "
                     "that is the joke itself.")
        banned = self.banned_phrases()[:MAX_BANNED_IN_CUE]
        if banned:
            notes.append("Never say these stock phrases or close variants: "
                         + ", ".join(f'"{p}"' for p in banned) + ".")
        return Cue("Narrator notes (information, not a script): " + " ".join(notes), angle)

    @staticmethod
    def trigger_summary(facts: dict[str, Any]) -> str:
        """Plain statement of the moment's trigger facts, e.g. "[BOT]Morgan took out Hikari with a flamethrower;
        3rd time (nemesis: ...)". "" when the event names no trigger, cause, killer or victim."""
        killer, victim = _clean(facts.get("killer"), 40), _clean(facts.get("victim"), 40)
        cause = _clean(facts.get("cause"), 60)
        triggers = _triggers(facts)
        me_killer, me_victim = killer.lower() in _SELF_NAMES, victim.lower() in _SELF_NAMES
        if killer and victim and killer.lower() == victim.lower():
            text = "you took yourself out" if me_victim else f"{victim} took themselves out"
        elif killer and victim:
            text = (f"you were taken out by {killer}" if me_victim else
                    f"you took out {victim}" if me_killer else f"{killer} took out {victim}")
        elif killer:
            text = "you took someone out" if me_killer else f"killer: {killer}"
        elif victim:
            text = "you went down" if me_victim else f"{victim} went down"
        else:
            text = ""
        if cause:
            text = f"{text} with {cause}" if text else f"cause: {cause}"
        bits = facts.get("bits") if isinstance(facts.get("bits"), dict) else {}
        killed_by = bits.get("killed_by") if isinstance(bits.get("killed_by"), dict) else {}
        count = _int(killed_by.get(killer)) if killer else 0
        if count >= 2 and text:
            text += f"; {_ordinal(count)} time"
        if triggers:
            why = ", ".join(t.replace("_", " ") + (f" ({_trigger_meaning(t)})" if t in GENERIC_TRIGGERS else "")
                            for t in triggers)
            text = f"{text} - notable because: {why}" if text else f"notable because: {why}"
        return text

    # ------------------------------------------------------------------ line check
    def check_line(self, text: str, refs: Iterable[str] = ()) -> LineVerdict:
        """Banned phrase, or too similar to one of her recent narrator lines / the speech she is reacting to."""
        if not self.enabled:
            return LineVerdict(True)
        norm = normalize(text)
        if not norm:
            return LineVerdict(True)
        padded = f" {norm} "
        for phrase in self.banned_phrases():
            if f" {normalize(phrase)} " in padded:
                return LineVerdict(False, "banned", phrase)
        threshold = float(self.cfg.get("repeatSimilarity") or DEFAULT_NARRATOR_CFG["repeatSimilarity"])
        for old in [*self._lines, *[r for r in refs if isinstance(r, str)]]:
            if similarity(norm, old) >= threshold:
                return LineVerdict(False, "repeat", old)
        return LineVerdict(True)

    def speech_refs(self, event: dict[str, Any]) -> list[str]:
        """Text she must not echo: what a speaker in the game just said."""
        if event.get("kind") != "speech":
            return []
        text = _clean(_facts(event).get("text"), 400)
        return [text] if text else []

    @staticmethod
    def nudge(verdict: LineVerdict) -> dict[str, str]:
        """The one regeneration's extra instruction."""
        if verdict.reason == "banned":
            content = f'You were about to say "{verdict.match}". That phrase is worn out; say something different.'
        else:
            content = (f'You just said something like "{_clean(verdict.match, 200)}". Say something different: '
                       "new words and a new angle.")
        return {"role": "system", "content": content}

    async def speak_checked(self, attempt: Callable[[list[dict[str, str]]], Awaitable[Attempt]],
                            messages: list[dict[str, str]]) -> str:
        """Run `attempt`; a line rejected before anything was heard gets ONE regeneration with a nudge, and is
        dropped silently if that fails too. Returns the text that was delivered ("" = nothing)."""
        first = await attempt(messages)
        if first.rejected is None or not self.enabled:
            return first.text
        self.stats["regenerated"] += 1
        second = await attempt([*messages, self.nudge(first.rejected)])
        if second.rejected is None:
            return second.text
        self.stats["dropped"] += 1
        return ""

    def record_spoken(self, event: dict[str, Any], line: str) -> None:
        """A narrator line was really voiced: remember it for the repeat check, and the cue's angle as a bit."""
        norm = normalize(line)
        if not norm:
            return
        self._lines.append(norm)
        angle, self._cue_angle = self._cue_angle, None
        target = self._target(_facts(event))
        if angle is not None and angle.callback and target:
            self._callbacks.append((self.clock(), angle.callback.format(target=target), target))

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "deckRemaining": len(self._deck),
                "lastAngle": self._last_angle.id if self._last_angle else None,
                "recentLines": len(self._lines), "bits": self.bits_for({}), "stats": dict(self.stats),
                "recentEvents": [dict(h) for h in list(self._history)[-8:]]}


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
