"""Completed-map win/loss feed from the Lua `HIKARI_EVENT round_result` line.

The Lua side prints at most one line per InitGame, only during native intermission (gamestate 3)
and only once CS_MULTI_MAPWINNER "w" is exactly "0" (Axis) or "1" (Allies):

    <server_ms> HIKARI_EVENT round_result time=<levelTime> map=<id> w=<0|1> winner=<1|2> team=<0|1|2>

`team` is Hikari's last valid sess.sessionTeam of that round (1 Axis / 2 Allies), 0 when never seen.
This module turns that line into one immutable RoundResult and hands each one out exactly once,
deduplicated across map transitions and studio restarts through a small JSON state file.
It never guesses: a malformed, contradictory or draw line produces nothing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from types import MappingProxyType

try:  # same labels as the live context when available; keep this module importable on its own
    from modules.match_context import format_map_name
except ImportError:  # pragma: no cover - exercised only when loaded outside the studio package
    def format_map_name(map_id: str | None) -> str:
        raw = str(map_id or "").strip().lower()
        return raw.replace("_", " ").title()

TEAM_NAMES = {1: "Axis", 2: "Allies"}
OUTCOMES = ("won", "lost", "unknown")
DEDUP_KEYS = 64                 # bounded memory of announced rounds (many map rotations)
CONTEXT_TTL_SEC = 8 * 3600      # covers a 6.5 h broadcast plus warm-up and overruns
TAIL_BYTES = 65536

_LINE = re.compile(r"(?m)^[ \t]*(\d{1,10}) HIKARI_EVENT (round_result|match_init) ([^\r\n]*)")
_RESULT_FIELDS = re.compile(
    r"^time=(\d{1,10}) map=([a-z0-9_]{1,48}) w=(-?\d{1,2}) winner=(-?\d{1,2}) team=(-?\d{1,2})[ \t]*$")
_MAP_ID = re.compile(r"[a-z0-9_]{1,48}")
_INIT_MAP = re.compile(r"\bmap=([a-z0-9_]{1,48})(?=\s|$)")


@dataclass(frozen=True)
class RoundResult:
    """One completed map. Frozen: the prompt, Twitch replies and narration all read the same object."""
    key: str
    map_id: str
    map: str
    winner: str          # "Axis" | "Allies"
    our_team: str | None  # "Axis" | "Allies" | None when Hikari's team was never seen this round
    outcome: str         # "won" | "lost" | "unknown"
    level_time: int
    server_ms: int

    def public_facts(self) -> MappingProxyType:
        facts = {"previous_map": self.map, "winner": self.winner, "outcome": self.outcome}
        if self.our_team:
            facts["our_team"] = self.our_team
        return MappingProxyType(facts)

    def sentence(self) -> str:
        if self.outcome == "unknown":
            return f"{self.map} finished: {self.winner} won. Hikari's team for that map is unknown."
        return f"{self.map} finished: {self.winner} won, so Hikari's team ({self.our_team}) {self.outcome}."

    def to_json(self) -> dict:
        return {"key": self.key, "map_id": self.map_id, "map": self.map, "winner": self.winner,
                "our_team": self.our_team, "outcome": self.outcome,
                "level_time": self.level_time, "server_ms": self.server_ms}

    @classmethod
    def from_json(cls, data: object) -> "RoundResult | None":
        try:
            item = cls(**{name: data[name] for name in cls.__dataclass_fields__})  # type: ignore[index]
        except (KeyError, TypeError):
            return None
        valid = (isinstance(item.key, str) and len(item.key) == 24
                 and isinstance(item.map_id, str) and _MAP_ID.fullmatch(item.map_id) is not None
                 and isinstance(item.map, str) and 0 < len(item.map) <= 64
                 and item.winner in TEAM_NAMES.values()
                 and item.our_team in (None, *TEAM_NAMES.values()) and item.outcome in OUTCOMES
                 and _is_int(item.level_time) and _is_int(item.server_ms))
        return item if valid else None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def file_identity(st: os.stat_result) -> str:
    """Identity of one log file that survives appends but changes when the server rotates the log.

    dev/inode (Windows: volume serial + file index) plus the creation time where the OS reports one:
    st_birthtime_ns (Windows 3.12+, macOS/BSD) or, on Windows only, st_ctime_ns (creation time there).
    Linux ctime changes on every append, so it is never used.
    """
    birth = getattr(st, "st_birthtime_ns", None)
    if birth is None and os.name == "nt":
        birth = st.st_ctime_ns
    return f"{st.st_dev}:{st.st_ino}:{birth if birth is not None else ''}"


def parse_round_results(text: str, *, log_identity: str = "") -> list[RoundResult]:
    """Every valid round_result in `text`, oldest first. Invalid or contradictory lines are dropped."""
    results: list[RoundResult] = []
    init_map: str | None = None
    for match in _LINE.finditer(text):
        server_ms, kind, fields = int(match.group(1)), match.group(2), match.group(3)
        if kind == "match_init":
            found = _INIT_MAP.search(fields)
            init_map = found.group(1) if found else None
            continue
        parsed = _RESULT_FIELDS.match(fields)
        if not parsed:
            continue
        level_time, map_id = int(parsed.group(1)), parsed.group(2)
        w, winner, team = int(parsed.group(3)), int(parsed.group(4)), int(parsed.group(5))
        if w not in (0, 1) or winner != w + 1 or team not in (0, 1, 2):
            continue  # draw (-1), unset or inconsistent winner: never guess
        if init_map is not None and init_map != map_id:
            continue  # the line names another map than the round it was printed in
        our_team = TEAM_NAMES.get(team)
        outcome = "unknown" if our_team is None else ("won" if team == winner else "lost")
        digest = hashlib.sha256(f"{log_identity}|{server_ms}|{level_time}|{map_id}|{w}|{team}".encode()).hexdigest()
        results.append(RoundResult(key=digest[:24], map_id=map_id, map=format_map_name(map_id),
                                   winner=TEAM_NAMES[winner], our_team=our_team, outcome=outcome,
                                   level_time=level_time, server_ms=server_ms))
    return results


class RoundResultFeed:
    """Hands each completed-map result out once; remembers it across map changes and restarts.

    State file (JSON, atomic replace): {"seen": [key, ...<=64], "last": RoundResult, "last_at": epoch}.
    Without a state file the first poll only primes: results already in the log are marked seen and
    never announced (a restarted studio cannot re-speak an old map), but the newest one quietly becomes
    the previous-map context so "did we win?" still has a factual answer.
    The previous-map result stays current until a newer result replaces it, capped at CONTEXT_TTL_SEC.
    Every file error is swallowed: polling must never break the game loop.
    """

    def __init__(self, log: Path | str, state_path: Path | str | None = None, *,
                 context_ttl_sec: float = CONTEXT_TTL_SEC, clock=time.time) -> None:
        self.log = Path(log)
        self.state_path = Path(state_path) if state_path else self.log.with_name("hikari_round_results.json")
        self.context_ttl_sec = context_ttl_sec
        self.clock = clock
        self.seen: deque[str] = deque(maxlen=DEDUP_KEYS)
        self.last: RoundResult | None = None
        self.last_at = 0.0
        self.primed = self._load()

    def _load(self) -> bool:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        seen = data.get("seen")
        if isinstance(seen, list):
            self.seen.extend(k for k in seen[-DEDUP_KEYS:] if isinstance(k, str) and len(k) == 24)
        self.last = RoundResult.from_json(data.get("last"))
        last_at = data.get("last_at")
        self.last_at = float(last_at) if self.last and isinstance(last_at, (int, float)) \
            and not isinstance(last_at, bool) and last_at == last_at else 0.0
        return True

    def _save(self) -> None:
        payload = {"seen": list(self.seen), "last": self.last.to_json() if self.last else None,
                   "last_at": self.last_at}
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".round-results-", dir=self.state_path.parent)
        except OSError:
            return  # dedup still holds in memory for this process
        try:
            with os.fdopen(fd, "w", encoding="utf8") as file:
                json.dump(payload, file)
            os.replace(tmp, self.state_path)
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _tail(self) -> tuple[str, str]:
        """(text, file identity) from one open handle, so both describe the same file."""
        try:
            with self.log.open("rb") as file:
                identity = file_identity(os.fstat(file.fileno()))
                length = file.seek(0, 2)
                file.seek(max(0, length - TAIL_BYTES))
                data = file.read()
        except OSError:
            return "", ""
        if length > TAIL_BYTES:
            data = data.split(b"\n", 1)[-1]  # drop the cut-off first line
        return data.decode("ascii", "ignore"), identity

    def poll(self) -> RoundResult | None:
        """The newest not-yet-announced result, marked seen and persisted *before* it is returned.

        Persist-then-return means a crash can at worst drop one announcement, never repeat it.
        Older unseen results in the same poll are marked seen silently (no backlog of speech).
        """
        text, identity = self._tail()
        if not text:
            return None
        # The byte tail may contain more rounds than our bounded identity cache. Older lines outside
        # that window would otherwise reappear as "fresh" and evict newer keys on every poll.
        found = parse_round_results(text, log_identity=identity)[-DEDUP_KEYS:]
        fresh = [item for item in found if item.key not in self.seen]
        if not self.primed:
            self.primed = True
            self.seen.extend(item.key for item in fresh)
            if fresh:  # silent: context only, never narration
                self.last, self.last_at = fresh[-1], self.clock()
            self._save()
            return None
        if not fresh:
            return None
        self.seen.extend(item.key for item in fresh)
        self.last, self.last_at = fresh[-1], self.clock()
        self._save()
        return self.last

    def current(self) -> RoundResult | None:
        """The last announced result while it is still recent enough to be the previous map."""
        if self.last and self.clock() - self.last_at <= self.context_ttl_sec:
            return self.last
        return None


def result_context(result: RoundResult | None) -> dict | None:
    """Prompt-context block for the persona/Twitch replies, built from the same immutable result."""
    if result is None:
        return None
    return {**result.public_facts(),
            "note": "Confirmed result of the previous completed map. Mention it when asked; never invent a score."}


def result_commentary_facts(result: RoundResult) -> dict:
    """Narration facts for the single round_result commentary cue."""
    return {"event": "round_result", "status": "confirmed", **result.public_facts(),
            "summary": result.sentence(),
            "note": "Say this once. Do not guess a score, objectives or reasons beyond these facts."}
