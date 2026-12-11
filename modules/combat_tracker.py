"""Game-agnostic combat tally: turns normalized obituaries into notable-moment triggers and session bits.

An integration converts its own kill feed into ``Obituary`` records (who killed whom, how, on which team)
and feeds them here in order, plus optional health samples for the tracked player. The tracker answers
with ids from ``core.game_events.GENERIC_TRIGGERS`` and the ``BITS_KEYS`` tallies, so the narrator can say
"the same opponent got me three times" without knowing which game is running. Call ``reset()`` when a
map or round starts over. Nothing here knows any game by name.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass


# Tunables -------------------------------------------------------------------------------------------
NEMESIS_MIN_KILLS = 3            # unanswered kills by one opponent before they count as her nemesis
REPEAT_CAUSE_MIN = 2             # deaths to the same repeat-worthy cause before "it got me again"
KILL_STREAK_MIN = 3              # eliminations without dying; fires at 3, 6, 9, ...
DEATH_STREAK_MIN = 3             # deaths without an elimination; fires at 3, 6, 9, ...
MULTI_KILL_MIN = 2               # eliminations ...
MULTI_KILL_WINDOW_SEC = 4.0      # ... within this many seconds
CLUTCH_LOW_HEALTH = 20           # alive at or below this health counts as "nearly dead"
CLUTCH_RECOVERED_HEALTH = 60     # back at or above this health within the window means she pulled through
CLUTCH_WINDOW_SEC = 20.0         # the low sample and the recovery (or the won fight) must be this close
CLUTCH_KILL_LOW_MAX_AGE_SEC = 5.0  # a kill only counts as "won while low" if she was still low this recently
CLUTCH_CONFIRM_SEC = 2.0         # after a kill while low, a distinct post-kill sample must show her alive
BITS_TOP_N = 3                   # largest per-opponent / per-cause tallies included in bits

# Category defaults for integrations that pass no per-cause hints on an obituary.
NOTABLE_CATEGORIES = frozenset({"fire"})
REPEAT_CATEGORIES = frozenset({"artillery", "airstrike"})
ENVIRONMENT_CATEGORY = "environment"
SELF_CATEGORY = "self"
UNKNOWN = "unknown"

TRIGGER_ORDER = ("self_kill", "teamkilled", "revenge_kill", "nemesis", "multi_kill", "notable_cause",
                 "repeat_cause", "environment_death", "kill_streak", "death_streak", "clutch_survival")
"""Most specific first: ``CombatResult.trigger`` is the first of these that fired. Every id is one of
``core.game_events.GENERIC_TRIGGERS`` and every bits key one of ``BITS_KEYS`` (tests enforce both)."""


@dataclass(frozen=True)
class Obituary:
    """One death that involved the tracked player, in game-neutral terms.

    ``killer`` is None when the world did it (a fall, the map). ``killer_is_player`` / ``victim_is_player``
    say which side the tracked player was on (both for a self-kill). ``notable`` / ``repeats`` are optional
    per-cause hints from the integration; None falls back to the category defaults above.
    """
    cause: str = UNKNOWN
    cause_category: str = UNKNOWN
    killer: str | None = None
    victim: str | None = None
    killer_team: str | None = None
    victim_team: str | None = None
    timestamp: float | None = None
    killer_is_player: bool = False
    victim_is_player: bool = False
    by_world: bool | None = None
    notable: bool | None = None
    repeats: bool | None = None


@dataclass(frozen=True)
class CombatResult:
    triggers: tuple[str, ...]
    bits: dict

    @property
    def trigger(self) -> str | None:
        return self.triggers[0] if self.triggers else None


def _name(value: str | None) -> str | None:
    text = str(value or "").strip()
    return text or None


def _ordered(fired: set[str]) -> tuple[str, ...]:
    return tuple(t for t in TRIGGER_ORDER if t in fired)


def _streak_hit(count: int, minimum: int) -> bool:
    return count >= minimum and count % minimum == 0


class CombatTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget everything: call at a new map or round."""
        self.kills = 0
        self.deaths = 0
        self.kill_streak = 0
        self.death_streak = 0
        self.killed_by: Counter[str] = Counter()          # every death by a named opponent (bits)
        self.deaths_by_cause: Counter[str] = Counter()
        self._unanswered: Counter[str] = Counter()        # kills by an opponent since she last got them back
        self.nemesis: str | None = None
        self._kill_times: deque[float] = deque(maxlen=8)
        self._last_death_at: float | None = None
        self._low_at: float | None = None                 # time of the first low-health sample in this scrape
        self._low_recent_at: float | None = None          # most recent sample at or below CLUTCH_LOW_HEALTH
        self._still_low: bool = False                     # True only while the latest health reading is still low
        self._last_health_at: float | None = None         # timestamp of the latest health sample
        self._won_low_at: float | None = None             # time she eliminated someone while low
        self._won_low_sample_at: float | None = None      # health-sample time when the kill landed (must advance)

    # -- inputs ------------------------------------------------------------------------------------
    def record(self, obit: Obituary) -> CombatResult:
        """Count one obituary and return the triggers it caused (empty when it was ordinary)."""
        cause = _name(obit.cause) or UNKNOWN
        category = _name(obit.cause_category) or UNKNOWN
        killer, victim = _name(obit.killer), _name(obit.victim)
        when = obit.timestamp if isinstance(obit.timestamp, (int, float)) else None
        fired: set[str] = set()

        if obit.victim_is_player:
            self._count_death(obit, cause, category, killer, when, fired)
        elif not obit.killer_is_player or not self._count_kill(obit, victim, when, fired):
            return CombatResult((), self.bits())    # not about her, or she hit a teammate: no moment
        if obit.notable if obit.notable is not None else category in NOTABLE_CATEGORIES:
            fired.add("notable_cause")
        return CombatResult(_ordered(fired), self.bits())

    def sample_health(self, health: float | None, timestamp: float | None, *, alive: bool | None = True) -> CombatResult:
        """Feed one real health reading. Fires clutch_survival only from samples, never by guessing."""
        if not isinstance(health, (int, float)) or not isinstance(timestamp, (int, float)):
            return CombatResult((), self.bits())
        ts = float(timestamp)
        if alive is False or health <= 0 or (self._last_death_at is not None and self._low_at is not None
                                             and self._low_at <= self._last_death_at):
            self._clear_low()
            self._last_health_at = ts
            if alive is False or health <= 0:
                return CombatResult((), self.bits())
        if self._last_death_at is not None and ts <= self._last_death_at:
            return CombatResult((), self.bits())
        if self._low_at is not None and ts - self._low_at > CLUTCH_WINDOW_SEC:
            self._clear_low()
        is_distinct_sample = self._last_health_at is None or ts > self._last_health_at
        self._last_health_at = ts
        if health <= CLUTCH_LOW_HEALTH:
            if self._low_at is None:
                self._low_at = ts
            self._low_recent_at = ts
            self._still_low = True
        else:
            self._still_low = False
        if self._low_at is None:
            return CombatResult((), self.bits())
        recovered = health >= CLUTCH_RECOVERED_HEALTH
        won = (
            is_distinct_sample
            and self._won_low_at is not None
            and ts > self._won_low_at
            and (self._won_low_sample_at is None or ts > self._won_low_sample_at)
            and ts - self._won_low_at >= CLUTCH_CONFIRM_SEC
        )
        if recovered or won:
            self._clear_low()
            return CombatResult(("clutch_survival",), self.bits())
        return CombatResult((), self.bits())

    # -- output ------------------------------------------------------------------------------------
    def bits(self) -> dict:
        out: dict = {"kills": self.kills, "deaths": self.deaths,
                     "kill_streak": self.kill_streak, "death_streak": self.death_streak}
        if self.killed_by:
            out["killed_by"] = dict(self.killed_by.most_common(BITS_TOP_N))
        if self.deaths_by_cause:
            out["deaths_by_cause"] = dict(self.deaths_by_cause.most_common(BITS_TOP_N))
        if self.nemesis:
            out["nemesis"] = self.nemesis
        return out

    # -- internals ---------------------------------------------------------------------------------
    def _count_death(self, obit: Obituary, cause: str, category: str, killer: str | None,
                     when: float | None, fired: set[str]) -> None:
        self.deaths += 1
        self.death_streak += 1
        self.kill_streak = 0
        self.deaths_by_cause[cause] += 1
        if when is not None:
            self._last_death_at = float(when)
        self._clear_low()
        if obit.killer_is_player or category == SELF_CATEGORY:
            fired.add("self_kill")
        elif obit.killer_team and obit.victim_team and obit.killer_team == obit.victim_team:
            fired.add("teamkilled")
        elif killer:
            self.killed_by[killer] += 1
            self._unanswered[killer] += 1
            if self._unanswered[killer] >= NEMESIS_MIN_KILLS:
                self.nemesis = killer
                fired.add("nemesis")
        is_world_death = (
            obit.by_world if obit.by_world is not None
            else (killer is None and not obit.killer_is_player and category == ENVIRONMENT_CATEGORY)
        )
        if is_world_death and not obit.killer_is_player and category != SELF_CATEGORY:
            fired.add("environment_death")
        repeats = obit.repeats if obit.repeats is not None else category in REPEAT_CATEGORIES
        if repeats and cause != UNKNOWN and self.deaths_by_cause[cause] >= REPEAT_CAUSE_MIN:
            fired.add("repeat_cause")
        if _streak_hit(self.death_streak, DEATH_STREAK_MIN):
            fired.add("death_streak")

    def _count_kill(self, obit: Obituary, victim: str | None, when: float | None, fired: set[str]) -> bool:
        if obit.killer_team and obit.victim_team and obit.killer_team == obit.victim_team:
            return False  # she shot a teammate: not an elimination for any streak or tally
        self.kills += 1
        self.kill_streak += 1
        self.death_streak = 0
        if victim:
            if self.nemesis == victim:
                fired.add("revenge_kill")
                self.nemesis = None
            self._unanswered.pop(victim, None)
        if when is not None:
            self._kill_times.append(float(when))
            recent = [t for t in self._kill_times if when - t <= MULTI_KILL_WINDOW_SEC]
            if len(recent) >= MULTI_KILL_MIN:
                fired.add("multi_kill")
            if (
                self._still_low
                and self._low_recent_at is not None
                and 0.0 <= float(when) - self._low_recent_at <= CLUTCH_KILL_LOW_MAX_AGE_SEC
            ):
                self._won_low_at = float(when)
                self._won_low_sample_at = self._last_health_at
        if _streak_hit(self.kill_streak, KILL_STREAK_MIN):
            fired.add("kill_streak")
        return True

    def _clear_low(self) -> None:
        self._low_at = None
        self._low_recent_at = None
        self._still_low = False
        self._won_low_at = None
        self._won_low_sample_at = None
