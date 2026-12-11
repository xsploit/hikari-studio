"""Hikari's in-game mood: a cheap, deterministic read of recent play that sets her Omni-Bot playstyle.

No AI call. The input is the Decider's sanitized tactical summary (recent deaths, eliminations, repeated-death
sectors); the output is a public-safe mood for commentary, chat and the Decider, plus the playstyle the bot uses
as the health floor for keeping her chosen objective boosted (`bot hikari_style`).
"""
from __future__ import annotations

# mood -> (playstyle, strength). A stronger mood takes over at once; a weaker one waits out HOLD_SEC.
MOODS: dict[str, tuple[str, int]] = {
    "focused": ("normal", 0),
    "confident": ("aggressive", 1),
    "rattled": ("careful", 2),
    "frustrated": ("careful", 3),
}
HOLD_SEC = 45.0


def read_mood(tactical: dict | None) -> tuple[str, str]:
    """-> (mood, short public reason) from the tactical summary of the last ~90-150 seconds."""
    tac = tactical if isinstance(tactical, dict) else {}
    deaths = int(tac.get("recent_deaths_90s") or 0)
    elims = int(tac.get("recent_eliminations_90s") or 0)
    spot = tac.get("repeated_death_sector") or tac.get("approximate_death_sector")
    if isinstance(spot, dict) and int(spot.get("deaths") or 0) >= 2:
        return "frustrated", f"died {int(spot['deaths'])} times in the same spot"
    for item in tac.get("repeated_death_objectives") or ():
        if isinstance(item, dict) and int(item.get("deaths") or 0) >= 2:
            label = str(item.get("label") or "the same objective")[:60]
            return "frustrated", f"died {int(item['deaths'])} times going for {label}"
    if deaths >= 3:
        return "rattled", f"died {deaths} times in the last minute and a half"
    if elims >= 3 and deaths == 0:
        return "confident", f"{elims} eliminations without dying"
    return "focused", "steady play"


class GameMood:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mood = "focused"
        self.reason = "steady play"
        self.since = float("-inf")

    @property
    def style(self) -> str:
        return MOODS[self.mood][0]

    def update(self, tactical: dict | None, now: float) -> bool:
        """Move toward the mood the recent play suggests; True when the mood changed."""
        target, reason = read_mood(tactical)
        if target == self.mood:
            self.reason = reason
            return False
        if MOODS[target][1] <= MOODS[self.mood][1] and now - self.since < HOLD_SEC:
            return False
        self.mood, self.reason, self.since = target, reason, now
        return True

    def public(self) -> dict:
        return {"mood": self.mood, "playstyle": self.style, "why": self.reason}
