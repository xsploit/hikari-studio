"""Bounded Twitch suggestions that resolve to the game server's legal choices."""

from collections import Counter, deque
from dataclasses import dataclass
import re

from modules.etlegacy_game import objective_label


ROLE_ALIASES = {
    "ROLE_Soldier": ("soldier", "heavy", "heavy weapons"),
    "ROLE_Medic": ("medic",),
    "ROLE_Engineer": ("engineer", "engie", "eng"),
    "ROLE_FieldOps": ("field ops", "fieldops", "fops"),
    "ROLE_CovertOps": ("covert ops", "covertops", "covert", "covops", "cov ops"),
}
_OBJECTIVE_ALIASES = {
    "BUILD_Tank": ("repair tank", "fix tank"),
    "ESCORT_tank": ("escort tank", "push tank"),
    "MOUNT_tank": ("mount tank", "tank gun", "turret"),
    "BUILD_Truck": ("repair truck", "fix truck"),
    "ESCORT_truck": ("escort truck", "push truck"),
    "BUILD_Command_Post": ("command post", "cp"),
}
_ACTION_GROUPS = {
    "airstrike": ("AIRSTRIKE_",),
    "artillery": ("ARTILLERY_",),
    "flank": ("DETOUR_",),
    "detour": ("DETOUR_",),
    "satchel": ("SATCHEL_",),
    "machine gun": ("MOUNTMG42_", "MOBILEMG42_"),
    "mortar": ("MORTAR_", "MOBILEMORTAR_"),
    "smoke": ("SMOKEBOMB_",),
}
_SUGGESTION_COMMAND = re.compile(r"!(?:suggest|go)(?:\s|$)", re.IGNORECASE | re.ASCII)
_SUGGESTION_ARGUMENT = re.compile(r"[A-Za-z0-9 _-]{1,64}\Z")
_LOGIN = re.compile(r"[a-z0-9_]{1,25}\Z")
VOTE_LIFETIME_SEC = 60.0
VOTE_COOLDOWN_SEC = 20.0
MAX_VOTERS = 128


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def suggestion_command(text: str) -> tuple[bool, str]:
    text = text.strip()
    command = _SUGGESTION_COMMAND.match(text)
    if command is None:
        return False, ""
    argument = text[command.end():].strip()
    if not _SUGGESTION_ARGUMENT.fullmatch(argument):
        return True, ""
    return True, _normalized(argument)


def resolve_suggestion(argument: str, options: dict[str, str]) -> str | None:
    """Resolve a strict command using canonical IDs, legal labels, and documented aliases."""
    argument = _normalized(argument).removeprefix("class ").removeprefix("role ")
    if not argument:
        return None
    for goal, label in options.items():
        aliases = ROLE_ALIASES.get(goal, _OBJECTIVE_ALIASES.get(goal, ()))
        if argument in (*aliases, _normalized(goal), _normalized(label), _normalized(objective_label(goal, options))):
            return goal
    prefixes = _ACTION_GROUPS.get(argument)
    if prefixes:
        matches = [goal for goal in options if goal.startswith(prefixes)]
        if len(matches) == 1:
            return matches[0]
    return None


@dataclass(frozen=True, slots=True)
class ViewerVote:
    objective: str
    message_id: str
    at: float


class ViewerVotes:
    """Keep one expiring vote per IRC login on the current map."""

    def __init__(self) -> None:
        self.map_id = ""
        self.votes: dict[str, ViewerVote] = {}

    def clear(self) -> None:
        self.map_id = ""
        self.votes.clear()

    def _scope(self, map_id: str, now: float) -> None:
        if map_id != self.map_id:
            self.clear()
            self.map_id = map_id
        self.votes = {
            login: vote for login, vote in self.votes.items()
            if now - vote.at < VOTE_LIFETIME_SEC
        }

    def record(self, map_id: str, login: str, message_id: str, objective: str, now: float) -> bool:
        login = login.lower()
        if not map_id or not _LOGIN.fullmatch(login) or not message_id:
            return False
        self._scope(map_id, now)
        previous = self.votes.get(login)
        if previous is not None:
            if previous.message_id == message_id or now - previous.at < VOTE_COOLDOWN_SEC:
                return False
        elif len(self.votes) >= MAX_VOTERS:
            return False
        self.votes[login] = ViewerVote(objective, message_id, now)
        return True

    def leading(self, map_id: str, options: dict[str, str], now: float) -> tuple[str, int] | None:
        if not map_id:
            return None
        self._scope(map_id, now)
        counts = Counter(vote.objective for vote in self.votes.values() if vote.objective in options)
        if not counts:
            return None
        return counts.most_common(1)[0]

    def consume(self, objective: str) -> None:
        for login, vote in self.votes.items():
            if vote.objective == objective:
                self.votes[login] = ViewerVote("", vote.message_id, vote.at)

    def purge(self, *, message_id: str = "", login: str = "", full_clear: bool = False) -> None:
        if full_clear:
            self.clear()
        elif login:
            self.votes.pop(login.lower(), None)
        elif message_id:
            self.votes = {login: vote for login, vote in self.votes.items() if vote.message_id != message_id}


HELP_COMMANDS = frozenset({"!hikari", "!options"})
HELP_TEXT = "Steer Hikari with !go <choice>. One vote per viewer. Type !options for the current map's choices."
REMINDER_TEXT = "Want to steer Hikari? Type !hikari for help or !options to see what chat can vote for."


def format_vote_options(options: dict[str, str]) -> str:
    """Only advertise choices the same !go resolver will accept right now."""
    objectives, roles, tactics = [], [], []
    for goal, label in options.items():
        aliases = ROLE_ALIASES.get(goal, _OBJECTIVE_ALIASES.get(goal, ()))
        groups = [name for name, prefixes in _ACTION_GROUPS.items() if goal.startswith(prefixes)]
        choices = (*aliases, *groups, _normalized(label), _normalized(goal))
        choice = next((text for text in choices if 0 < len(text) <= 48
                       and resolve_suggestion(text, options) == goal), "")
        if choice:
            group = roles if goal in ROLE_ALIASES else tactics if groups else objectives
            group.append(choice)
    short = objectives[:2] + roles[:2] + tactics[:2]
    if not short:
        return "There are no vote options right now. Try !options once Hikari is back in play."
    return "Vote with !go <choice>. Available now: " + " | ".join(short)


class ViewerCommandHelp:
    """Reply to help requests and nudge active chat at a configurable interval."""

    def __init__(self):
        self.last_help = float("-inf")
        self.last_reminder: float | None = None
        self.chat_lines: deque[float] = deque(maxlen=100)

    def message(self, text: str, options: dict[str, str], *, now: float,
                reminder_minutes: int, min_lines: int) -> str:
        command = text.strip().lower()
        if command in HELP_COMMANDS:
            if now - self.last_help < 8:
                return ""
            self.last_help = now
            self.last_reminder = now
            self.chat_lines.clear()
            if command == "!hikari":
                return HELP_TEXT
            return format_vote_options(options)

        if not options or not reminder_minutes or text.lstrip().startswith("!"):
            return ""
        if self.last_reminder is None:
            self.last_reminder = now
        self.chat_lines.append(now)
        while self.chat_lines and now - self.chat_lines[0] > 300:
            self.chat_lines.popleft()
        if now - self.last_reminder < reminder_minutes * 60 or len(self.chat_lines) < min_lines:
            return ""
        self.last_reminder = now
        self.chat_lines.clear()
        return REMINDER_TEXT
