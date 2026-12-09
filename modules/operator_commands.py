"""Opt-in Twitch chat commands that let the broadcaster flip a few per-session Studio switches.

Commands (whole message, case-insensitive, nothing else on the line):
    !hikari status
    !hikari narrator on|off|auto|status        alias  !narrator on|off|auto|status
    !hikari replies  on|off|status             alias  !replies  on|off|status
Bare `!hikari` stays the viewer help command (modules/game_viewer_votes.py) and is never an operator command.

Rules
  * Off unless `ai.twitchOperatorCommands` is literally true.
  * Broadcaster authority comes only from Twitch-set IRC data: numeric `user-id` equal to `room-id` AND the
    authenticated IRC sender login equal to the configured channel. Other operators must be listed by login in
    `ai.twitchOperatorUsers` and still carry Twitch-set numeric ids for this room. Display names, badges and
    message text never decide a role. Optional `ai.twitchOperatorBroadcasterId` pins the room id.
  * A message from anyone else is NOT a command: it goes on through the normal chat path exactly as before.
  * An operator's command is consumed: it never reaches the chat context window, the Decider hint hook, viewer
    votes or the reply queue. Only fixed enum values ("on", "off", "auto") are applied; raw text never reaches a
    shell, RCON, a model or a log line.
  * Every switch is per session and in memory: nothing is written to settings.json.
  * Feedback is local only (log line + /api/twitch/status). Nothing is posted to Twitch chat.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any

from modules.twitch_chat import normalize_channel

_DIGITS = re.compile(r"[0-9]{1,20}", re.ASCII)
_WORD = re.compile(r"[a-z]{1,16}", re.ASCII)

FEATURE_ACTIONS: dict[str, tuple[str, ...]] = {
    "narrator": ("on", "off", "auto", "status"),
    "replies": ("on", "off", "status"),
}
PREFIX = "!hikari"
ALIASES = {"!narrator": "narrator", "!replies": "replies"}
MAX_OPERATOR_USERS = 20

DEFAULT_OPERATOR_CFG: dict[str, Any] = {
    "twitchOperatorCommands": False,      # opt-in
    "twitchOperatorAliases": True,        # !narrator / !replies
    "twitchOperatorBroadcasterId": "",    # optional pin: the channel's numeric Twitch user id
    "twitchOperatorUsers": [],            # extra operator logins (exact Twitch usernames)
}


@dataclass(frozen=True, slots=True)
class OperatorCommand:
    feature: str          # "status" | "narrator" | "replies" | "invalid"
    action: str           # "status" | "on" | "off" | "auto" | "invalid"


def parse_command(text: str, *, aliases: bool = True) -> OperatorCommand | None:
    """The command a message spells, an `invalid` command for a malformed `!hikari ...`/alias line, or None when
    the message is not an operator command at all (normal chat, including the bare `!hikari` help command)."""
    if not isinstance(text, str):
        return None
    parts = text.strip().lower().split()
    if not parts:
        return None
    head, args = parts[0], parts[1:]
    if head == PREFIX:
        if not args:
            return None
        feature, args = args[0], args[1:]
    elif aliases and head in ALIASES:
        feature = ALIASES[head]
    else:
        return None
    if feature == "status" and not args:
        return OperatorCommand("status", "status")
    allowed = FEATURE_ACTIONS.get(feature)
    if allowed is None or len(args) > 1:
        return OperatorCommand("invalid", "invalid")
    action = args[0] if args else "status"
    if not _WORD.fullmatch(action) or action not in allowed:
        return OperatorCommand("invalid", "invalid")
    return OperatorCommand(feature, action)


def sanitize_operator_cfg(cfg: dict | None) -> tuple[dict[str, Any], str]:
    """Effective operator settings from the `ai` config and a config error ("" when fine). Fails closed: a
    malformed value never enables commands or widens who may use them."""
    cfg = cfg if isinstance(cfg, dict) else {}
    out = {**DEFAULT_OPERATOR_CFG, "twitchOperatorUsers": []}
    error = ""
    for key in ("twitchOperatorCommands", "twitchOperatorAliases"):
        if key in cfg:
            if isinstance(cfg[key], bool):
                out[key] = cfg[key]
            else:
                error = error or f"{key} must be true or false"
                if key == "twitchOperatorCommands":
                    out[key] = False
    users = cfg.get("twitchOperatorUsers", [])
    names = [normalize_channel(u) for u in users] if isinstance(users, list) else None
    if names is None or len(names) > MAX_OPERATOR_USERS or not all(names):
        error = error or f"twitchOperatorUsers must be a list of up to {MAX_OPERATOR_USERS} Twitch usernames"
    else:
        out["twitchOperatorUsers"] = sorted(set(names))
    pin = cfg.get("twitchOperatorBroadcasterId", "")
    if pin in ("", None):
        out["twitchOperatorBroadcasterId"] = ""
    elif isinstance(pin, str) and _DIGITS.fullmatch(pin.strip()):
        out["twitchOperatorBroadcasterId"] = pin.strip()
    else:
        out["twitchOperatorCommands"] = False
        error = "twitchOperatorBroadcasterId must be the channel's numeric Twitch user id"
    return out, error


def operator_role(message: Any, channel: str, cfg: dict[str, Any]) -> str | None:
    """'broadcaster', 'operator' or None, from Twitch-set IRC data of a message already parsed for `channel`."""
    if not channel or getattr(message, "channel", None) != channel:
        return None
    login = getattr(message, "login", "")
    user_id = str(getattr(message, "user_id", "") or "")
    room_id = str(getattr(message, "room_id", "") or "")
    source_room = str(getattr(message, "source_room_id", "") or "")
    if not _DIGITS.fullmatch(user_id) or not _DIGITS.fullmatch(room_id):
        return None
    if source_room and source_room != room_id:          # Shared Chat copy from another channel
        return None
    pin = cfg.get("twitchOperatorBroadcasterId") or ""
    if pin and room_id != pin:
        return None
    if user_id == room_id:
        return "broadcaster" if login == channel else None
    if login != channel and login in (cfg.get("twitchOperatorUsers") or ()):
        return "operator"
    return None


@dataclass
class OperatorSession:
    """Per-session switches owned by the Studio process. Never persisted."""
    replies_enabled: bool = True
    applied: int = 0
    rejected_invalid: int = 0
    last: dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.replies_enabled = True
        self.last = {}

    def note(self, role: str, command: OperatorCommand, result: str) -> None:
        self.last = {"role": role, "feature": command.feature, "action": command.action,
                     "result": result, "at": round(time.time(), 1)}

    def status(self) -> dict[str, Any]:
        return {"repliesEnabled": self.replies_enabled, "applied": self.applied,
                "rejectedInvalid": self.rejected_invalid, "last": dict(self.last)}
