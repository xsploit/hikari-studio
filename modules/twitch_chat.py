"""Twitch IRC for one channel, with optional writes and Helix viewer counts."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import re
import time
from typing import Awaitable, Callable

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from modules import http_pool, server_keys


IRC_URL = "wss://irc-ws.chat.twitch.tv:443"
VALIDATE_URL = "https://id.twitch.tv/oauth2/validate"
STREAMS_URL = "https://api.twitch.tv/helix/streams"
VIEWER_POLL_SECONDS = 60
VALIDATE_SECONDS = 55 * 60
_CHANNEL = re.compile(r"[a-z0-9_]{1,25}", re.ASCII)
_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,512}", re.ASCII)


def normalize_channel(value: object) -> str:
    if not isinstance(value, str):
        return ""
    channel = value.strip().lower().removeprefix("#").removeprefix("@")
    return channel if _CHANNEL.fullmatch(channel) else ""


@dataclass(frozen=True, slots=True)
class TwitchMessage:
    id: str
    login: str
    text: str
    channel: str
    mention: bool
    viewer_count: int | None
    # Twitch-set IRC tags, used only for operator authority (modules/operator_commands.py).
    user_id: str = ""
    room_id: str = ""
    source_room_id: str = ""


@dataclass(frozen=True, slots=True)
class TwitchClearEvent:
    channel: str
    msg_id: str = ""
    login: str = ""
    full_clear: bool = False


class _AuthenticationError(RuntimeError):
    pass


def _irc_line(line: str) -> tuple[dict[str, str], str, str, list[str], str]:
    tags: dict[str, str] = {}
    if line.startswith("@"):
        raw, _, line = line.partition(" ")
        tags = dict(tag.partition("=")[::2] for tag in raw[1:].split(";"))
    prefix = ""
    if line.startswith(":"):
        prefix, _, line = line[1:].partition(" ")
    head, _, trailing = line.partition(" :")
    command, *args = head.split() or [""]
    return tags, prefix.partition("!")[0].lower(), command, args, trailing


def parse_chat_message(line: str, channel: str, viewer_count: int | None = None) -> TwitchMessage | None:
    """Translate one local-channel PRIVMSG, excluding mirrored Shared Chat copies."""
    tags, login, command, args, trailing = _irc_line(line)
    if command != "PRIVMSG" or args != [f"#{channel}"] or not _CHANNEL.fullmatch(login):
        return None
    if tags.get("source-room-id") and tags["source-room-id"] != tags.get("room-id"):
        return None
    # IRC control bytes (including CTCP delimiters) should not reach chat or speech.
    text = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", trailing).split())[:500].strip()
    if not text:
        return None
    mention = bool(re.search(rf"(?<![\w@])@(?:hikari(?:[-_]?chan)?|{re.escape(channel)})(?![\w-])", text, re.IGNORECASE))
    return TwitchMessage(
        tags.get("id", "")[:80], login, text, channel, mention, viewer_count,
        user_id=tags.get("user-id", "")[:20], room_id=tags.get("room-id", "")[:20],
        source_room_id=tags.get("source-room-id", "")[:20],
    )


def parse_clear_event(line: str, channel: str) -> TwitchClearEvent | None:
    """Translate local-channel CLEARMSG (single message) or CLEARCHAT (user timeout/ban or full chat clear)."""
    tags, _sender, command, args, trailing = _irc_line(line)
    if args != [f"#{channel}"]:
        return None
    if command == "CLEARMSG":
        target_id = tags.get("target-msg-id", "").strip()[:80]
        return TwitchClearEvent(channel=channel, msg_id=target_id) if target_id else None
    if command == "CLEARCHAT":
        target_login = trailing.strip().lower()
        if not target_login:
            return TwitchClearEvent(channel=channel, full_clear=True)
        return TwitchClearEvent(channel=channel, login=target_login) if _CHANNEL.fullmatch(target_login) else None
    return None


async def _validate(token: str) -> tuple[str, str, bool]:
    response = await http_pool.client().get(VALIDATE_URL, headers={"Authorization": f"OAuth {token}"}, timeout=5.0)
    if response.status_code == 401:
        raise _AuthenticationError("Twitch token is invalid or expired. Update TWITCH_CHAT_TOKEN and reconnect.")
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid Twitch token validation response")
    login = str(data.get("login") or "").lower()
    client_id = str(data.get("client_id") or "")
    scopes = data.get("scopes")
    if not _CHANNEL.fullmatch(login) or not client_id or not isinstance(scopes, list) or "chat:read" not in scopes:
        raise _AuthenticationError("Twitch IRC needs a user access token with the chat:read scope.")
    expected = server_keys.get("TWITCH_CHAT_LOGIN").strip().lower()
    if expected and expected != login:
        raise _AuthenticationError("TWITCH_CHAT_LOGIN does not match the token owner.")
    return login, client_id, "chat:edit" in scopes


async def _get_viewer_count(channel: str, token: str, client_id: str) -> int | None:
    try:
        response = await http_pool.client().get(
            STREAMS_URL, params={"user_login": channel},
            headers={"Authorization": f"Bearer {token}", "Client-Id": client_id}, timeout=5.0,
        )
        if response.status_code == 401:
            await _validate(token)
        response.raise_for_status()
        stream = next(iter(response.json().get("data", ())), None)
        count = stream.get("viewer_count") if isinstance(stream, dict) else None
        return count if type(count) is int and count >= 0 else None
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return None


class TwitchChat:
    """One cancellable IRC reader. The callback should enqueue quickly without waiting for speech."""

    def __init__(self, on_message: Callable[[TwitchMessage], Awaitable[None]],
                 on_clear: Callable[[TwitchClearEvent], Awaitable[None]] | None = None) -> None:
        self._on_message = on_message
        self._on_clear = on_clear
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._channel = ""
        self._state = "disabled"
        self._viewers: int | None = None
        self._viewers_at: float = 0.0
        self._error = ""
        self._writer = None
        self._can_write = False
        self._write_error = ""
        self._chat_login = ""
        self._sent: OrderedDict[str, float] = OrderedDict()

    def _set_viewers(self, count: int | None) -> None:
        self._viewers = count if type(count) is int and count >= 0 else None
        self._viewers_at = time.monotonic() if self._viewers is not None else 0.0

    def status(self) -> dict[str, str | int | float | None]:
        age = round(max(0.0, time.monotonic() - self._viewers_at), 1) if self._viewers is not None and self._viewers_at > 0 else None
        return {"channel": self._channel, "state": self._state, "viewerCount": self._viewers,
                "viewerCountAgeSec": age, "error": self._error, "canWrite": self.can_write(),
                "writeError": self._write_error}

    def can_write(self) -> bool:
        return self._can_write and self._writer is not None

    async def send_chat(self, message: str, *, channel: str) -> bool:
        if channel != self._channel or not self.can_write():
            return False
        # IRC framing accepts one line and a bounded UTF-8 payload.
        line = re.sub(r"[\x00-\x1f\x7f]", " ", message).strip()
        if not line or len(line.encode("utf-8")) > 450:
            return False
        try:
            await asyncio.wait_for(self._writer.send(f"PRIVMSG #{channel} :{line}\r\n"), timeout=0.75)
        except (WebSocketException, OSError, TimeoutError):
            return False
        self._sent[line] = time.monotonic()
        self._sent.move_to_end(line)
        if len(self._sent) > 16:
            self._sent.popitem(last=False)
        return True

    async def set_channel(self, channel: str) -> None:
        normalized = normalize_channel(channel)
        if channel.strip() and not normalized:
            raise ValueError("Enter a Twitch channel name.")
        async with self._lock:
            if normalized == self._channel and self._task is not None and not self._task.done():
                return
            if self._task is not None:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
            self._channel = normalized
            self._seen.clear()
            self._sent.clear()
            self._write_error = ""
            self._set_viewers(None)
            self._error = ""
            self._state = "connecting" if normalized else "disabled"
            if normalized:
                self._task = asyncio.create_task(self._run(normalized))

    async def close(self) -> None:
        await self.set_channel("")

    async def _run(self, channel: str) -> None:
        token = server_keys.get("TWITCH_CHAT_TOKEN").strip().removeprefix("oauth:")
        if not _TOKEN.fullmatch(token):
            self._state = "error"
            self._error = "Set TWITCH_CHAT_TOKEN to a Twitch user token with the chat:read scope."
            return
        delay = 1
        while True:
            started = time.monotonic()
            try:
                await self._listen(channel, token)
            except _AuthenticationError as exc:
                self._state, self._error = "error", str(exc)
                self._set_viewers(None)
                return
            except (httpx.HTTPError, OSError, WebSocketException, TimeoutError, ValueError):
                pass
            finally:
                self._writer = None
                self._can_write = False
            self._state, self._error = "reconnecting", "Twitch disconnected. Reconnecting…"
            self._set_viewers(None)
            if time.monotonic() - started > 30:
                delay = 1
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)

    async def _listen(self, channel: str, token: str) -> None:
        login, client_id, can_write = await _validate(token)
        self._chat_login = login
        self._can_write = can_write
        self._write_error = "" if can_write else "Twitch IRC chat replies require the chat:edit scope."
        async with connect(IRC_URL, proxy=None, open_timeout=8, close_timeout=2,
                           max_size=65536, max_queue=8) as ws:
            await ws.send("CAP REQ :twitch.tv/tags twitch.tv/commands\r\n")
            await ws.send(f"PASS oauth:{token}\r\n")
            await ws.send(f"NICK {login}\r\n")
            await ws.send(f"JOIN #{channel}\r\n")
            joined = False
            join_deadline = time.monotonic() + 12
            validate_at = time.monotonic() + VALIDATE_SECONDS
            viewers_at = 0.0
            while True:
                now = time.monotonic()
                if not joined and now >= join_deadline:
                    raise _AuthenticationError("Twitch did not confirm this channel. Check the channel name.")
                if now >= validate_at:
                    _, client_id, self._can_write = await _validate(token)
                    self._write_error = "" if self._can_write else "Twitch IRC chat replies require the chat:edit scope."
                    validate_at = time.monotonic() + VALIDATE_SECONDS
                if joined and now >= viewers_at:
                    self._set_viewers(await _get_viewer_count(channel, token, client_id))
                    viewers_at = time.monotonic() + VIEWER_POLL_SECONDS
                wake = min(validate_at, viewers_at) if joined else join_deadline
                try:
                    frame = await asyncio.wait_for(ws.recv(), timeout=max(0.01, wake - time.monotonic()))
                except TimeoutError:
                    continue
                if not isinstance(frame, str):
                    continue
                for line in frame.split("\r\n"):
                    tags, sender, command, args, trailing = _irc_line(line)
                    if command == "PING":
                        payload = f":{trailing}" if trailing else " ".join(args)
                        await ws.send(f"PONG {payload}\r\n")
                    elif command == "RECONNECT":
                        return
                    elif command == "NOTICE":
                        if tags.get("msg-id") in {"no_permission", "msg_requires_verified_phone_number",
                                                  "msg_verified_email"}:
                            self._write_error = "Twitch declined this account's chat message."
                        if tags.get("msg-id") in {"msg_channel_suspended", "msg_banned", "msg_channel_blocked"}:
                            raise _AuthenticationError("Twitch refused access to this channel.")
                        if trailing.lower() in {"login authentication failed", "improperly formatted auth"}:
                            raise _AuthenticationError("Twitch rejected the IRC login.")
                    elif command in {"JOIN", "ROOMSTATE"} and args == [f"#{channel}"]:
                        if not joined and (command == "ROOMSTATE" or sender == login):
                            self._state, self._error, joined = "connected", "", True
                            self._writer = ws
                            self._set_viewers(await _get_viewer_count(channel, token, client_id))
                            viewers_at = time.monotonic() + VIEWER_POLL_SECONDS
                    elif joined and command == "PRIVMSG":
                        message = parse_chat_message(line, channel, self._viewers)
                        if message is None or message.id in self._seen:
                            continue
                        if (message.login == self._chat_login and message.text in self._sent
                                and time.monotonic() - self._sent[message.text] <= 15):
                            continue
                        if message.id:
                            self._seen[message.id] = None
                            if len(self._seen) > 1024:
                                self._seen.popitem(last=False)
                        await self._on_message(message)
                    elif joined and command in {"CLEARMSG", "CLEARCHAT"} and self._on_clear is not None:
                        clear_evt = parse_clear_event(line, channel)
                        if clear_evt is not None:
                            await self._on_clear(clear_evt)
