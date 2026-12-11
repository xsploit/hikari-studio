"""Small Neuro SDK fake game client CLI and reusable in-process test harness.

Connects to a Neuro SDK WebSocket server (``NEURO_SDK_WS_URL``, default ``ws://localhost:8000``),
sends ``startup``, ``context``, ``actions/register``, and ``actions/force``, prints the received
``action``, and replies with ``action/result``.

Usage::

    py -3.13 scripts/neuro_sdk_fake_game.py
    py -3.13 scripts/neuro_sdk_fake_game.py --url ws://127.0.0.1:8000 --game "Test Arena"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any

from websockets.asyncio.client import ClientConnection, connect

DEFAULT_WS_URL = "ws://localhost:8000"
DEFAULT_GAME_NAME = "Neuro SDK Fake Game"

SAMPLE_ACTIONS: list[dict[str, Any]] = [
    {
        "name": "choose_move",
        "description": "Choose a move and target in the fake arena.",
        "schema": {
            "type": "object",
            "properties": {
                "move": {"type": "string", "enum": ["attack", "defend", "heal"]},
                "power": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["move"],
        },
    },
    {
        "name": "pass_turn",
        "description": "Skip this turn without acting.",
    },
]


class FakeNeuroGameClient:
    """Reusable async WebSocket client implementing the game (C2S) side of the Neuro SDK."""

    def __init__(self, url: str | None = None, *, game: str = DEFAULT_GAME_NAME) -> None:
        self.url: str = url or os.getenv("NEURO_SDK_WS_URL") or DEFAULT_WS_URL
        self.game: str = game
        self._ws: ClientConnection | None = None
        self.received: list[dict[str, Any]] = []

    async def __aenter__(self) -> "FakeNeuroGameClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        self._ws = await connect(self.url, open_timeout=5, close_timeout=2)

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await ws.close()

    async def send_raw(self, payload: str | bytes) -> None:
        assert self._ws is not None, "Client is not connected"
        await self._ws.send(payload)

    async def send_command(self, command: str, data: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"command": command, "game": self.game}
        if data is not None:
            msg["data"] = data
        await self.send_raw(json.dumps(msg, ensure_ascii=False))

    async def send_startup(self) -> None:
        await self.send_command("startup")

    async def send_context(self, message: str, *, silent: bool = False) -> None:
        await self.send_command("context", {"message": message, "silent": bool(silent)})

    async def register_actions(self, actions: list[dict[str, Any]]) -> None:
        await self.send_command("actions/register", {"actions": actions})

    async def unregister_actions(self, action_names: list[str]) -> None:
        await self.send_command("actions/unregister", {"action_names": action_names})

    async def force_actions(
        self,
        query: str,
        action_names: list[str],
        *,
        state: str | None = None,
        ephemeral_context: bool = False,
        priority: str = "low",
        silent: bool = False,
    ) -> None:
        data: dict[str, Any] = {
            "query": query,
            "action_names": action_names,
            "ephemeral_context": bool(ephemeral_context),
            "priority": priority,
            "silent": bool(silent),
        }
        if state is not None:
            data["state"] = state
        await self.send_command("actions/force", data)

    async def send_action_result(self, action_id: str, *, success: bool = True,
                                 message: str | None = None) -> None:
        data: dict[str, Any] = {"id": action_id, "success": bool(success)}
        if message is not None:
            data["message"] = message
        await self.send_command("action/result", data)

    async def send_speech_started(
        self,
        line_id: str,
        speaker: str,
        *,
        text: str = "",
        reply: str = "maybe",
        expected_duration_ms: int | None = None,
    ) -> None:
        data: dict[str, Any] = {"id": line_id, "speaker": speaker, "reply": reply}
        if text:
            data["text"] = text
        if expected_duration_ms is not None:
            data["expected_duration_ms"] = expected_duration_ms
        await self.send_command("speech/started", data)

    async def send_speech_ended(self, line_id: str) -> None:
        await self.send_command("speech/ended", {"id": line_id})

    async def send_shutdown_ready(self) -> None:
        await self.send_command("shutdown/ready")

    async def recv_message(self, *, timeout: float = 3.0) -> dict[str, Any]:
        assert self._ws is not None, "Client is not connected"
        raw = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
        assert isinstance(raw, str), f"Expected text WebSocket message, got {type(raw).__name__}"
        msg = json.loads(raw)
        self.received.append(msg)
        return msg

    async def recv_action(self, *, timeout: float = 3.0) -> dict[str, Any]:
        """Receive messages until an S2C ``action`` command arrives."""
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError("Timed out waiting for S2C action message")
            msg = await self.recv_message(timeout=remaining)
            if msg.get("command") == "action":
                return msg


async def run_demo_session(
    url: str | None = None,
    *,
    game: str = DEFAULT_GAME_NAME,
    timeout: float = 10.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one complete handshake -> context -> register -> force -> action -> result round-trip."""
    async with FakeNeuroGameClient(url, game=game) as client:
        await client.send_startup()
        ack = await client.recv_message(timeout=timeout)
        if verbose:
            print(f"[fake-game] startup ack: {json.dumps(ack)}", flush=True)

        await client.send_context("A challenger steps into the arena!", silent=False)
        await client.register_actions(SAMPLE_ACTIONS)
        await client.force_actions(
            "It is your turn. Choose a move or pass.",
            ["choose_move", "pass_turn"],
            state="HP: 100/100 | Enemy HP: 80/80",
            priority="medium",
        )
        action_msg = await client.recv_action(timeout=timeout)
        action_data = action_msg.get("data") or {}
        if verbose:
            print(f"[fake-game] received action: {json.dumps(action_msg)}", flush=True)

        await client.send_action_result(
            str(action_data.get("id") or ""),
            success=True,
            message=f"Executed {action_data.get('name')} cleanly!",
        )
        return action_msg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fake Neuro SDK game client for local testing.")
    parser.add_argument("--url", default=os.getenv("NEURO_SDK_WS_URL", DEFAULT_WS_URL),
                        help="Neuro SDK WebSocket server URL (default: NEURO_SDK_WS_URL or ws://localhost:8000)")
    parser.add_argument("--game", default=DEFAULT_GAME_NAME, help="Game display name to report.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Seconds to wait for server action.")
    args = parser.parse_args(argv)
    asyncio.run(run_demo_session(args.url, game=args.game, timeout=args.timeout, verbose=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
