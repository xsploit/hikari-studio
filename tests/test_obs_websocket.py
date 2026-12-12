"""The shared obs-websocket probe (modules/obs_websocket.py) against a fake OBS: it never connects to a real one.

    py -3.13 -B tests/test_obs_websocket.py
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import etlegacy_game, obs_websocket  # noqa: E402


class FakeObs:
    """An identified obs-websocket session that answers GetStreamStatus with `status`."""

    def __init__(self, status: dict | None) -> None:
        self.status = status
        self.sent: list[dict] = []
        self.replies: list[str] = []

    async def send(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        d = msg["d"]
        reply = {"requestType": d["requestType"], "requestId": d["requestId"],
                 "requestStatus": {"result": self.status is not None, "code": 100 if self.status is not None else 600}}
        if self.status is not None:
            reply["responseData"] = self.status
        self.replies.append(json.dumps({"op": 7, "d": reply}))

    async def recv(self) -> str:
        return self.replies.pop(0)

    async def __aenter__(self) -> "FakeObs":
        return self

    async def __aexit__(self, *_exc) -> None:
        return None


def obs(status: dict | None = None, *, connect_error: Exception | None = None, refused: bool = False):
    async def connect(*_a, **_k):
        if connect_error is not None:
            raise connect_error
        return None if refused else FakeObs(status)
    return patch.object(obs_websocket, "obs_connect", connect)


def stream(active: bool, reconnecting: bool = False) -> dict:
    return {"outputActive": active, "outputReconnecting": reconnecting, "outputTimecode": "00:00:01.000"}


class StreamProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_and_reconnecting_are_on_and_a_stop_is_off(self):
        for status, on in ((stream(True), True), (stream(True, reconnecting=True), True),
                           (stream(False, reconnecting=True), True), (stream(False), False)):
            with self.subTest(status=status), obs(status):
                self.assertIs(await obs_websocket.obs_stream_on(), on)

    async def test_no_clear_answer_is_unknown_never_a_stop(self):
        cases = {"no OBS": obs(connect_error=ConnectionRefusedError()), "auth refused": obs(refused=True),
                 "failed request": obs(None), "reply without the status": obs({"outputTimecode": "x"})}
        for name, fake in cases.items():
            with self.subTest(name), fake:
                self.assertIsNone(await obs_websocket.obs_stream_on())

    async def test_a_hung_obs_times_out_as_unknown(self):
        async def hang(*_a, **_k):
            await asyncio.sleep(10)
        with patch.object(obs_websocket, "obs_connect", hang):
            self.assertIsNone(await obs_websocket.obs_stream_status(timeout=0.05))

    async def test_the_game_plugin_reuses_it_and_keeps_its_own_rule(self):
        """The narrator's audience check (is the stream heard?) uses the same probe: a reconnecting output is not
        heard there, while for the Studio mode it is still the same broadcast."""
        for status, heard in ((stream(True), True), (stream(True, reconnecting=True), False), (stream(False), False)):
            with self.subTest(status=status), obs(status):
                self.assertIs(await etlegacy_game.obs_output_live(), heard)
        with obs(connect_error=OSError()):
            self.assertIsNone(await etlegacy_game.obs_output_live())
        self.assertFalse(hasattr(etlegacy_game, "_obs_request") or hasattr(etlegacy_game, "_obs_connect"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
