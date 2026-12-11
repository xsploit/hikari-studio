"""Studio mode transitions: a mode switch landing at any point of a host or viewer turn.

The mode is the dangerous seam: a turn admitted under one mode must finish under that mode's rules, and a switch
to Personal must silence everything public right away. Same in-process fixture as test_voice_admission (real
build_app lanes and StudioRuntime speech methods; fake LLM, Fish and Twitch; no network).

    py -3.13 -B tests/test_mode_transitions.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from test_voice_admission import AppCase, wait_for  # noqa: E402


class ModeCase(AppCase):
    async def set_mode(self, mode: str) -> None:
        resp = await self.client.post("/api/config", json={"studio": {"mode": mode}, "save": False})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.rt.config.data["studio"]["mode"], mode)

    def obs_speech(self) -> list[dict]:
        return [m for m in self.rt.obs.got if m.get("type") in ("speech", "pcm_start")]


class AdmittedModeTests(ModeCase):
    async def test_a_personal_request_stays_private_when_stream_starts_mid_turn(self):
        """Admitted in Personal, held at ensure_memory(), the Studio switches to Stream: the request still finishes
        as the private turn it was admitted as - private prompt, Studio-only voice, nothing on air."""
        await self.set_mode("personal")
        gate, entered = asyncio.Event(), asyncio.Event()

        async def ensure_memory():
            entered.set()
            await gate.wait()
        self.rt.ensure_memory = ensure_memory
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={"message": "a private request"}))
        self.assertTrue(await wait_for(entered.is_set))
        await self.set_mode("stream")
        gate.set()
        data = await (await pending).json()
        self.assertTrue(data["ok"], data)
        self.assertEqual(data["reply"], "Host reply here.")
        self.assertEqual([lane for lane, _ in self.ai.generations], ["chat"])
        self.assertEqual(self.rt.speeches(), [("", "Host reply here.")])
        self.assertEqual(self.obs_speech(), [])
        self.assertEqual(self.rt.onair_lines, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
