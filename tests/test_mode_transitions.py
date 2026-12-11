"""Studio mode transitions: a mode switch landing at any point of a host or viewer turn.

The mode is the dangerous seam: a turn admitted under one mode must finish under that mode's rules, and a switch
to Personal must silence everything public right away. Same in-process fixture as test_voice_admission (real
build_app lanes and StudioRuntime speech methods; fake LLM, Fish and Twitch; no network).

    py -3.13 -B tests/test_mode_transitions.py
"""
from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
import sys
from typing import Any
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402
from test_voice_admission import AppCase, wait_for  # noqa: E402


def frame(shade: int) -> str:
    """A small real PNG data URL (the Watch tick hashes the frame it is given)."""
    from PIL import Image
    im = Image.new("RGB", (64, 36), (shade, shade, shade))
    for x in range(0, 64, 8):
        for y in range(36):
            im.putpixel((x, y), (255 - shade, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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



class ScreenVisionModeTests(ModeCase):
    """A Screen Vision observation carries the mode it was captured in: a view captured while the host was private
    never reaches an on-air prompt, the on-air voice or the ledger."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.rt.config.data["vision"] = {"enabled": True, "source": "browser"}
        self.descriptions: list[str] = []
        self.describe_gate: asyncio.Event | None = None
        self.describing = asyncio.Event()

        async def describe(_data_url, _prompt, **_kw):
            self.describing.set()
            if self.describe_gate is not None:
                await self.describe_gate.wait()
            return self.descriptions.pop(0), "vision-model"
        self._describe = patch.object(server, "describe_screen", side_effect=describe)
        self.describe = self._describe.start()
        self.seen: list[tuple[str, Any]] = []         # (lane, screen_observation) per generation
        self.pixels: list[tuple[str, Any, Any]] = []  # (lane, image_data_url, model_override) per generation
        orig_generate, orig_stream = self.ai.generate_reply, self.ai.generate_reply_with_voice

        async def generate(text, context, **kw):
            lane = "cohost" if self.ai.is_cohost(context) else ("twitch" if kw.get("reply_guard") else "chat")
            self.seen.append((lane, kw.get("screen_observation")))
            self.pixels.append((lane, kw.get("image_data_url"), kw.get("model_override")))
            return await orig_generate(text, context, **kw)

        async def streamed(text, ctx, **kw):
            lane = "cohost" if self.ai.is_cohost(ctx) else kw.get("lane", "chat")
            self.seen.append((lane, kw.get("screen_observation")))
            return await orig_stream(text, ctx, **kw)
        self.ai.generate_reply, self.ai.generate_reply_with_voice = generate, streamed

    async def asyncTearDown(self) -> None:
        if self.describe_gate is not None:
            self.describe_gate.set()
        self._describe.stop()
        await super().asyncTearDown()

    async def tick(self, shade: int) -> dict:
        resp = await self.client.post("/api/vision/observe", json={"source": "browser", "imageDataUrl": frame(shade)})
        data = await resp.json()
        self.assertEqual(resp.status, 200, data)
        return data

    async def host_turn(self, message: str, **extra: Any) -> dict:
        data = await (await self.client.post("/api/chat", json={"message": message, **extra})).json()
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None and self.rt._segment_player is None))
        return data

    def on_air_text(self) -> str:
        return repr(self.obs_speech()) + repr(self.rt.onair_lines)

    async def test_a_personal_watch_view_never_reaches_an_on_air_prompt(self):
        await self.set_mode("personal")
        self.descriptions = ["PRIVATE-SCREEN: the host's bank statement"]
        self.assertFalse((await self.tick(40))["skipped"])
        await self.set_mode("stream")
        data = await self.host_turn("what's on screen?")
        self.assertEqual(data["reply"], "Co-host reply here.")
        self.assertEqual(self.seen, [("cohost", None)])
        self.assertNotIn("PRIVATE-SCREEN", self.on_air_text())
        await self.set_mode("auto")                      # control: a private turn still uses the private view
        await self.host_turn("and now?")
        self.assertEqual(self.seen[-1], ("chat", "PRIVATE-SCREEN: the host's bank statement"))

    async def test_a_stream_tick_redescribes_the_same_frame_instead_of_reusing_a_personal_view(self):
        await self.set_mode("personal")
        self.descriptions = ["PRIVATE-SCREEN: a private chat window", "STREAM-SCREEN: the game on screen"]
        await self.tick(40)
        await self.set_mode("stream")
        data = await self.tick(40)                        # the very same frame, now on air
        self.assertFalse(data["skipped"])
        self.assertEqual(data["description"], "STREAM-SCREEN: the game on screen")
        self.assertEqual(self.describe.call_count, 2)
        await self.host_turn("what's on screen?")
        self.assertEqual(self.seen, [("cohost", "STREAM-SCREEN: the game on screen")])
        self.assertTrue(await self.tick(40))              # on air again: an on-air view may be reused
        self.assertEqual(self.describe.call_count, 2)

    async def test_a_watch_view_described_across_a_switch_is_not_on_air(self):
        """Sent in one mode, cached in the other: either way the view counts as private."""
        for shade, (sent_in, cached_in) in ((40, ("stream", "personal")), (200, ("personal", "stream"))):
            with self.subTest(sent_in=sent_in, cached_in=cached_in):
                self.seen.clear()
                self.describing.clear()
                await self.set_mode(sent_in)
                self.descriptions = ["PRIVATE-SCREEN: described across the switch"]
                self.describe_gate = asyncio.Event()
                pending = asyncio.ensure_future(self.tick(shade))
                self.assertTrue(await wait_for(self.describing.is_set))
                await self.set_mode(cached_in)
                self.describe_gate.set()
                self.assertFalse((await pending)["skipped"])
                self.describe_gate = None
                await self.set_mode("stream")
                await self.host_turn("what's on screen?")
                self.assertEqual(self.seen, [("cohost", None)])
                self.assertNotIn("PRIVATE-SCREEN", self.on_air_text())

    async def test_an_explicit_look_whose_mode_ends_mid_look_never_reaches_a_public_prompt(self):
        await self.set_mode("stream")
        self.descriptions = ["PRIVATE-SCREEN: looked at as the stream ended"]
        self.describe_gate = asyncio.Event()
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={
            "message": "look at this", "includeScreen": True, "imageDataUrl": frame(90)}))
        self.assertTrue(await wait_for(self.describing.is_set))
        await self.set_mode("personal")
        self.describe_gate.set()
        await pending
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None))
        for lane, obs in self.seen:
            if lane in ("cohost", "twitch"):
                self.assertNotIn("PRIVATE-SCREEN", str(obs))
        self.assertNotIn("PRIVATE-SCREEN", self.on_air_text())

    async def test_a_direct_look_whose_mode_ends_mid_turn_never_sends_pixels_on_air(self):
        """Vision "direct": the frame itself goes to the model. Held at the live-context capture (after the look),
        the Studio leaves stream mode: no pixels and no vision-model override reach the on-air generation."""
        self.rt.config.data["vision"]["mode"] = "direct"
        await self.set_mode("stream")
        gate, held = asyncio.Event(), asyncio.Event()

        async def live_context(_rt, _data):
            held.set()
            await gate.wait()
            return ""
        self.rt.hooks.register("held_game", "on_prompt_context", live_context)
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={
            "message": "look at this", "includeScreen": True, "imageDataUrl": frame(90)}))
        self.assertTrue(await wait_for(held.is_set))
        await self.set_mode("personal")
        gate.set()
        await pending
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None))
        self.assertEqual(self.pixels, [("cohost", None, None)])
        self.assertEqual(self.describe.call_count, 0)

    async def test_an_explicit_look_on_air_is_used_on_air(self):
        await self.set_mode("stream")
        self.descriptions = ["STREAM-SCREEN: the scoreboard"]
        await self.host_turn("look at this", includeScreen=True, imageDataUrl=frame(90))
        self.assertEqual(self.seen, [("cohost", "STREAM-SCREEN: the scoreboard")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
