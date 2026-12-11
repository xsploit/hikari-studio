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
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.memory_store import PromptContext  # noqa: E402
import server  # noqa: E402
from test_voice_admission import AppCase, mention, wait_for  # noqa: E402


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



class LeavingStreamTests(ModeCase):
    """Leaving stream mode silences an on-air reply to the host wherever it is: still being written, held in
    synthesis, streaming its first phrase, or already playing. Private speech is never touched by it."""

    def cohost_audio(self) -> list:
        return ([s for s in self.rt.speeches() if s[0] == "cohost"]
                + [m for m in self.obs_speech() if m.get("source") == "cohost"])

    async def test_a_reply_held_in_synthesis_never_starts_after_the_switch(self):
        for target in ("personal", "auto"):
            with self.subTest(target=target):
                await self.set_mode("stream")
                gate = asyncio.Event()
                self.ai.hold_synth = {"Co-host reply": gate}
                self.ai.synth.clear()
                pending = asyncio.ensure_future(self.client.post("/api/chat", json={"message": "co-host here"}))
                self.assertTrue(await wait_for(lambda: "Co-host reply here." in self.ai.synth))
                await self.set_mode(target)
                gate.set()
                data = await (await pending).json()
                self.assertTrue(data.get("interrupted"), data)
                self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None))
                await asyncio.sleep(0.3)
                self.assertEqual(self.cohost_audio(), [])
                self.assertEqual(self.rt.onair_lines, [])

    async def test_a_streamed_reply_before_its_first_phrase_never_starts_after_the_switch(self):
        await self.set_mode("stream")
        self.ai.public_voice_inline = True
        gate, held = asyncio.Event(), asyncio.Event()

        async def hook(stage):
            if stage == "before_gate_0":
                held.set()
                await gate.wait()
        self.ai.stream_hooks["cohost"] = hook
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={"message": "co-host here"}))
        self.assertTrue(await wait_for(held.is_set))
        await self.set_mode("personal")
        gate.set()
        data = await (await pending).json()
        self.assertTrue(data.get("interrupted"), data)
        await asyncio.sleep(0.3)
        self.assertEqual(self.cohost_audio(), [])
        self.assertEqual(self.rt.onair_lines, [])

    async def test_a_reply_already_playing_stops_at_the_switch(self):
        await self.set_mode("stream")

        async def long_synth(text, emotion=None, **_kw):
            from test_voice_admission import write_wav
            return write_wav(self.ai.tmp / "long_cohost.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        data = await (await self.client.post("/api/chat", json={"message": "tell the stream a story"})).json()
        self.assertTrue(data["ok"])
        self.assertTrue(self.rt.lipsync.is_speaking())
        await self.set_mode("personal")
        self.assertFalse(self.rt.lipsync.is_speaking())
        self.assertTrue([m for m in self.rt.obs.got if m.get("type") == "interrupt"])     # OBS stops its audio too

    async def test_a_queued_on_air_segment_never_plays_after_the_switch(self):
        import threading
        from test_voice_admission import write_wav
        await self.set_mode("stream")
        wav = write_wav(self.ai.tmp / "queued_on_air.wav")
        self.rt.lipsync.hold[wav.name] = threading.Event()
        player = self.rt.new_segment_player(source="cohost")
        player.push_wav(wav, "A queued on-air line.")
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in self.rt.lipsync.loading))
        await self.set_mode("personal")
        self.rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: player.task.done()))
        await asyncio.sleep(0.2)
        self.assertEqual(self.cohost_audio(), [])

    async def test_mode_switches_never_touch_a_private_reply(self):
        await self.set_mode("auto")

        async def long_synth(text, emotion=None, **_kw):
            from test_voice_admission import write_wav
            return write_wav(self.ai.tmp / "long_private.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        data = await (await self.client.post("/api/chat", json={"message": "just us"})).json()
        self.assertTrue(data["ok"])
        for target in ("stream", "personal", "auto"):
            await self.set_mode(target)
            self.assertTrue(self.rt.lipsync.is_speaking(), target)
        self.assertEqual([m for m in self.rt.studio.got if m.get("type") == "interrupt"], [])


class PersonalDropsViewerMentionsTests(ModeCase):
    """A switch to Personal removes what the public lanes had: a mention already in flight (in its review, or held
    in synthesis) is never re-queued, so it does not play when the Studio returns to Auto."""

    def viewer_generations(self) -> int:
        return len([g for g in self.ai.generations if g[0] == "twitch"])

    async def back_to_auto_and_settle(self) -> None:
        await self.set_mode("auto")
        await asyncio.sleep(2.5)                          # longer than every requeue backoff (<= 2 s)

    async def test_a_mention_held_in_synthesis_is_not_requeued(self):
        await self.set_mode("auto")
        gate = asyncio.Event()
        self.ai.hold_synth = {"Viewer reply": gate}
        await self.callback(mention("are you there?", 21))
        self.assertTrue(await wait_for(lambda: "Viewer reply here." in self.ai.synth))
        await self.set_mode("personal")
        gate.set()
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None))
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await self.back_to_auto_and_settle()
        self.assertEqual(self.viewer_generations(), 1)
        self.assertNotIn(("twitch", "Viewer reply here."), self.rt.speeches())
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await self.callback(mention("back again?", 23))       # control: a new mention in Auto is answered
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in self.rt.speeches()))

    async def test_a_mention_in_its_review_is_not_requeued(self):
        await self.set_mode("auto")
        self.ai.review_delay = 0.6
        await self.callback(mention("are you there?", 22))
        self.assertTrue(await wait_for(lambda: self.ai.gateway.complete.await_count >= 1))
        await self.set_mode("personal")
        self.ai.review_delay = 0.0
        await asyncio.sleep(0.8)
        await self.back_to_auto_and_settle()
        self.assertEqual(self.viewer_generations(), 0)
        self.assertEqual(self.rt.speeches(), [])
        self.assertFalse(self.rt.twitch_replies.has_pending())


class FishCallStaysPrivateTests(ModeCase):
    """Decision for now: a Fish call (Live 3 / Drama 3) is private in every mode. Started in Stream mode, it still
    gets the private call prompt - never the on-air co-host prompt or the on-air ledger - and nothing of it is
    voiced to OBS or recorded on air."""

    async def test_a_call_started_in_stream_mode_gets_the_private_prompt(self):
        await self.set_mode("stream")
        personas: list[str] = []

        async def start_session(*, mode, persona, override_persona):
            personas.append(persona)
            return {"ok": True, "sessionId": "call-1"}
        self.rt.fish_duplex = SimpleNamespace(start_session=start_session, set_persona=lambda _p: None,
                                              persona_synced=True, end_session=AsyncMock())
        self.rt.memory.continuity_recap = AsyncMock(return_value="")
        self.rt.decisions.note_activity = lambda: None
        self.rt.ai.history = [{"role": "user", "content": "earlier private chat"}]
        recalls: list[str] = []

        async def prompt_context(query, **_k):
            recalls.append(query)
            return PromptContext(pinned="PRIVATE-RECALL: only for the host")
        self.rt.prompt_context = prompt_context
        self.rt.onair_block = lambda skip=(), kinds=None: "ON-AIR-LEDGER: what she said on stream"
        resp = await self.client.post("/api/fish/session", json={"mode": "live-3"})
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual(len(personas), 1)
        self.assertIn("PRIVATE-RECALL: only for the host", personas[0])     # the private call prompt
        self.assertEqual(recalls, ["earlier private chat"])
        self.assertNotIn(server.COHOST_ON_AIR_INSTRUCTION, personas[0])
        self.assertNotIn("ON-AIR-LEDGER", personas[0])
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
        """Second layer: leaving stream mode barges the on-air turn (LeavingStreamTests). Even if that barge missed
        it, what she saw after the stream ended never reaches the on-air prompt."""
        self.rt.voice.stop_on_air_host = AsyncMock()      # the barge "misses": only the look check is left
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
        the Studio leaves stream mode: no pixels and no vision-model override reach the on-air generation (second
        layer, with the barge stubbed out as above)."""
        self.rt.voice.stop_on_air_host = AsyncMock()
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

    async def test_leaving_stream_mid_look_barges_the_on_air_turn(self):
        await self.set_mode("stream")
        self.descriptions = ["PRIVATE-SCREEN: looked at as the stream ended"]
        self.describe_gate = asyncio.Event()
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={
            "message": "look at this", "includeScreen": True, "imageDataUrl": frame(90)}))
        self.assertTrue(await wait_for(self.describing.is_set))
        await self.set_mode("personal")
        self.describe_gate.set()
        data = await (await pending).json()
        self.assertTrue(data.get("interrupted"), data)
        self.assertEqual(self.seen, [])
        self.assertEqual(self.obs_speech(), [])

    async def test_an_explicit_look_on_air_is_used_on_air(self):
        await self.set_mode("stream")
        self.descriptions = ["STREAM-SCREEN: the scoreboard"]
        await self.host_turn("look at this", includeScreen=True, imageDataUrl=frame(90))
        self.assertEqual(self.seen, [("cohost", "STREAM-SCREEN: the scoreboard")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
