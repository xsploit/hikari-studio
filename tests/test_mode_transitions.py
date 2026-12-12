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
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.decision_engine import Decision  # noqa: E402
from modules.memory_store import PromptContext  # noqa: E402
import server  # noqa: E402
from test_voice_admission import AppCase, Lane, mention, wait_for  # noqa: E402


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
    """The OBS stream stops (Personal): a viewer reply already playing or still queued stops at once. Her private
    speech is never touched by a switch."""

    async def test_a_reply_already_playing_stops_at_the_switch(self):
        from test_voice_admission import write_wav

        async def long_synth(text, emotion=None, **_kw):
            return write_wav(self.ai.tmp / "long_reply.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        await self.callback(mention("tell the stream a story", 24))
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in self.rt.speeches()))
        self.assertTrue(self.rt.lipsync.is_speaking())
        await self.set_mode("personal")
        self.assertFalse(self.rt.lipsync.is_speaking())
        self.assertTrue([m for m in self.rt.obs.got if m.get("type") == "interrupt"])     # OBS stops its audio too

    async def test_a_queued_on_air_segment_never_plays_after_the_switch(self):
        from test_voice_admission import write_wav
        wav = write_wav(self.ai.tmp / "queued_on_air.wav")
        self.rt.lipsync.hold[wav.name] = threading.Event()
        player = self.rt.new_segment_player(prov=self.rt.modes.stamp("twitch"))
        player.push_wav(wav, "A queued on-air line.")
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in self.rt.lipsync.loading))
        await self.set_mode("personal")
        self.rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: player.task.done()))
        await asyncio.sleep(0.2)
        self.assertEqual([s for s in self.rt.speeches() if s[0] == "twitch"], [])
        self.assertEqual(self.obs_speech(), [])

    async def test_mode_switches_never_touch_a_private_reply(self):
        await self.set_mode("personal")

        async def long_synth(text, emotion=None, **_kw):
            from test_voice_admission import write_wav
            return write_wav(self.ai.tmp / "long_private.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        data = await (await self.client.post("/api/chat", json={"message": "just us"})).json()
        self.assertTrue(data["ok"])
        for target in ("stream", "personal", "stream"):              # going live, stopping, going live again
            await self.set_mode(target)
            self.assertTrue(self.rt.lipsync.is_speaking(), target)
        self.assertEqual([m for m in self.rt.studio.got if m.get("type") == "interrupt"], [])


class PersonalDropsViewerMentionsTests(ModeCase):
    """A switch to Personal removes what the public lanes had: a mention already in flight (in its review, or held
    in synthesis) is never re-queued, so it does not play when the Studio returns to Stream."""

    def viewer_generations(self) -> int:
        return len([g for g in self.ai.generations if g[0] == "twitch"])

    async def back_to_stream_and_settle(self) -> None:
        await self.set_mode("stream")
        await asyncio.sleep(2.5)                          # longer than every requeue backoff (<= 2 s)

    async def test_a_mention_held_in_synthesis_is_not_requeued(self):
        await self.set_mode("stream")
        gate = asyncio.Event()
        self.ai.hold_synth = {"Viewer reply": gate}
        await self.callback(mention("are you there?", 21))
        self.assertTrue(await wait_for(lambda: "Viewer reply here." in self.ai.synth))
        await self.set_mode("personal")
        gate.set()
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None))
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await self.back_to_stream_and_settle()
        self.assertEqual(self.viewer_generations(), 1)
        self.assertNotIn(("twitch", "Viewer reply here."), self.rt.speeches())
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await self.callback(mention("back again?", 23))       # control: a new mention in Stream is answered
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in self.rt.speeches()))

    async def test_a_mention_in_its_review_is_not_requeued(self):
        await self.set_mode("stream")
        self.ai.review_delay = 0.6
        await self.callback(mention("are you there?", 22))
        self.assertTrue(await wait_for(lambda: self.ai.gateway.complete.await_count >= 1))
        await self.set_mode("personal")
        self.ai.review_delay = 0.0
        await asyncio.sleep(0.8)
        await self.back_to_stream_and_settle()
        self.assertEqual(self.viewer_generations(), 0)
        self.assertEqual(self.rt.speeches(), [])
        self.assertFalse(self.rt.twitch_replies.has_pending())


def real_ledger(case: AppCase):
    """The real on-air ledger (temp SQLite file) behind the real StudioRuntime.onair_record."""
    from modules.onair_ledger import OnAirLedger
    ledger = OnAirLedger.open(case.ai.tmp / "onair.db")
    case.addCleanup(ledger.close)
    case.rt.onair = ledger
    case.rt.onair_record = server.StudioRuntime.onair_record.__get__(case.rt)
    case.ai.last_route = {}
    return ledger


def ledger_rows(ledger) -> list[tuple[str, str, str]]:
    with ledger._lock:
        return [tuple(r) for r in ledger.c.execute("SELECT channel, kind, text FROM onair_ledger ORDER BY id")]


class ReviewedSeamTests(ModeCase):
    """The seams the fresh review of f4b20a0 reproduced, one test each."""

    async def test_a_message_held_in_the_user_message_hook_stays_private_when_stream_starts(self):
        await self.set_mode("personal")
        gate, held = asyncio.Event(), asyncio.Event()

        async def hook(_rt, _payload):
            held.set()
            await gate.wait()
        self.rt.hooks.register("held_user", "on_user_message", hook)
        pending = asyncio.ensure_future(self.client.post("/api/chat", json={"message": "just between us"}))
        self.assertTrue(await wait_for(held.is_set))
        await self.set_mode("stream")
        gate.set()
        data = await (await pending).json()
        self.assertEqual(data.get("reply"), "Host reply here.", data)
        self.assertEqual([lane for lane, _ in self.ai.generations], ["chat"])
        self.assertEqual(self.obs_speech(), [])
        self.assertEqual(self.rt.onair_lines, [])

    async def test_a_switch_back_to_stream_during_the_personal_switch_never_skips_its_clear(self):
        from test_voice_admission import write_wav
        rt = self.rt
        await self.set_mode("stream")

        async def long_synth(text, emotion=None, **_kw):
            return write_wav(self.ai.tmp / f"long_{len(self.ai.synth)}.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        await self.callback(mention("first!", 37))
        self.assertTrue(await wait_for(rt.lipsync.is_speaking))         # her reply to the first one is on air
        await self.callback(mention("hello?", 32))                       # waits: she is speaking
        self.assertTrue(rt.twitch_replies.has_pending())
        gate, held = asyncio.Event(), asyncio.Event()
        orig = rt.broadcast_json

        async def broadcast(payload, exclude=None, **kw):
            if payload.get("type") == "interrupt" and not held.is_set():
                held.set()
                await gate.wait()                                         # the Personal switch, mid-stop
            return await orig(payload, exclude, **kw)
        rt.broadcast_json = broadcast
        to_personal = asyncio.ensure_future(self.client.post("/api/config", json={"studio": {"mode": "personal"},
                                                                                 "save": False}))
        self.assertTrue(await wait_for(held.is_set))
        await self.set_mode("stream")                                     # lands while Personal is still stopping
        gate.set()
        self.assertEqual((await to_personal).status, 200)
        self.assertEqual(rt.config.data["studio"]["mode"], "stream")      # the later switch wins
        self.assertFalse(rt.twitch_replies.has_pending())
        await asyncio.sleep(2.5)                                          # past every requeue backoff
        self.assertEqual(len([s for s in rt.speeches() if s[0] == "twitch"]), 1)    # "hello?" never got one

    async def test_an_unplayed_fallback_rest_of_a_twitch_reply_is_not_on_the_record(self):
        """Fish streamed her first phrase, then broke: the rest goes out as a fallback WAV, still loading when the
        turn ends. The stream stops before it plays - only the phrase that was heard is on the record."""
        from test_voice_admission import pcm_blocks
        rt = self.rt
        ledger = real_ledger(self)
        self.ai.public_voice_inline = True
        orig_synth = self.ai.synthesize_tts
        held: list[str] = []

        async def synth(text, emotion=None, **kw):
            wav = await orig_synth(text, emotion, **kw)
            held.append(wav.name)
            rt.lipsync.hold[wav.name] = threading.Event()                 # the fallback WAV is still loading
            return wav

        async def broken_stream(text, ctx, *, on_stream=None, phrase_gate=None, lane="chat", **_kw):
            self.ai.generations.append((lane, text))
            if not await phrase_gate(["Heard phrase. "]):
                return "", None

            async def chunks():
                for block in pcm_blocks():
                    yield block
            await on_stream(0, "Heard phrase. ", 24000, chunks())
            self.ai.last_turn = {"tts": {}, "unvoiced": "Never heard rest."}     # Fish broke after phrase one
            return "Heard phrase. Never heard rest.", None
        self.ai.synthesize_tts, self.ai.generate_reply_with_voice = synth, broken_stream
        await self.callback(mention("tell me more", 46))
        self.assertTrue(await wait_for(lambda: held and held[0] in rt.lipsync.loading))
        await asyncio.sleep(0.2)                                         # (the turn waits for the queued rest)
        self.assertEqual(ledger_rows(ledger), [])
        await self.set_mode("personal")                                  # the stream stops before the rest plays
        rt.lipsync.hold[held[0]].set()
        self.assertTrue(await wait_for(lambda: rt._segment_player is None))
        await asyncio.sleep(0.3)
        self.assertEqual([r[2] for r in ledger_rows(ledger)], ["Heard phrase."])
        session = self.intake.on_clear.__self__
        self.assertEqual([reply for *_h, reply in session.public_history], ["Heard phrase."])

    async def test_an_unplayed_fallback_rest_of_a_narration_is_not_on_the_record(self):
        """The narrator's version of the same: her first phrase streamed, the rest is a fallback WAV the stream stop
        cuts off before it plays."""
        from test_voice_admission import beat, pcm_blocks
        rt = self.rt
        ledger = real_ledger(self)
        self.ai.public_voice_inline = True
        orig_synth = self.ai.synthesize_tts
        held: list[str] = []

        async def synth(text, emotion=None, **kw):
            wav = await orig_synth(text, emotion)
            held.append(wav.name)
            rt.lipsync.hold[wav.name] = threading.Event()
            return wav

        async def broken_stream(_text, _ctx, *, on_stream=None, phrase_gate=None, lane="chat", **_kw):
            self.ai.generations.append((lane, ""))
            if not await phrase_gate(["Heard narration. "]):
                return "", None

            async def chunks():
                for block in pcm_blocks():
                    yield block
            await on_stream(0, "Heard narration. ", 24000, chunks())
            self.ai.last_turn = {"tts": {}, "unvoiced": "Never heard narration."}
            return "Heard narration. Never heard narration.", None
        self.ai.synthesize_tts, self.ai.generate_reply_with_voice = synth, broken_stream
        self.assertTrue(rt.enqueue_commentary(beat()))
        self.assertTrue(await wait_for(lambda: held and held[0] in rt.lipsync.loading))
        await asyncio.sleep(0.2)
        self.assertEqual(ledger_rows(ledger), [])
        await self.set_mode("personal")
        rt.lipsync.hold[held[0]].set()
        self.assertTrue(await wait_for(lambda: [r[2] for r in ledger_rows(ledger)] == ["Heard narration."]),
                        ledger_rows(ledger))

    async def test_a_twitch_reply_that_aired_stays_on_the_record_when_personal_starts_before_it_settles(self):
        """Her reply to a mention already reached OBS while its reaction decision is still pending; a switch to
        Personal then purges only replies that have not aired - this one is in the ledger and the reply history."""
        rt = self.rt
        ledger = real_ledger(self)
        await self.set_mode("stream")
        held = asyncio.Event()

        async def decide(*_a, **_k):
            await held.wait()                                            # the reaction decision is still pending
            return Decision(source="user")
        rt.decide_and_apply = AsyncMock(side_effect=decide)
        await self.callback(mention("hello?", 45))
        self.assertTrue(await wait_for(lambda: [m for m in self.obs_speech() if m.get("source") == "twitch"]))
        self.assertTrue(await wait_for(lambda: not rt.lipsync.is_speaking()))   # heard in full
        await self.set_mode("personal")
        held.set()
        self.assertTrue(await wait_for(lambda: [r[2] for r in ledger_rows(ledger)] == ["Viewer reply here."]),
                        ledger_rows(ledger))
        self.assertTrue(any(reply == "Viewer reply here."
                            for *_h, reply in self.intake.on_clear.__self__.public_history))

    async def test_a_time_sensitive_narration_never_blocks_its_own_second_phrase(self):
        """Stream must match integration: while the narrator's first WAV is still loading, its own queued segment
        does not make the voice busy for its second phrase."""
        from test_voice_admission import beat, write_wav
        rt = self.rt
        await self.set_mode("stream")
        self.ai.public_voice_inline = True
        first_hold = threading.Event()
        saved: list[str] = []

        async def save_wav(_pcm, _rate):
            wav = write_wav(self.ai.tmp / f"seg_{len(saved)}.wav")
            if not saved:
                rt.lipsync.hold[wav.name] = first_hold                    # the first phrase's WAV loads slowly
            saved.append(wav.name)
            return wav
        self.ai.fish_tts.save_wav = save_wav
        gates: list[bool] = []

        async def segmented(_text, _ctx, *, on_segment=None, phrase_gate=None, lane="chat", **_kw):
            self.ai.generations.append((lane, ""))
            said: list[str] = []
            for i, phrase in enumerate(["First phrase. ", "Second phrase. "]):
                ok = await phrase_gate([phrase])
                gates.append(ok)
                if not ok:
                    break
                await on_segment(b"\0\0" * 2400, 24000, phrase, i)
                said.append(phrase)
            first_hold.set()
            await wait_for(lambda: ("commentary", "First phrase.") in rt.speeches())
            self.ai.last_turn = {"tts": {}}
            return "".join(said).strip(), None
        self.ai.generate_reply_with_voice = segmented
        self.assertTrue(rt.enqueue_commentary(beat(time_sensitive=True)))
        self.assertTrue(await wait_for(lambda: rt.onair_lines))
        self.assertEqual(gates, [True, True])
        self.assertEqual(rt.onair_lines, [("commentary", "First phrase. Second phrase.")])

    async def test_a_delayed_twitch_ledger_write_lands_in_the_channel_its_turn_started_in(self):
        """An aired viewer reply's ledger write task starts late; meanwhile a moderator removes the viewer's message
        and the Studio moves to another channel. The row goes into the turn's own channel and is purged there again -
        nothing is left in either channel."""
        from modules.twitch_chat import TwitchClearEvent
        from test_voice_admission import CH
        rt = self.rt
        ledger = real_ledger(self)
        await self.set_mode("stream")
        entered, gate = asyncio.Event(), asyncio.Event()
        session = self.intake.on_clear.__self__
        ledger_write = session.ledger_write

        def held(turn_channel, trigger, write):
            run = ledger_write(turn_channel, trigger, write)     # registered now, as record_reply said yes

            async def late():
                entered.set()
                await gate.wait()
                await run
            return late()
        session.ledger_write = held
        await self.callback(mention("hello?", 35))
        self.assertTrue(await wait_for(entered.is_set))                  # aired; its write is held
        await self.intake.on_clear(TwitchClearEvent(channel=CH, msg_id="m35"))
        resp = await self.client.post("/api/config", json={"ai": {"twitchChannel": "otherchannel"}, "save": False})
        self.assertEqual(resp.status, 200)
        self.assertTrue(await wait_for(lambda: rt.onair_channel() == "otherchannel"))
        gate.set()
        await asyncio.sleep(0.3)
        self.assertEqual(ledger_rows(ledger), [])

    async def test_a_mention_waiting_for_her_private_sentence_is_never_dropped_however_busy_chat_gets(self):
        """Go-live mid-sentence: her private reply is still playing when the stream starts. A mention waits for her
        sentence and is answered afterwards, even after hundreds of chat lines arrived meanwhile."""
        from test_voice_admission import chatter, write_wav
        rt = self.rt
        await self.set_mode("personal")
        normal_synth = self.ai.synthesize_tts

        async def long_synth(text, emotion=None, **_kw):
            return write_wav(self.ai.tmp / f"long_{len(self.ai.synth)}.wav", seconds=1.5)
        self.ai.synthesize_tts = long_synth
        self.assertTrue((await (await self.client.post("/api/chat", json={"message": "just us"})).json())["ok"])
        self.assertTrue(rt.lipsync.is_speaking())                        # her private reply is playing
        going_live = asyncio.create_task(rt.on_obs_live(True))          # ... as the stream goes live
        await asyncio.sleep(0.05)
        self.assertTrue(rt.lipsync.is_speaking())                        # her sentence goes on (privately)
        self.ai.synthesize_tts = normal_synth
        await self.callback(mention("first?", 36))
        self.assertTrue(rt.twitch_replies.has_pending())                 # waits for her
        lines = [chatter(f"chat line {i}", 1000 + i) for i in range(600)]   # (alive, as a busy chat keeps them)
        for line in lines:
            await self.callback(line)
        await going_live                                                 # her sentence ends; the rest is dropped
        self.assertTrue(await wait_for(lambda: [m for m in self.obs_speech() if m.get("source") == "twitch"], 8.0),
                        "the waiting mention was never answered")

    async def test_twitch_chat_and_game_results_from_personal_are_public_context_later(self):
        """The audience depends on the kind of source, not the mode it arrived in: a mention and a game result that
        arrive in Personal are not voiced, but she may use them on air later (the mention as Twitch chat context, the
        result in the narrator's finished-map block). The host's Personal words never."""
        from test_voice_admission import beat
        rt = self.rt
        real_ledger(self)
        rt.onair_block = server.StudioRuntime.onair_block.__get__(rt)
        await self.set_mode("personal")
        data = await (await self.client.post("/api/chat", json={"message": "my plan HOSTWORD"})).json()
        self.assertTrue(data["ok"], data)
        await self.callback(mention("did you see that BOSSWORD fight?", 43))
        rt.record_round_result("Axis won the map ROUNDWORD.")
        await asyncio.sleep(0.3)
        self.assertEqual(self.obs_speech(), [])                          # nothing voiced in Personal
        self.assertFalse(rt.twitch_replies.has_pending())
        prompts: list[str] = []
        reply = self.ai.generate_reply

        async def seen(text, context, **kw):
            prompts.append(repr(context) if kw.get("reply_guard") is not None else "")
            return await reply(text, context, **kw)
        self.ai.generate_reply = seen
        await self.set_mode("stream")
        await self.callback(mention("what did I miss?", 44))
        self.assertTrue(await wait_for(lambda: [m for m in self.obs_speech() if m.get("source") == "twitch"]))
        mark = len(self.ai.generations)
        self.assertTrue(rt.enqueue_commentary(beat(min_interval_sec=0)))
        self.assertTrue(await wait_for(lambda: any(lane == "commentary" for lane, _ in self.ai.generations[mark:])))
        public = " ".join(prompts) + json.dumps([t for lane, t in self.ai.generations if lane == "commentary"])
        self.assertIn("BOSSWORD", public)
        self.assertIn("ROUNDWORD", public)
        self.assertNotIn("HOSTWORD", public)
        self.assertNotIn("Host reply here.", public)

    async def test_with_tts_off_a_viewer_reply_is_remembered_as_in_integration(self):
        """TTS off: the text is what the audience gets, so the reply joins the Twitch reply history and the ledger
        (integration writes both)."""
        rt = self.rt
        ledger = real_ledger(self)
        await self.set_mode("stream")
        self.ai.cfg["ttsEnabled"] = False

        async def no_tts(_text, emotion=None, **_kw):                    # as AICompanion does with TTS off
            return None
        self.ai.synthesize_tts = no_tts
        await self.callback(mention("hello?", 41))
        self.assertTrue(await wait_for(lambda: [r[2] for r in ledger_rows(ledger)] == ["Viewer reply here."]),
                        ledger_rows(ledger))
        session = self.intake.on_clear.__self__
        self.assertTrue(any(reply == "Viewer reply here." for *_h, reply in session.public_history),
                        list(session.public_history))
        self.assertEqual(self.obs_speech(), [])                          # nothing audible went to OBS

    async def test_a_phrase_with_no_audio_bytes_is_not_on_the_record(self):
        """A streamed reply whose phrase started (pcm_start) but carried no audio bytes was not heard: not in the
        ledger, not in the reply history."""
        rt = self.rt
        ledger = real_ledger(self)
        await self.set_mode("stream")
        self.ai.public_voice_inline = True

        async def silent_stream(text, ctx, *, on_stream=None, phrase_gate=None, lane="chat", **_kw):
            self.ai.generations.append((lane, text))
            if not await phrase_gate(["Nothing to hear. "]):
                return "", None

            async def chunks():
                yield b""
            await on_stream(0, "Nothing to hear. ", 24000, chunks())
            self.ai.last_turn = {"tts": {}}
            return "Nothing to hear.", None
        self.ai.generate_reply_with_voice = silent_stream
        await self.callback(mention("hello?", 42))
        self.assertTrue(await wait_for(lambda: any(m.get("type") == "pcm_start" for m in rt.obs.got)))
        self.assertTrue(await wait_for(lambda: rt._chat_turn is None and rt._segment_player is None))
        await asyncio.sleep(0.3)
        self.assertEqual(ledger_rows(ledger), [])
        self.assertEqual(list(self.intake.on_clear.__self__.public_history), [])

    async def test_a_mode_switch_that_stops_public_speech_is_not_a_barge_in(self):
        """The Studio stopping a reply (mode switch) is not someone talking: no yield reaction and no "listening",
        which would hold every public lane until the rig's silence timeout."""
        from test_voice_admission import write_wav
        rt = self.rt
        rt.rig.get_interaction_state = lambda: rt._interaction_state    # as the real rig reports it
        yields: list[int] = []
        rt.rig.trigger_barge_in = lambda: yields.append(1)
        await self.set_mode("stream")

        async def long_synth(text, emotion=None, **_kw):
            return write_wav(self.ai.tmp / f"long_{len(self.ai.synth)}.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        await self.callback(mention("hello?", 33))
        self.assertTrue(await wait_for(rt.lipsync.is_speaking))          # the viewer reply is playing on air
        await self.set_mode("personal")
        self.assertFalse(rt.lipsync.is_speaking())                       # stopped
        await self.set_mode("stream")
        self.assertEqual(yields, [])
        self.assertNotEqual(rt._interaction_state, "listening")
        self.assertFalse(rt.voice.public_voice_busy())
        self.ai.synthesize_tts = self.ai.__class__.synthesize_tts.__get__(self.ai)
        await self.callback(mention("still there?", 34))                 # the next mention goes straight on air
        self.assertTrue(await wait_for(lambda: len([s for s in rt.speeches() if s[0] == "twitch"]) >= 2, 2.0))


class FishCallStaysPrivateTests(ModeCase):
    """Decision for now: a Fish call (Live 3 / Drama 3) is private in every mode. Started in Stream mode, it still
    gets the private call prompt - never the on-air ledger - and nothing of it is voiced to OBS or recorded on air."""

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
        self.assertNotIn("ON-AIR-LEDGER", personas[0])
        self.assertEqual(self.obs_speech(), [])
        self.assertEqual(self.rt.onair_lines, [])
        # A failed before/after check must omit the recap and private recall,
        # without breaking the call or falling through to the public prompt.
        self.rt.memory.continuity_recap = AsyncMock(return_value="STALE-RECAP")
        for readings in ([None], [0, None]):
            self.rt.ai.sync_history_clear = AsyncMock(side_effect=readings)
            resp = await self.client.post("/api/fish/session", json={"mode": "live-3"})
            self.assertEqual(resp.status, 200, await resp.text())
            self.assertNotIn("PRIVATE-RECALL", personas[-1])
            self.assertNotIn("STALE-RECAP", personas[-1])
            self.assertNotIn("ON-AIR-LEDGER", personas[-1])
        self.assertEqual(len(personas), 3)


class ScreenVisionModeTests(ModeCase):
    """No screen view ever reaches a public turn: a Twitch reply never reads the Watch view and never looks at the
    screen itself, whatever the mode the view was described in. Only the host's private turns use them."""

    async def test_a_watch_view_described_in_stream_never_reaches_a_twitch_prompt(self):
        self.rt.config.data["vision"] = {"enabled": True, "source": "browser"}
        seen: list[tuple[str, Any, Any]] = []
        orig_generate = self.ai.generate_reply

        async def generate(text, context, **kw):
            seen.append(("twitch" if kw.get("reply_guard") else "chat", kw.get("screen_observation"),
                         kw.get("image_data_url")))
            return await orig_generate(text, context, **kw)
        self.ai.generate_reply = generate
        with patch.object(server, "describe_screen",
                          AsyncMock(return_value=("WATCH-SCREEN: the host's desktop", "vision-model"))):
            resp = await self.client.post("/api/vision/observe", json={"source": "browser", "imageDataUrl": frame(40)})
            self.assertEqual(resp.status, 200, await resp.text())
            await self.callback(mention("look at my screen", 51))       # a viewer cannot make her look either
            self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in self.rt.speeches()))
            self.assertEqual(seen, [("twitch", None, None)])
            self.assertNotIn("WATCH-SCREEN", repr(self.obs_speech()) + repr(self.rt.onair_lines))
            self.assertTrue(await wait_for(lambda: self.rt._chat_turn is None and self.rt._segment_player is None))
            await self.set_mode("personal")                              # control: a private turn does use it
            await (await self.client.post("/api/chat", json={"message": "and now?"})).json()
            self.assertEqual(seen[-1][:2], ("chat", "WATCH-SCREEN: the host's desktop"))


class FakeAsrSession:
    """Fish realtime ASR stand-in: takes the audio, commits a fixed transcript."""

    def __init__(self, *_a, **_k) -> None:
        self.failed, self.stats = False, {}

    def start(self) -> "FakeAsrSession":
        return self

    def send_audio(self, _block: bytes) -> None:
        pass

    async def commit(self) -> str:
        return "what is that over there"

    async def close(self) -> None:
        pass


class AbandonedTranscriptTests(ModeCase):
    """A push-to-talk transcript that no chat turn follows (the page closed, the request never came) does not leave
    her "listening" - that holds every public lane - past the transcript wait."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        rt = self.rt
        rt.rig.get_interaction_state = lambda: rt._interaction_state    # as the real rig reports it
        rt.config.data["ai"]["fishAsrMode"] = "realtime"
        self.ai._effective_fish_key = lambda: "test-key"
        for p in (patch.object(server, "FishAsrSession", FakeAsrSession),
                  patch.object(server, "TRANSCRIPT_TURN_WAIT_SEC", 0.4, create=True)):
            p.start()
            self.addCleanup(p.stop)

    async def utterance(self, *, stop: bool = True):
        ws = await self.client.ws_connect("/ws/asr")
        await ws.send_bytes(b"\0\1" * 4000)
        if not stop:
            return ws
        await ws.send_str(json.dumps({"type": "stop"}))
        async for m in ws:
            data = json.loads(m.data)
            if data["type"] in ("final", "error"):
                break
        await ws.close()
        return data

    async def test_an_abandoned_transcript_releases_listening(self):
        rt = self.rt
        await self.set_mode("personal")
        final = await self.utterance()
        self.assertEqual(final.get("text"), "what is that over there", final)
        self.assertEqual(rt._interaction_state, "listening")             # waiting for the chat turn
        self.assertTrue(await wait_for(lambda: rt._interaction_state != "listening", 2.0),
                        "an abandoned transcript left her listening")
        self.assertFalse(rt.voice.host_voice_busy())
        await self.set_mode("stream")
        await self.callback(mention("hi there?", 40))
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in rt.speeches()))

    async def test_the_wait_never_releases_a_newer_utterance(self):
        rt = self.rt
        await self.set_mode("personal")
        await self.utterance()
        second = await self.utterance(stop=False)                        # the host is talking again
        await asyncio.sleep(0.8)                                         # past the first transcript's wait
        self.assertEqual(rt._interaction_state, "listening")
        await second.send_str(json.dumps({"type": "cancel"}))
        await second.close()

    async def test_a_mic_busy_when_the_wait_ends_releases_listening_once_it_clears(self):
        """Another tab opened its mic (a permission prompt) as the wait ended and the prompt was then declined: no
        utterance came of it, so "listening" is released once the mic clears."""
        rt = self.rt
        await self.set_mode("personal")
        await self.utterance()
        tab = await self.client.ws_connect("/ws")
        await tab.send_str(json.dumps({"type": "host_mic", "active": True}))
        self.assertTrue(await wait_for(rt.voice.host_speaking, 2.0))
        await asyncio.sleep(0.8)                                         # past the transcript wait
        self.assertEqual(rt._interaction_state, "listening")             # (the host might be talking)
        await tab.send_str(json.dumps({"type": "host_mic", "active": False}))
        self.assertTrue(await wait_for(lambda: rt._interaction_state != "listening", 3.0),
                        "listening stayed stuck after the mic cleared")
        await tab.close()


# --- every await point x every mode switch ------------------------------------------------------------------------

# The await points a turn passes, in order - its pre-admission hook and the speech broadcast included. A point that
# a row's turn does not pass (a private host turn has no outbound review; a classic turn has no phrases) is simply
# not in that row's list - every listed point must be hit.
HOST_PRIVATE = ("user_hook", "ensure_memory", "context", "generation", "synthesis", "playback", "broadcast",
                "delivered")
VIEWER = ("incoming_review", "approved_hook", "ensure_memory", "context", "twitch_context", "generation",
          "outbound_review", "synthesis", "playback", "broadcast", "delivered")
STREAMED = ("generation", "first_phrase", "outbound_review", "broadcast", "second_phrase")
# admitted mode first, then every switch made while the turn is held (single switches and bounces). The host talks
# only in Personal (go-live mid-turn); a viewer is answered only in Stream (the stream stops mid-turn).
HOST_SEQUENCES = (("personal", "stream"), ("personal", "stream", "personal"))
VIEWER_SEQUENCES = (("stream", "personal"), ("stream", "personal", "stream"))


def _matrix() -> list[tuple[str, tuple[str, ...], str, bool]]:
    """(turn, mode sequence, await point, streamed public voice) - one row per held switch sequence."""
    rows = []
    for seq in HOST_SEQUENCES:
        rows += [("host", seq, p, False) for p in HOST_PRIVATE]
    for seq in VIEWER_SEQUENCES:
        rows += [("viewer", seq, p, False) for p in VIEWER] + [("viewer", seq, p, True) for p in STREAMED]
    return rows


MODE_SWITCH_MATRIX = _matrix()
PUBLIC_SOURCES = ("twitch",)


class Seam:
    """Holds a turn at one named await point until released (the first time the point is reached)."""

    def __init__(self, point: str) -> None:
        self.point = point
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.fired = False

    def hit(self, name: str) -> bool:
        if name != self.point or self.fired:
            return False
        self.fired = True
        self.entered.set()
        return True

    async def __call__(self, name: str) -> None:
        if self.hit(name):
            await self.release.wait()


class ModeSwitchMatrixTests(ModeCase):
    """One table: a host turn and a viewer turn, each held at every await point it passes - pre-admission hooks,
    Twitch-context assembly and the speech broadcast included - while the Studio switches mode once or bounces
    (P->S->P, S->P->S, ...). Private state is seeded (recall, history, notes, interruption note, a private Watch
    view), every prompt is rendered by the real AICompanion._messages and the on-air ledger is the real one (temp
    SQLite). Whatever the row:
      - no private content reaches a public prompt, the OBS voice or the ledger;
      - a host turn (always private) finishes private (Studio voice only), whatever the mode becomes;
      - once its lane closed (Personal) no public audio starts, nothing unheard enters the ledger, and a viewer
        mention is not re-queued - even if the lane reopened since;
      - "thinking" is never left behind, and the public lanes are free again afterwards."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from modules.ai_companion import AICompanion
        from test_voice_admission import (PRIVATE_HISTORY, PRIVATE_NOTE, PRIVATE_RECALL, PRIVATE_SCREEN,
                                          PRIVATE_SPOKEN)
        real = AICompanion(self.ai.tmp / "audio")
        real.history = [{"role": "user", "content": PRIVATE_HISTORY}, {"role": "assistant", "content": "Noted."}]
        real.notes = SimpleNamespace(block=lambda: PRIVATE_NOTE, adopt=lambda: None, after_turn=lambda *_: None,
                                     clear=lambda: None)
        real._interrupted_ctx = {"spoken": PRIVATE_SPOKEN, "unspoken": "rest", "at": time.monotonic()}
        self.rt._vision_watch_active = True             # a Watch view captured while the host was private
        self.rt._live_screen_obs = {"text": PRIVATE_SCREEN, "model": "vision-model", "at": time.monotonic(),
                                    "source": "desktop", "sourceLabel": "Primary Monitor", "hash": ""}
        self.real = real
        self.ledger = real_ledger(self)
        self.rt.config.data["ai"]["twitchOutputReview"] = True   # the outbound review is a model call (an await)
        self.rt.rig.get_interaction_state = lambda: self.rt._interaction_state   # as the real rig reports it

        async def begin_turn(text):
            real.history.append({"role": "user", "content": text})
            return len(real.history)
        self.ai.begin_turn = begin_turn
        self.ai.persona = real.persona
        self.rendered: list[tuple[str, str]] = []
        self.seam = Seam("")
        self.generating = False
        self.approved = False
        self.held_wav = ""
        rt, ai, seam = self.rt, self.ai, lambda name: self.seam(name)

        async def user_hook(_rt, _payload):
            await seam("user_hook")
        rt.hooks.register("held_user", "on_user_message", user_hook)

        async def approved_hook(_rt, _payload):
            self.approved = True
            await seam("approved_hook")
        rt.hooks.register("held_approved", "on_twitch_message_approved", approved_hook)

        async def ensure_memory():
            await seam("ensure_memory")
        rt.ensure_memory = ensure_memory

        async def live_context(_rt, _data):
            await seam("context")
        rt.hooks.register("held_context", "on_prompt_context", live_context)

        async def prompt_context(_query, **_k):
            await seam("context")
            return PromptContext(pinned=PRIVATE_RECALL)
        rt.prompt_context = prompt_context
        orig_generate, orig_stream, orig_synth = ai.generate_reply, ai.generate_reply_with_voice, ai.synthesize_tts

        async def generate(text, context, **kw):
            lane = "twitch" if kw.get("reply_guard") is not None else "chat"
            self.rendered.append((lane, json.dumps(real._messages(context, kw.get("screen_observation")))))
            self.generating = True
            await seam("generation")
            return await orig_generate(text, context, **kw)
        ai.generate_reply = generate

        async def streamed(text, ctx, **kw):
            msgs = kw.get("messages")
            lane = kw.get("lane", "chat")
            self.rendered.append((lane, json.dumps(msgs if msgs is not None
                                                   else real._messages(ctx, kw.get("screen_observation")))))
            self.generating = True
            await seam("generation")
            return await orig_stream(text, ctx, **kw)
        ai.generate_reply_with_voice = streamed

        async def phrase_hook(stage):
            await seam({"before_gate_0": "first_phrase", "after_audio_0": "second_phrase"}.get(stage, stage))
        ai.stream_hooks = {"twitch": phrase_hook}
        orig_complete = ai._complete

        async def complete(messages, **kw):
            await seam("outbound_review" if self.generating else "twitch_context" if self.approved
                       else "incoming_review")
            return await orig_complete(messages, **kw)
        ai.gateway.complete = AsyncMock(side_effect=complete)

        async def synth(text, emotion=None, **kw):
            await seam("synthesis")
            wav = await orig_synth(text, emotion, **kw)
            if self.seam.hit("playback"):               # its playback start waits (lip-sync worker thread)
                self.held_wav = wav.name
                rt.lipsync.hold[wav.name] = threading.Event()
            return wav
        ai.synthesize_tts = synth
        orig_broadcast = rt.broadcast_json

        async def broadcast(payload, exclude=None, **kw):
            if payload.get("type") == "pcm_start" or (payload.get("type") == "speech" and payload.get("audioUrl")):
                await seam("broadcast")                 # her first audible event, before anyone gets it
            return await orig_broadcast(payload, exclude, **kw)
        rt.broadcast_json = broadcast
        orig_deliver = rt.deliver_reply

        async def deliver(*a, **k):
            result = await orig_deliver(*a, **k)
            self.seam.hit("delivered")                  # held next at the turn's decision settle (below)
            return result
        rt.deliver_reply = deliver

        async def decide(*_a, **_k):
            if self.seam.point == "delivered":
                await self.seam.release.wait()
            return Decision(source="user")
        rt.decide_and_apply = AsyncMock(side_effect=decide)

    def public_starts(self, lane: Lane, since: int = 0) -> list[tuple[str, str]]:
        return [(m.get("source", ""), m.get("text", "")) for m in lane.got[since:]
                if ((m.get("type") == "speech" and m.get("audioUrl")) or m.get("type") == "pcm_start")
                and m.get("source") in PUBLIC_SOURCES]

    async def run_row(self, turn: str, seq: tuple[str, ...], point: str, streamed: bool, n: int) -> None:
        from test_voice_admission import PRIVATE_MARKERS, chatter
        rt = self.rt
        await self.set_mode(seq[0])
        self.ai.public_voice_inline = streamed
        self.seam = Seam(point)
        pending = None
        if turn == "host":
            pending = asyncio.ensure_future(self.client.post("/api/chat", json={"message": f"a request {n}"}))
        else:
            await self.callback(chatter("gg, nice one", n + 5000))     # chat for the context assembly to screen
            await self.callback(mention("are you there?", n))
        if point == "playback":
            reached = await wait_for(lambda: self.held_wav and self.held_wav in rt.lipsync.loading, 4.0)
        else:
            reached = await wait_for(self.seam.entered.is_set, 4.0)
        self.assertTrue(reached, "the turn never reached this await point")
        if point == "delivered":
            for _ in range(5):
                await asyncio.sleep(0)                   # (the turn moves on to its decision settle)
        marks = (len(rt.studio.got), len(rt.obs.got), len(ledger_rows(self.ledger)))
        heard_before = {text for _src, text in self.public_starts(rt.studio) + self.public_starts(rt.obs)}
        for mode in seq[1:]:
            await self.set_mode(mode)
        self.seam.release.set()
        if self.held_wav:
            rt.lipsync.hold[self.held_wav].set()
        data = await (await pending).json() if pending is not None else None
        self.assertTrue(await wait_for(lambda: rt._chat_turn is None and rt._segment_player is None))
        await asyncio.sleep(0.3)                         # a late start or a re-queue would show by now
        rows = ledger_rows(self.ledger)

        # 1. no private content in a public prompt, the OBS voice or the ledger
        for lane, blob in self.rendered:
            if lane in ("twitch", "commentary"):
                for marker in PRIVATE_MARKERS:
                    self.assertNotIn(marker, blob, lane)
        on_air = repr(rt.obs.got) + repr(rows)
        for marker in (*PRIVATE_MARKERS, "Host reply here."):
            self.assertNotIn(marker, on_air)

        if turn == "host":
            # 2. host input: finishes private whatever the mode became
            self.assertTrue(data["ok"], data)
            self.assertEqual(data["reply"], "Host reply here.")
            self.assertEqual([lane for lane, _ in self.rendered], ["chat"])
            self.assertIn("PRIVATE-RECALL", self.rendered[0][1])     # (the seeded state really is in a prompt)
            self.assertIn(("", "Host reply here."), rt.speeches())
            self.assertEqual(self.public_starts(rt.studio) + self.public_starts(rt.obs), [])
            self.assertEqual(rows, [])
        else:
            # 3. its lane closed while it was held: nothing public starts after it, nothing unheard is recorded
            self.assertEqual(self.public_starts(rt.studio, marks[0]) + self.public_starts(rt.obs, marks[1]), [])
            for _channel, _kind, text in rows[marks[2]:]:
                self.assertIn(text, heard_before)
            self.assertFalse(rt.twitch_replies.has_pending())
        # 5. nothing is left blocked
        self.assertNotEqual(rt._interaction_state, "thinking")
        if rt.voice.public_lanes_open():
            self.assertTrue(await wait_for(lambda: not rt.voice.public_voice_busy()), "a public lane stayed blocked")

    async def test_a_mode_switch_at_every_await_point_of_a_host_and_a_viewer_turn(self):
        for n, row in enumerate(MODE_SWITCH_MATRIX, start=100):
            with self.subTest(turn=row[0], modes="->".join(row[1]), point=row[2], streamed=row[3]):
                if n > 100:                              # a fresh Studio for every row
                    await self.asyncTearDown()
                    await self.asyncSetUp()
                await self.run_row(*row, n=n)



if __name__ == "__main__":
    unittest.main(verbosity=2)
