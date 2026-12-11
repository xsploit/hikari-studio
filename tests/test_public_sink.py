"""PublicSink / ModeEpochs / Provenance (modules/public_sink.py) as plain data: no app, no event loop beyond the
ledger writes.

    py -3.13 -B tests/test_public_sink.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.public_sink import (  # noqa: E402
    PRIVATE, PUBLIC, UNSTAMPED, ModeEpochs, Provenance, PublicPrompt, PublicSink, merge,
)

START = {"type": "pcm_start", "text": "Hello."}
CHUNK = {"type": "pcm_chunk", "data": "AAAA"}
EMPTY_CHUNK = {"type": "pcm_chunk", "data": ""}
WAV = {"type": "speech", "text": "Hello.", "audioUrl": "/uploads/audio/a.wav"}
TEXT = {"type": "speech", "text": "Hello.", "audioUrl": ""}

class StampTests(unittest.TestCase):
    def test_audience_follows_the_lane_and_the_mode(self):
        for mode, cohost, twitch in (("auto", PRIVATE, PUBLIC), ("stream", PUBLIC, PUBLIC),
                                     ("personal", PRIVATE, PRIVATE)):
            modes = ModeEpochs(mode)
            self.assertEqual((modes.stamp("cohost").audience, modes.stamp("twitch").audience,
                              modes.stamp("commentary").audience), (cohost, twitch, twitch), mode)

    def test_every_stamp_is_a_distinct_turn(self):
        modes = ModeEpochs("stream")
        self.assertNotEqual(modes.stamp("cohost").turn, modes.stamp("cohost").turn)

    def test_merge_takes_the_most_private_and_the_oldest(self):
        a, b = Provenance(PUBLIC, 5, "cohost", 1), Provenance(PRIVATE, 3, "cohost", 2)
        self.assertEqual(merge(a, b), Provenance(PRIVATE, 3, "cohost", 1))
        self.assertEqual(merge(a, None), a)
        self.assertEqual(merge(a, Provenance(PUBLIC, 7, "twitch", 9)), a)


class EpochTests(unittest.TestCase):
    def test_only_a_real_change_makes_an_epoch(self):
        modes = ModeEpochs("auto")
        self.assertIsNone(modes.switch("auto"))
        self.assertEqual(modes.switch("stream"), 1)
        self.assertEqual(modes.switch("personal"), 2)
        self.assertEqual((modes.mode, modes.epoch), ("personal", 2))

    def test_a_switch_away_makes_a_public_stamp_stale(self):
        modes = ModeEpochs("stream")
        host, viewer = modes.stamp("cohost"), modes.stamp("twitch")
        self.assertTrue(modes.live(host) and modes.live(viewer))
        modes.switch("auto")                          # the host's lane closes; the viewer's stays open
        self.assertEqual((modes.live(host), modes.live(viewer)), (False, True))
        modes.switch("personal")
        self.assertFalse(modes.live(viewer))

    def test_a_bounce_is_never_live_again(self):
        for lane, away in (("cohost", "personal"), ("cohost", "auto"), ("twitch", "personal")):
            with self.subTest(lane=lane, away=away):
                modes = ModeEpochs("stream")
                prov = modes.stamp(lane)
                modes.switch(away)
                modes.switch("stream")
                self.assertFalse(modes.live(prov))
                self.assertTrue(modes.live(modes.stamp(lane)))     # a new stamp is

    def test_private_and_unstamped_are_never_live(self):
        modes = ModeEpochs("stream")
        self.assertFalse(modes.live(UNSTAMPED))
        self.assertFalse(modes.live(None))
        self.assertFalse(modes.live(ModeEpochs("auto").stamp("cohost")))

    def test_settle_turns_a_stale_stamp_private(self):
        modes = ModeEpochs("stream")
        prov = modes.stamp("cohost")
        self.assertIs(modes.settle(prov), prov)
        modes.switch("personal")
        modes.switch("stream")
        self.assertEqual(modes.settle(prov).audience, PRIVATE)

    def test_concurrent_switches_each_get_their_own_epoch(self):
        modes = ModeEpochs("auto")
        got: list[int | None] = []
        start = threading.Barrier(8)

        def flip(mode: str) -> None:
            start.wait()
            for _ in range(200):
                got.append(modes.switch(mode))
        threads = [threading.Thread(target=flip, args=(m,)) for m in ("stream", "personal") * 4]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        epochs = [e for e in got if e is not None]
        self.assertEqual(len(epochs), len(set(epochs)))           # no epoch handed out twice
        self.assertEqual(max(epochs), modes.epoch)


class SinkTests(unittest.IsolatedAsyncioTestCase):
    def sink(self, mode: str = "stream", *, text_only: bool = False):
        modes = ModeEpochs(mode)
        write, fact = AsyncMock(return_value=True), AsyncMock(return_value=True)
        self.spawned: list[asyncio.Future] = []
        sink = PublicSink(modes, write=write, write_fact=fact,
                          spawn=lambda coro: self.spawned.append(asyncio.ensure_future(coro)),
                          text_only=lambda: text_only)
        return sink, modes, write, fact

    def test_a_public_prompt_is_made_only_for_a_live_turn_and_only_from_on_air_inputs(self):
        sink, modes, _w, _f = self.sink()
        turn = modes.stamp("cohost")
        private_view = Provenance(PRIVATE, 0, "cohost", 7)
        line = {"role": "user", "content": "hi"}
        got = sink.public_prompt(turn, pinned="ledger", dynamic="game", history=[line], aux="chat",
                                 image=("frame", turn), screen=("a view", private_view))
        self.assertEqual(got, PublicPrompt("ledger", "game", (line,), "chat", "frame", None))
        ctx = got.context()
        self.assertEqual((ctx.pinned, ctx.dynamic, ctx.aux_user_message, ctx.history_override),
                         ("ledger", "game", "chat", [line]))          # a list: the renderer adds no private memory
        self.assertIsNone(sink.public_prompt(turn, screen=("x", None)).screen)       # unstamped: private
        self.assertIsNone(sink.public_prompt(ModeEpochs("auto").stamp("cohost")))    # a private turn
        modes.switch("auto")
        self.assertIsNone(sink.public_prompt(turn))                                   # a stale turn

    def test_voice_reaches_obs_only_for_a_live_public_turn_and_only_audio(self):
        sink, modes, _w, _f = self.sink()
        turn = modes.stamp("cohost")
        for event in (START, CHUNK, WAV):
            self.assertTrue(sink.voice(turn, event))
        self.assertFalse(sink.voice(turn, TEXT))                  # OBS plays audio only
        self.assertFalse(sink.voice(None, WAV))
        self.assertFalse(sink.voice(Provenance(PRIVATE, 0, "cohost", 99), WAV))
        late = modes.stamp("cohost")
        modes.switch("personal")
        self.assertFalse(sink.voice(late, CHUNK))
        self.assertFalse(sink.aired(late))

    def test_a_turn_airs_once_the_audience_got_something(self):
        sink, modes, _w, _f = self.sink()
        turn = modes.stamp("twitch")
        for event in (START, EMPTY_CHUNK, TEXT):                   # a phrase start, no bytes, text with TTS on
            sink.voice(turn, event)
        self.assertFalse(sink.aired(turn))
        sink.voice(turn, CHUNK)
        self.assertTrue(sink.aired(turn))
        wav = modes.stamp("twitch")
        sink.voice(wav, WAV)
        self.assertTrue(sink.aired(wav))

    def test_with_tts_off_the_text_itself_airs(self):
        sink, modes, _w, _f = self.sink("auto", text_only=True)
        turn = modes.stamp("twitch")
        self.assertFalse(sink.voice(turn, TEXT))                  # still nothing for OBS
        self.assertTrue(sink.aired(turn))
        stale = modes.stamp("twitch")
        modes.switch("personal")
        sink.voice(stale, TEXT)
        self.assertFalse(sink.aired(stale))

    async def test_the_ledger_takes_only_aired_public_text(self):
        sink, modes, write, _f = self.sink()
        turn = modes.stamp("twitch")
        self.assertFalse(await sink.record(turn, "not heard yet", channel="ch"))
        write.assert_not_awaited()
        sink.voice(turn, CHUNK)
        self.assertTrue(await sink.record(turn, "heard", channel="ch", msg_id="m1", login="al"))
        write.assert_awaited_once_with("twitch", "heard", channel="ch", msg_id="m1", login="al")
        self.assertFalse(await sink.record(turn, "", channel="ch"))
        modes.switch("personal")                                  # what aired, aired: still recorded
        self.assertTrue(await sink.record(turn, "heard, then Personal", channel="ch"))

    async def test_a_line_waiting_for_its_audio_is_remembered_when_the_audio_starts(self):
        sink, modes, write, _f = self.sink()
        turn = modes.stamp("twitch")
        await sink.when_aired(turn, lambda: sink.record(turn, "late wav", channel="ch"))
        write.assert_not_awaited()                                # queued, not heard
        sink.voice(turn, WAV)                                     # it starts after the turn finished
        await asyncio.gather(*self.spawned)
        write.assert_awaited_once_with("twitch", "late wav", channel="ch", msg_id="", login="")
        await sink.when_aired(turn, lambda: sink.record(turn, "already aired", channel="ch"))
        self.assertEqual(write.await_count, 2)                    # aired already: at once
        stale = modes.stamp("twitch")
        await sink.when_aired(stale, lambda: sink.record(stale, "never heard", channel="ch"))
        await sink.when_aired(Provenance(PRIVATE, 0, "cohost", 5), AsyncMock())
        modes.switch("personal")
        sink.voice(stale, WAV)                                    # refused: never airs, never remembered
        await asyncio.gather(*self.spawned)
        self.assertEqual(write.await_count, 2)

    async def test_game_results_are_recorded_whatever_the_mode(self):
        sink, _modes, _w, fact = self.sink("personal")
        self.assertTrue(await sink.record_fact("Map won.", channel="ch"))
        self.assertFalse(await sink.record_fact("", channel="ch"))
        fact.assert_awaited_once_with("Map won.", channel="ch")

    def test_aired_memory_is_bounded(self):
        sink, modes, _w, _f = self.sink()
        first = modes.stamp("cohost")
        sink.voice(first, WAV)
        for _ in range(300):
            sink.voice(modes.stamp("cohost"), WAV)
        self.assertFalse(sink.aired(first))

    async def test_waiting_lines_are_bounded(self):
        sink, modes, _w, _f = self.sink()
        for _ in range(100):
            await sink.when_aired(modes.stamp("twitch"), AsyncMock())
        self.assertLessEqual(len(sink._waiting), 64)


if __name__ == "__main__":
    asyncio.set_event_loop_policy(None)
    unittest.main(verbosity=2)
