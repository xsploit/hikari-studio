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
    PRIVATE, PUBLIC, UNSTAMPED, ModeEpochs, Provenance, PublicPrompt, PublicSink,
)

START = {"type": "pcm_start", "text": "Hello."}
CHUNK = {"type": "pcm_chunk", "data": "AAAA"}
EMPTY_CHUNK = {"type": "pcm_chunk", "data": ""}
WAV = {"type": "speech", "text": "Hello.", "audioUrl": "/uploads/audio/a.wav"}
TEXT = {"type": "speech", "text": "Hello.", "audioUrl": ""}

class StampTests(unittest.TestCase):
    def test_audience_follows_the_mode(self):
        for mode, audience in (("stream", PUBLIC), ("personal", PRIVATE)):
            modes = ModeEpochs(mode)
            self.assertEqual([modes.stamp(lane).audience for lane in ("twitch", "commentary")],
                             [audience] * 2, mode)

    def test_every_stamp_is_a_distinct_turn(self):
        modes = ModeEpochs("stream")
        self.assertNotEqual(modes.stamp("twitch").turn, modes.stamp("twitch").turn)


class HealthTests(unittest.TestCase):
    """Is her public voice working? Unaired attempts in a row, the newest recent, mean it is not."""

    def setUp(self):
        self.now = [1000.0]
        self.modes = ModeEpochs("stream")
        self.sink = PublicSink(self.modes, write=AsyncMock(), clock=lambda: self.now[0])

    def attempt(self, airs=False):
        prov = self.modes.stamp("twitch")
        self.assertIsNotNone(self.sink.public_prompt(prov))
        self.sink.public_prompt(prov)                       # the same turn asked twice is one attempt
        if airs:
            self.sink.voice(prov, CHUNK)
        self.now[0] += 60
        return prov

    def test_three_unaired_attempts_in_a_row_mean_her_voice_is_down(self):
        for _ in range(3):
            self.attempt()
        self.now[0] += 90
        self.assertEqual(self.sink.health(), {"voiceOk": False, "unairedInARow": 3})

    def test_one_aired_line_breaks_the_run(self):
        for airs in (False, False, True, False, False):
            self.attempt(airs)
        self.now[0] += 90
        self.assertTrue(self.sink.health()["voiceOk"])

    def test_attempts_still_in_flight_do_not_count(self):
        for _ in range(3):
            self.attempt()                                  # started 180, 120 and 60 s ago
        self.assertEqual(self.sink.health()["unairedInARow"], 2)
        self.assertTrue(self.sink.health()["voiceOk"])

    def test_a_quiet_stream_is_healthy_again(self):
        for _ in range(3):
            self.attempt()
        self.now[0] += 90
        self.assertFalse(self.sink.health()["voiceOk"])
        self.now[0] += 200                                  # nothing tried since: no evidence of a failure now
        self.assertTrue(self.sink.health()["voiceOk"])

    def test_personal_turns_are_not_attempts(self):
        self.modes.switch("personal")
        for _ in range(5):
            self.assertIsNone(self.sink.public_prompt(self.modes.stamp("twitch")))
        self.now[0] += 500
        self.assertEqual(self.sink.health(), {"voiceOk": True, "unairedInARow": 0})


class EpochTests(unittest.TestCase):
    def test_only_a_real_change_makes_an_epoch(self):
        modes = ModeEpochs("personal")
        self.assertIsNone(modes.switch("personal"))
        self.assertEqual(modes.switch("stream"), 1)
        self.assertEqual(modes.switch("personal"), 2)
        self.assertEqual((modes.mode, modes.epoch), ("personal", 2))

    def test_a_switch_away_makes_a_public_stamp_stale(self):
        modes = ModeEpochs("stream")
        narration, viewer = modes.stamp("commentary"), modes.stamp("twitch")
        self.assertTrue(modes.live(narration) and modes.live(viewer))
        modes.switch("personal")
        self.assertEqual((modes.live(narration), modes.live(viewer)), (False, False))

    def test_a_bounce_is_never_live_again(self):
        for lane in ("twitch", "commentary"):
            with self.subTest(lane=lane):
                modes = ModeEpochs("stream")
                prov = modes.stamp(lane)
                modes.switch("personal")
                modes.switch("stream")
                self.assertFalse(modes.live(prov))
                self.assertTrue(modes.live(modes.stamp(lane)))     # a new stamp is

    def test_private_and_unstamped_are_never_live(self):
        modes = ModeEpochs("stream")
        self.assertFalse(modes.live(UNSTAMPED))
        self.assertFalse(modes.live(None))
        self.assertFalse(modes.live(ModeEpochs("personal").stamp("twitch")))

    def test_settle_turns_a_stale_stamp_private(self):
        modes = ModeEpochs("stream")
        prov = modes.stamp("twitch")
        self.assertIs(modes.settle(prov), prov)
        modes.switch("personal")
        modes.switch("stream")
        self.assertEqual(modes.settle(prov).audience, PRIVATE)

    def test_concurrent_switches_each_get_their_own_epoch(self):
        modes = ModeEpochs("personal")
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
        turn = modes.stamp("twitch")
        private_view = Provenance(PRIVATE, 0, "twitch", 7)
        line = {"role": "user", "content": "hi"}
        got = sink.public_prompt(turn, pinned="ledger", dynamic="game", history=[line], aux="chat",
                                 image=("frame", turn), screen=("a view", private_view))
        self.assertEqual(got, PublicPrompt("ledger", "game", (line,), "chat", "frame", None))
        ctx = got.context()
        self.assertEqual((ctx.pinned, ctx.dynamic, ctx.aux_user_message, ctx.history_override),
                         ("ledger", "game", "chat", [line]))          # a list: the renderer adds no private memory
        self.assertIsNone(sink.public_prompt(turn, screen=("x", None)).screen)       # unstamped: private
        self.assertIsNone(sink.public_prompt(ModeEpochs("personal").stamp("twitch")))  # a private turn
        self.assertIsNone(sink.public_prompt(UNSTAMPED))                               # host input: private by kind
        modes.switch("personal")
        self.assertIsNone(sink.public_prompt(turn))                                   # a stale turn

    def test_voice_reaches_obs_only_for_a_live_public_turn_and_only_audio(self):
        sink, modes, _w, _f = self.sink()
        turn = modes.stamp("twitch")
        for event in (START, CHUNK, WAV):
            self.assertTrue(sink.voice(turn, event))
        self.assertFalse(sink.voice(turn, TEXT))                  # OBS plays audio only
        self.assertFalse(sink.voice(None, WAV))
        self.assertFalse(sink.voice(Provenance(PRIVATE, 0, "twitch", 99), WAV))
        self.assertFalse(sink.voice(UNSTAMPED, WAV))              # host input: private by kind
        late = modes.stamp("commentary")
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
        sink, modes, _w, _f = self.sink("stream", text_only=True)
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
        await sink.when_aired(UNSTAMPED, AsyncMock())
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
        first = modes.stamp("twitch")
        sink.voice(first, WAV)
        for _ in range(300):
            sink.voice(modes.stamp("twitch"), WAV)
        self.assertFalse(sink.aired(first))

    async def test_waiting_lines_are_bounded(self):
        sink, modes, _w, _f = self.sink()
        for _ in range(100):
            await sink.when_aired(modes.stamp("twitch"), AsyncMock())
        self.assertLessEqual(len(sink._waiting), 64)


if __name__ == "__main__":
    asyncio.set_event_loop_policy(None)
    unittest.main(verbosity=2)
