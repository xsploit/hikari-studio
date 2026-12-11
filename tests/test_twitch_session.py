"""The Twitch session across a suspended turn: moderation clears, channel changes and shutdown.

Characterization first (written against the code before the session moved out of build_app): a Twitch reply is
held at a known point (its review, its synthesis, or the on-air ledger purge) while the moderation / channel /
shutdown event lands. Same in-process fixture as test_voice_admission (real build_app lanes and StudioRuntime
speech methods; fake LLM, Fish and Twitch; no network).

Tests marked "CURRENT BEHAVIOUR" pin a race the native-streaming review predicted; they are not fixed here.

    py -3.13 -B tests/test_twitch_session.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.twitch_chat import TwitchClearEvent, TwitchMessage  # noqa: E402
from test_voice_admission import CH, AppCase, chatter, mention, wait_for  # noqa: E402


def other(text: str, n: int, channel: str) -> TwitchMessage:
    return TwitchMessage(id=f"o{n}", login="erin", text=f"@hikari {text}", channel=channel, mention=True,
                         viewer_count=3)


class SuspendedTurnCase(AppCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.review_gate = asyncio.Event()
        self.review_gate.set()
        orig = self.ai.gateway.complete.side_effect

        async def complete(messages, **kw):
            await self.review_gate.wait()
            return await orig(messages, **kw)
        self.ai.gateway.complete.side_effect = complete
        self.synth_gate = asyncio.Event()
        self.synth_gate.set()
        orig_synth = self.ai.synthesize_tts

        async def synth(text, emotion=None, **kw):
            if "Viewer reply" in text:
                await self.synth_gate.wait()
            return await orig_synth(text, emotion=emotion, **kw)
        self.ai.synthesize_tts = synth

    async def clear(self, event: TwitchClearEvent) -> None:
        await self.intake.on_clear(event)

    def twitch_generations(self) -> int:
        return len([g for g in self.ai.generations if g[0] == "twitch"])

    async def set_channel(self, channel: str) -> None:
        resp = await self.client.post("/api/config", json={"ai": {"twitchChannel": channel}, "save": False})
        self.assertEqual(resp.status, 200)


class ModerationClearTests(SuspendedTurnCase):
    async def test_targeted_clear_during_review(self):
        self.review_gate.clear()
        await self.callback(chatter("nice", 1))
        await self.callback(mention("say this", 2, login="mallory"))
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is not None))
        await self.clear(TwitchClearEvent(channel=CH, msg_id="m2"))
        self.review_gate.set()
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.3)
        self.assertEqual(self.twitch_generations(), 0)
        self.assertEqual(self.rt.speeches(), [])
        self.assertFalse(self.rt.twitch_replies.has_pending())                  # not retried
        self.assertEqual([e.text for e in self.rt.twitch_context.new_human_chat(CH)
                          if e.id == "m2"], [])
        self.assertEqual(list(self.rt.twitch_public_history), [])

    async def test_full_clear_before_first_audio(self):
        self.synth_gate.clear()
        await self.callback(mention("say this", 3, login="mallory"))
        self.assertTrue(await wait_for(lambda: self.twitch_generations() == 1))
        await asyncio.sleep(0.05)
        await self.clear(TwitchClearEvent(channel=CH, full_clear=True))
        self.synth_gate.set()
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.3)
        self.assertEqual(self.rt.speeches(), [])
        self.assertEqual(self.rt.onair_lines, [])
        self.assertFalse(self.rt.twitch_replies.has_pending())
        self.assertEqual(self.twitch_generations(), 1)                          # no retry
        self.assertFalse(self.rt.twitch_context.has_entries(CH))

    async def test_reply_ready_while_the_ledger_purge_is_running_is_dropped(self):
        """Review section 5 (race 3): the clear marks the in-flight reply removed - and barges it - BEFORE it
        awaits the on-air ledger purge (worker thread). A reply to the removed message that becomes ready inside
        that window is never voiced and never recorded after the purge ran."""
        purge_gate = threading.Event()
        purged: list[dict] = []

        def purge(channel, *, msg_id="", login="", full_clear=False):
            purge_gate.wait(5.0)
            purged.append({"channel": channel, "msg_id": msg_id})
        self.rt.onair = SimpleNamespace(purge=purge)
        self.synth_gate.clear()
        await self.callback(mention("say this", 4, login="mallory"))
        self.assertTrue(await wait_for(lambda: self.twitch_generations() == 1))
        clear = asyncio.ensure_future(self.clear(TwitchClearEvent(channel=CH, msg_id="m4")))
        await asyncio.sleep(0.05)
        self.synth_gate.set()                                   # the reply's voice is ready inside the purge window
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.3)
        self.assertNotIn(("twitch", "Viewer reply here."), self.rt.speeches())
        self.assertEqual(self.rt.onair_lines, [])
        purge_gate.set()
        await clear
        self.assertEqual(purged, [{"channel": CH, "msg_id": "m4"}])
        self.assertEqual(self.rt.onair_lines, [])
        self.assertEqual(list(self.rt.twitch_public_history), [])
        self.assertFalse(self.rt.twitch_replies.has_pending())

    async def test_clear_while_the_ledger_row_is_being_written(self):
        """The reply was voiced and its ledger insert is still on its worker thread when the clear arrives; the
        purge runs first and finds nothing. When the insert lands, the row is purged again."""
        rows: list[dict] = []
        write_gate = asyncio.Event()
        writing = asyncio.Event()

        def purge(channel, *, msg_id="", login="", full_clear=False):
            rows[:] = [r for r in rows if not (full_clear or (msg_id and r["msg_id"] == msg_id)
                                               or (login and r["login"].lower() == login.lower()))]

        async def onair_record(lane, text, *, channel, msg_id="", login=""):
            writing.set()
            await write_gate.wait()                              # the insert is still in flight
            rows.append({"lane": lane, "text": text, "msg_id": msg_id, "login": login})
            return True
        self.rt.onair = SimpleNamespace(purge=purge)
        self.rt.onair_record = onair_record
        await self.callback(mention("say this", 5, login="mallory"))
        self.assertTrue(await wait_for(writing.is_set))
        self.assertIn(("twitch", "Viewer reply here."), self.rt.speeches())
        await self.clear(TwitchClearEvent(channel=CH, msg_id="m5"))
        self.assertEqual(rows, [])                               # the purge ran before the insert
        write_gate.set()
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.2)
        self.assertEqual(rows, [])
        self.assertEqual(list(self.rt.twitch_public_history), [])

    async def test_clear_then_channel_change_while_the_ledger_row_is_being_written(self):
        """Review high #4: the clear's purge ran while the insert was still on its worker thread; then a channel
        change cancelled the reply worker. The insert thread still lands - and the removed reply must still go."""
        rows: list[dict] = []
        write_gate, writing, inserted = threading.Event(), threading.Event(), threading.Event()

        def purge(channel, *, msg_id="", login="", full_clear=False):    # (per channel, like the real ledger)
            rows[:] = [r for r in rows if not (r["channel"] == channel and (
                full_clear or (msg_id and r["msg_id"] == msg_id) or (login and r["login"].lower() == login.lower())))]

        def insert(channel, lane, text, msg_id, login):
            writing.set()
            write_gate.wait(5.0)                                 # a real ledger insert on its worker thread
            rows.append({"channel": channel, "lane": lane, "text": text, "msg_id": msg_id, "login": login})
            inserted.set()

        async def onair_record(lane, text, *, channel, msg_id="", login=""):
            # the task may start after the channel changed: it must still write where the turn started (CH)
            await asyncio.to_thread(insert, channel, lane, text, msg_id, login)   # cancelling never stops it
            return True
        self.rt.onair = SimpleNamespace(purge=purge)
        self.rt.onair_record = onair_record
        await self.callback(mention("say this", 6, login="mallory"))
        self.assertTrue(await wait_for(writing.is_set))
        await self.clear(TwitchClearEvent(channel=CH, msg_id="m6"))
        self.assertEqual(rows, [])                               # the purge ran before the insert
        await self.set_channel("otherchannel")                  # cancels the reply worker
        write_gate.set()
        self.assertTrue(await wait_for(inserted.is_set))          # the insert landed after the worker died
        await asyncio.sleep(0.3)
        self.assertEqual(rows, [])

    async def test_a_clear_of_another_message_keeps_the_row_being_written(self):
        rows: list[dict] = []
        write_gate, writing, inserted = threading.Event(), threading.Event(), threading.Event()
        purges: list[dict] = []

        def purge(channel, *, msg_id="", login="", full_clear=False):
            purges.append({"msg_id": msg_id, "login": login, "full_clear": full_clear})
            rows[:] = [r for r in rows if not (full_clear or (msg_id and r["msg_id"] == msg_id)
                                               or (login and r["login"].lower() == login.lower()))]

        def insert(lane, text, msg_id, login):
            writing.set()
            write_gate.wait(5.0)
            rows.append({"lane": lane, "text": text, "msg_id": msg_id, "login": login})
            inserted.set()

        async def onair_record(lane, text, *, channel, msg_id="", login=""):
            await asyncio.to_thread(insert, lane, text, msg_id, login)
            return True
        self.rt.onair = SimpleNamespace(purge=purge)
        self.rt.onair_record = onair_record
        await self.callback(mention("say this", 8, login="alice"))
        self.assertTrue(await wait_for(writing.is_set))
        await self.clear(TwitchClearEvent(channel=CH, msg_id="m99"))           # somebody else's message
        await self.clear(TwitchClearEvent(channel=CH, login="mallory"))         # somebody else's timeout
        write_gate.set()
        self.assertTrue(await wait_for(inserted.is_set))
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.2)
        self.assertEqual([r["msg_id"] for r in rows], ["m8"])
        self.assertEqual(len(purges), 2)                                         # no purge-again

    async def test_insert_landing_while_the_clear_purge_is_still_running(self):
        """The purge deleted (nothing yet) and is still busy on its thread when the insert lands: the write was
        marked before that purge began, so its row is purged again."""
        rows: list[dict] = []
        write_gate, writing, inserted = threading.Event(), threading.Event(), threading.Event()
        purge_busy, purge_release = threading.Event(), threading.Event()

        def purge(channel, *, msg_id="", login="", full_clear=False):
            rows[:] = [r for r in rows if not (msg_id and r["msg_id"] == msg_id)]
            if not purge_busy.is_set():
                purge_busy.set()
                purge_release.wait(5.0)                          # deleted, still committing

        def insert(lane, text, msg_id, login):
            writing.set()
            write_gate.wait(5.0)
            rows.append({"lane": lane, "text": text, "msg_id": msg_id, "login": login})
            inserted.set()

        async def onair_record(lane, text, *, channel, msg_id="", login=""):
            await asyncio.to_thread(insert, lane, text, msg_id, login)
            return True
        self.rt.onair = SimpleNamespace(purge=purge)
        self.rt.onair_record = onair_record
        await self.callback(mention("say this", 7, login="mallory"))
        self.assertTrue(await wait_for(writing.is_set))
        clear = asyncio.ensure_future(self.clear(TwitchClearEvent(channel=CH, msg_id="m7")))
        self.assertTrue(await wait_for(purge_busy.is_set))
        write_gate.set()
        self.assertTrue(await wait_for(inserted.is_set))
        await asyncio.sleep(0.1)
        purge_release.set()
        await clear
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.2)
        self.assertEqual(rows, [])


    async def test_clear_by_login_drops_that_viewers_queued_mentions(self):
        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})      # the lanes are held: both stay queued
        await asyncio.sleep(0.05)
        await self.callback(mention("say this", 11, login="mallory"))
        await self.callback(mention("hi there", 12, login="alice"))
        self.assertEqual(len(self.rt.twitch_replies.pending), 2)
        await self.clear(TwitchClearEvent(channel=CH, login="Mallory"))
        await ws.send_json({"type": "host_mic", "active": False})
        self.assertTrue(await wait_for(lambda: self.twitch_generations() >= 1))
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.3)
        prompts = [text for lane, text in self.ai.generations if lane == "twitch"]
        self.assertEqual(len(prompts), 1)
        self.assertIn("@alice", prompts[0])
        await ws.close()


class ChannelChangeTests(SuspendedTurnCase):
    async def test_channel_change_during_review_drops_the_old_mention(self):
        """The channel change clears the queue and context, stops public voice (barging the reply in its review)
        and cancels the reply worker before the barged drain can put the old mention back: nothing from the old
        channel is pending, voiced or kept as context on the new one."""
        self.review_gate.clear()
        await self.callback(mention("still there?", 5))
        self.assertTrue(await wait_for(lambda: self.rt._chat_turn is not None))
        await self.set_channel("otherchannel")
        self.review_gate.set()
        await asyncio.sleep(0.3)
        self.assertEqual(list(self.rt.twitch_replies.pending), [])
        self.assertIsNone(self.rt._chat_turn)
        self.assertEqual(self.rt.speeches(), [])
        self.assertFalse(self.rt.twitch_context.has_entries(CH))
        self.assertEqual(self.intake.set_channel.await_args_list[-1].args, ("otherchannel",))

    async def test_channel_change_drops_queued_mentions(self):
        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})
        await asyncio.sleep(0.05)
        await self.callback(mention("queued", 13))
        self.assertTrue(self.rt.twitch_replies.has_pending())
        await self.set_channel("otherchannel")
        await self.set_channel(CH)
        await ws.send_json({"type": "host_mic", "active": False})
        await asyncio.sleep(0.6)
        self.assertEqual(self.twitch_generations(), 0)
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await ws.close()

    async def test_a_to_b_to_a_during_synthesis(self):
        self.synth_gate.clear()
        await self.callback(mention("hello", 6))
        self.assertTrue(await wait_for(lambda: self.twitch_generations() == 1))
        await self.set_channel("otherchannel")
        await self.callback(other("hi from b", 7, "otherchannel"))
        await self.set_channel(CH)
        self.synth_gate.set()
        self.assertTrue(await self.idle())
        await asyncio.sleep(0.3)
        self.assertEqual(self.rt.speeches(), [])                 # neither the A reply nor B's mention is voiced
        self.assertEqual(self.rt.onair_lines, [])
        self.assertEqual(list(self.rt.twitch_public_history), [])
        self.assertFalse(self.rt.twitch_context.has_entries(CH))
        self.assertFalse(self.rt.twitch_replies.has_pending())

    async def test_message_for_another_channel_is_ignored(self):
        await self.callback(other("wrong room", 8, "otherchannel"))
        await asyncio.sleep(0.2)
        self.assertFalse(self.rt.twitch_context.has_entries("otherchannel"))
        self.assertFalse(self.rt.twitch_replies.has_pending())


class ShutdownTests(SuspendedTurnCase):
    async def test_shutdown_with_a_suspended_reply_and_late_callbacks(self):
        self.synth_gate.clear()
        await self.callback(mention("bye?", 9))
        self.assertTrue(await wait_for(lambda: self.twitch_generations() == 1))
        for handler in self.app.on_shutdown:
            await handler(self.app)
        self.intake.close.assert_awaited()
        self.synth_gate.set()
        await self.callback(mention("late message", 10))                # a callback after the transport closed
        await self.intake.on_clear(TwitchClearEvent(channel=CH, full_clear=True))
        await asyncio.sleep(0.4)
        self.assertEqual(self.rt.speeches(), [])
        self.assertEqual(self.rt.onair_lines, [])
        self.assertFalse(self.rt.twitch_replies.has_pending())
        self.assertFalse(self.rt.twitch_context.has_entries(CH))
        self.assertEqual(self.twitch_generations(), 1)


class PluginGameAdapterTests(unittest.TestCase):
    """The ET lookups behind the session's game adapter: forwarded unchanged, absent plugin = safe defaults."""

    def test_absent_plugin(self):
        from modules.twitch_session import PluginGameAdapter
        game = PluginGameAdapter(lambda: None)
        self.assertEqual(game.viewer_options(CH), {})
        self.assertFalse(game.take_suggestion(CH, "a", "m1", "!go A"))
        self.assertIsNone(game.help_game(CH))
        self.assertIsNone(game.narrator_operator())
        game.record_viewer_intent(CH, "a", "m1", "A")
        game.purge_viewer_votes(full_clear=True)

    def test_forwards_to_the_plugin(self):
        from modules.twitch_session import PluginGameAdapter
        calls = []
        plugin = SimpleNamespace(
            viewer_options=lambda ch: {"A": "Bridge"} if ch == CH else {},
            on_twitch_suggestion=lambda *a: calls.append(("suggest", a)) or True,
            record_viewer_intent=lambda *a: calls.append(("intent", a)),
            purge_viewer_votes=lambda **kw: calls.append(("purge", kw)),
            twitch_help_enabled=lambda ch: ch == CH,
            set_operator_narrator=lambda action: {"override": action},
            narrator_status=lambda: {"override": "auto"})
        game = PluginGameAdapter(lambda: plugin)
        self.assertEqual(game.viewer_options(CH), {"A": "Bridge"})
        self.assertTrue(game.take_suggestion(CH, "a", "m1", "!go A"))
        game.record_viewer_intent(CH, "a", "m1", "A")
        game.purge_viewer_votes(msg_id="m1", login="", full_clear=False)
        game.purge_viewer_votes(full_clear=True)
        self.assertIs(game.help_game(CH), plugin)
        self.assertIsNone(game.help_game("elsewhere"))
        self.assertIs(game.narrator_operator(), plugin)
        self.assertEqual(calls, [("suggest", (CH, "a", "m1", "!go A")), ("intent", (CH, "a", "m1", "A")),
                                 ("purge", {"msg_id": "m1", "login": "", "full_clear": False}),
                                 ("purge", {"full_clear": True})])
        self.assertIsNone(PluginGameAdapter(lambda: SimpleNamespace(set_operator_narrator=None)).narrator_operator())


if __name__ == "__main__":
    unittest.main(verbosity=2)
