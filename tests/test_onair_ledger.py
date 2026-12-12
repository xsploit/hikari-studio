"""Isolated public memory replay. No live game, Twitch, model, or Studio server."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.match_result import DEDUP_KEYS, RoundResultFeed, parse_round_results
from modules.onair_ledger import BLOCK_MAX_CHARS, LINES_MAX, RESULTS_MAX, OnAirLedger
from modules.public_sink import ModeEpochs, PublicSink


def event(ms: int) -> str:
    return f"{ms} HIKARI_EVENT round_result time=3000 map=goldrush w=1 winner=2 team=2\n"


class OnAirTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "onair_ledger.db"

    def ledger(self):
        db = OnAirLedger.open(self.path)
        self.addCleanup(db.close)
        return db

    def test_migrate_and_reopen_preserves_rows_and_unkeyed_retries_are_short_lived(self):
        old = sqlite3.connect(self.path)
        old.execute("CREATE TABLE onair_ledger(id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT, "
                    "kind TEXT, text TEXT, ts REAL, src_msg_id TEXT DEFAULT '', src_login_hash TEXT DEFAULT '')")
        old.execute("INSERT INTO onair_ledger(channel,kind,text,ts) VALUES ('ch','round_result','Map won',1)")
        old.commit()
        old.close()
        db = self.ledger()
        self.assertTrue(db.record_result("ch", "Different", ts=2))
        self.assertFalse(db.record_result("ch", "Map won", ts=3))
        self.assertTrue(db.record_result("ch", "Map won", ts=22001))
        self.assertTrue(db.record_result("ch", "Map won", result_key="third", ts=22002))
        db.close()
        reopened = self.ledger()
        self.assertFalse(reopened.record_result("ch", "Changed wording", result_key="third", ts=22003))
        self.assertEqual(reopened.render("ch", now=22004).count("Map won"), 3)

    def test_round_ids_survive_interleaved_results_and_are_channel_local(self):
        db = self.ledger()
        for key in ("one", "two"):
            self.assertTrue(db.record_result("ch", "Map won", result_key=key, ts=1))
        for i in range(RESULTS_MAX + 2):
            self.assertTrue(db.record_result("ch", f"Action {i}", ts=2))
        self.assertFalse(db.record_result("ch", "Map won", result_key="one", ts=3))
        self.assertTrue(db.record_result("other", "Map won", result_key="one", ts=3))
        for i in range(DEDUP_KEYS + 2):
            self.assertTrue(db.record_result("ch", f"Game {i}", result_key=f"result-{i}", ts=4))
        self.assertEqual(db.count("ch")["round_result"], DEDUP_KEYS + RESULTS_MAX)
        self.assertEqual(db.render("ch", now=5).count("Game "), RESULTS_MAX)
        self.assertNotIn("result-", db.render("ch", now=5))

    def test_broadcast_replies_and_map_survive_commentary_and_restart(self):
        db = self.ledger()
        db.record_line("ch", "reply", "Morning @viewer", src_login="viewer", src_msg_id="id", ts=0)
        db.record_result("ch", "Map won", ts=0)
        for i in range(100):
            db.record_line("ch", "commentary", f"Narration {i}", ts=100*i)
        db.close()
        db = self.ledger()
        now = 6.5 * 3600
        self.assertEqual(db.count("ch"), {"reply": 1, "commentary": LINES_MAX, "round_result": 1})
        twitch = db.render("ch", now=now, kinds=("reply",))
        self.assertIn("Morning a viewer", twitch)
        self.assertIn("Map won", twitch)
        self.assertNotIn("Narration", twitch)
        self.assertNotIn("@viewer", twitch)
        narrator = db.render("ch", now=now, kinds=())
        self.assertIn("Map won", narrator)
        self.assertNotIn("Morning", narrator)
        self.assertEqual(db.render("other", now=now), "")
        self.assertEqual(db.render("ch", now=9 * 3600), "")
        self.assertEqual(db.purge("ch", login="VIEWER"), 1)
        self.assertNotIn("Morning", db.render("ch", now=now))
        for i in range(2 * LINES_MAX):
            db.record_line("ch", "reply", f"reply-{i} " + "x"*300, ts=now)
        self.assertEqual(db.count("ch")["reply"], LINES_MAX)
        self.assertLessEqual(len(db.render("ch", now=now)), BLOCK_MAX_CHARS)

    def test_oversized_tail_cannot_reannounce_old_rounds_as_new(self):
        log = self.path.with_name("game.log")
        log.write_text("".join(event(ms) for ms in range(DEDUP_KEYS + 16)))
        feed = RoundResultFeed(log)
        self.assertIsNone(feed.poll())
        self.assertIsNone(feed.poll())
        with log.open("a") as stream:
            stream.write(event(5000))
        self.assertEqual(feed.poll().server_ms, 5000)
        self.assertIsNone(RoundResultFeed(log).poll())

    def test_feed_survives_long_broadcast_and_replayed_log(self):
        clock = [1.0]
        log = self.path.with_name("game.log")
        log.write_text("init\n")
        feed = RoundResultFeed(log, clock=lambda: clock[0])
        self.assertIsNone(feed.poll())
        log.write_text(event(1000))
        first = feed.poll()
        clock[0] += 6.5 * 3600
        reopened = RoundResultFeed(log, clock=lambda: clock[0])
        self.assertEqual(reopened.current(), first)
        self.assertIsNone(reopened.poll())
        log.write_text(event(1000) + event(2000))
        second = reopened.poll()
        self.assertEqual(first.sentence(), second.sentence())
        self.assertNotEqual(first.key, second.key)


class PublicWriterTests(unittest.IsolatedAsyncioTestCase):
    async def test_et_to_studio_to_sink_to_sqlite(self):
        from plugins.etlegacy_game import EtLegacyGamePlugin
        from server import StudioRuntime

        ledger = OnAirLedger(sqlite3.connect(":memory:", check_same_thread=False))
        self.addCleanup(ledger.close)
        rt = StudioRuntime.__new__(StudioRuntime)
        pending = []
        rt.spawn = pending.append
        rt.onair = ledger
        rt.onair_channel = lambda: "ch"
        rt.receipts = Mock()
        rt.sink = PublicSink(ModeEpochs("personal"), write=Mock(), write_fact=rt.onair_record_fact)
        plugin = SimpleNamespace(studio=rt, _narrator_enabled=lambda: False)
        first, second = parse_round_results(event(1000) + event(2000))
        for result in (first, second, first):
            self.assertFalse(EtLegacyGamePlugin._announce_round_result(plugin, result))
        rt.record_round_result("Unkeyed plugin action")
        self.assertEqual([await task for task in pending], [True, True, False, True])
        self.assertEqual(ledger.render("ch").count(first.sentence()), 2)
        self.assertNotIn(first.key, ledger.render("ch"))
        legacy = []
        plugin.studio = SimpleNamespace(record_round_result=legacy.append)
        EtLegacyGamePlugin._announce_round_result(plugin, first)
        self.assertEqual(legacy, [first.sentence()])
        class Uninspectable:
            @property
            def __signature__(self):
                raise ValueError("no signature")

            def __call__(self, text):
                legacy.append(text)

        plugin.studio.record_round_result = Uninspectable()
        EtLegacyGamePlugin._announce_round_result(plugin, second)
        self.assertEqual(legacy, [first.sentence(), second.sentence()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
