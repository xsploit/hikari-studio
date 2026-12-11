"""Fact consolidation (modules/memory_consolidation.py): offline, temp SQLite, a scripted model.

    python -m unittest tests.test_memory_consolidation
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core.config import sanitize_memory_patch  # noqa: E402
from modules import memory_consolidation as mc  # noqa: E402
from modules.memory_store import MemoryStore  # noqa: E402

CAT_LINE = "ugh luna knocked my coffee off the desk again"
JOB_LINE = "yeah i do night shifts at the warehouse so i sleep till like two"


def reply(*memories: dict) -> str:
    return json.dumps({"memories": list(memories)})


class ScriptedModel:
    """Returns the queued replies in order and records every prompt it was given."""

    def __init__(self, *replies: str | BaseException) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        r = self.replies.pop(0) if self.replies else reply()
        if isinstance(r, BaseException):
            raise r
        return r


class ParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.win = [mc.Turn(1, "user", CAT_LINE, 100.0), mc.Turn(2, "assistant", "[happy] Luna is my hero!", 101.0),
                    mc.Turn(3, "user", JOB_LINE, 102.0)]

    def test_verbatim_viewer_quote_is_kept_and_bound_to_its_line(self) -> None:
        raw = "```json\n" + reply({"category": "fact", "text": "The viewer works night shifts at a warehouse.",
                                   "evidence": "i do night shifts at the warehouse"}) + "\n```"
        got, rejected = mc.parse_candidates(raw, self.win, set())
        self.assertEqual(rejected, 0)
        self.assertEqual([(c.turn_id, c.ts) for c in got], [(3, 102.0)])

    def test_invented_or_hikari_evidence_is_rejected(self) -> None:
        raw = reply({"category": "fact", "text": "The viewer has a dog.", "evidence": "my dog rex"},
                    {"category": "fact", "text": "The viewer's cat is a hero.", "evidence": "Luna is my hero"},
                    {"category": "fact", "text": "The viewer said something.", "evidence": "a"})
        got, rejected = mc.parse_candidates(raw, self.win, set())
        self.assertEqual((got, rejected), ([], 3))

    def test_supersedes_only_names_an_offered_memory(self) -> None:
        item = {"category": "fact", "text": "The viewer's cat is Luna.", "evidence": "luna knocked my coffee"}
        got, _ = mc.parse_candidates(reply(dict(item, supersedes="abc")), self.win, {"xyz"})
        self.assertEqual(got[0].supersedes, "")
        got, _ = mc.parse_candidates(reply(dict(item, supersedes="xyz")), self.win, {"xyz"})
        self.assertEqual(got[0].supersedes, "xyz")

    def test_garbage_and_thinking_wrappers(self) -> None:
        self.assertEqual(mc.parse_candidates("no json here", self.win, set()), ([], 0))
        raw = "<think>{\"memories\": [1]}</think>" + reply({"category": "pet", "text": "The viewer has a cat named Luna.",
                                                             "evidence": CAT_LINE.upper()})
        got, _ = mc.parse_candidates(raw, self.win, set())
        self.assertEqual([(c.category, c.turn_id) for c in got], [("fact", 1)])   # unknown category -> fact

    def test_windows_split_by_size_and_keep_order(self) -> None:
        turns = [mc.Turn(i, "user", "x" * 100, 0.0) for i in range(1, 21)]
        wins = mc.windows(turns, max_chars=500)
        self.assertEqual([t.id for w in wins for t in w], list(range(1, 21)))
        self.assertTrue(all(sum(len(t.text) + 24 for t in w) <= 500 for w in wins))


class ConsolidatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.td.name), {"embeddingProvider": "local"})

    async def asyncTearDown(self) -> None:
        await self.store.close()
        self.td.cleanup()

    async def talk(self, *lines: tuple[str, str]) -> None:
        for role, text in lines:
            await self.store.add_turn(role, text, "voice")

    async def test_casual_voice_lines_the_rules_miss_are_learned(self) -> None:
        await self.talk(("user", CAT_LINE), ("assistant", "Oh no, poor coffee!"), ("user", JOB_LINE))
        self.assertEqual(await self.store.list_facts(), [])          # the per-line rules catch neither line
        model = ScriptedModel(reply(
            {"category": "fact", "text": "The viewer has a cat named Luna.", "evidence": "luna knocked my coffee"},
            {"category": "fact", "text": "The viewer works night shifts at a warehouse.", "evidence": "night shifts"}))
        report = await mc.FactConsolidator(self.store, model).run()
        self.assertEqual(report.error, "")
        facts = {f["text"]: f for f in await self.store.list_facts()}
        self.assertEqual(set(facts), {"The viewer has a cat named Luna.", "The viewer works night shifts at a warehouse."})
        self.assertTrue(all(f["source"] == "consolidation" for f in facts.values()))
        self.assertEqual(await self.store.consolidated_through_id(), 3)

    async def test_nothing_new_means_no_model_call(self) -> None:
        await self.talk(("user", CAT_LINE))
        model = ScriptedModel(reply())
        c = mc.FactConsolidator(self.store, model)
        await c.run()
        await c.run()
        self.assertEqual(len(model.prompts), 1)
        await self.talk(("user", JOB_LINE))
        await c.run()
        self.assertEqual(len(model.prompts), 2)
        self.assertNotIn(CAT_LINE, model.prompts[1])                 # only the new stretch is read again

    async def test_failed_call_keeps_the_watermark_for_a_retry(self) -> None:
        await self.talk(("user", CAT_LINE))
        report = await mc.FactConsolidator(self.store, ScriptedModel(ConnectionError("down"))).run()
        self.assertIn("ConnectionError", report.error)
        self.assertEqual(await self.store.consolidated_through_id(), 0)

    async def test_dry_run_writes_nothing(self) -> None:
        await self.talk(("user", CAT_LINE))
        model = ScriptedModel(reply({"category": "fact", "text": "The viewer has a cat named Luna.",
                                     "evidence": "luna"}))
        report = await mc.FactConsolidator(self.store, model).run(dry_run=True)
        self.assertEqual(len(report.added), 1)
        self.assertEqual((await self.store.list_facts(), await self.store.consolidated_through_id()), ([], 0))

    async def test_existing_memory_is_offered_and_a_repeat_is_not_duplicated(self) -> None:
        await self.store.add_fact("The viewer has a cat named Luna.", "fact")
        await self.talk(("user", CAT_LINE))
        model = ScriptedModel(reply({"category": "fact", "text": "The viewer has a cat named Luna.",
                                     "evidence": "luna knocked"}))
        await mc.FactConsolidator(self.store, model).run()
        self.assertIn("The viewer has a cat named Luna.", model.prompts[0])
        self.assertEqual(len(await self.store.list_facts()), 1)

    async def test_old_public_twitch_rows_never_reach_the_model(self) -> None:
        await self.talk(("user", "Twitch viewer @somechatter: hi hikari i live in ohio"), ("user", CAT_LINE))
        db = sqlite3.connect(str(Path(self.td.name) / "hikari_memory.db"))
        first = db.execute("SELECT min(id) FROM conversation_turns").fetchone()[0]
        db.close()
        self.store.update_config({"legacyPublicThroughId": first})
        model = ScriptedModel(reply())
        await mc.FactConsolidator(self.store, model).run()
        self.assertNotIn("ohio", model.prompts[0])
        self.assertIn(CAT_LINE, model.prompts[0])

    async def test_new_turns_restart_the_idle_timer_and_close_cancels_it(self) -> None:
        model = ScriptedModel(reply())
        c = mc.FactConsolidator(self.store, model, idle_sec=0.15)
        self.store.consolidator = c
        await self.talk(("user", CAT_LINE))
        await asyncio.sleep(0.08)
        await self.talk(("user", JOB_LINE))                         # restarts the timer
        await asyncio.sleep(0.08)
        self.assertEqual(model.prompts, [])
        await asyncio.sleep(0.15)
        self.assertEqual(len(model.prompts), 1)
        self.assertIn(JOB_LINE, model.prompts[0])
        c.kick()
        self.assertTrue(c.status()["pending"])
        await self.store.close()
        self.assertFalse(c.status()["pending"])

    async def test_config_switch_is_a_strict_boolean(self) -> None:
        self.assertEqual(sanitize_memory_patch({"consolidateFacts": False}).get("consolidateFacts"), False)
        self.assertNotIn("consolidateFacts", sanitize_memory_patch({"consolidateFacts": "no"}))


if __name__ == "__main__":
    unittest.main()
