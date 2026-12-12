"""Offline reproduction of the memory review. No services or real user data."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.memory_consolidation import FactConsolidator
from modules.memory_store import MemoryStore


class SharedMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = await self.open()

    async def open(self, **cfg):
        store = MemoryStore(self.root, {"embeddingProvider": "local", "triage": "off", **cfg})
        await store.init()
        self.addAsyncCleanup(store.close)
        return store

    async def test_peer_refreshes_private_prompt_add_pin_delete_and_clear(self):
        a, b = self.a, await self.open()
        await a.add_turn("user", "Today I went for a walk.", extract=False)
        f = await a.add_fact("The aquarium has a purple coral garden.")
        self.assertIn(f["id"], (await b.build_prompt_context("aquarium")).card_ids)
        await b.set_pinned(f["id"], True)
        self.assertIn(f["id"], (await a.build_prompt_context("hello")).pinned_ids)
        await a.delete_fact(f["id"])
        self.assertEqual(await b.recall("aquarium"), [])
        self.assertNotIn("purple", (await b.build_prompt_context("hello")).pinned)
        self.assertEqual(await b.list_facts(), [])
        before = await b.history_clear_generation()
        await a.clear_turns()
        self.assertGreater(await b.history_clear_generation(), before)
        self.assertEqual((await b.status())["conversationTurns"], 0)

    async def test_forget_before_consolidation_is_durable_but_allows_relearning(self):
        line = "I love lavender macarons."
        turn = await self.a.add_turn("user", line)
        fid, = turn["extracted"]
        await self.a.delete_fact(fid)
        self.assertFalse((await self.a.status())["lastExtracted"])
        await self.a.close()
        b = await self.open()

        async def model(system, user):
            return json.dumps({"memories": [{"turn": turn["id"], "evidence": line,
                                              "text": "The viewer enjoys lavender macarons."}]})
        run = await FactConsolidator(b, model).run()
        self.assertFalse(run.error)
        self.assertEqual(await b.list_facts(), [])
        self.assertTrue((await b.add_turn("user", line))["extracted"])

    async def test_cleared_source_cannot_commit_even_if_model_is_in_flight(self):
        b = await self.open()
        line = "My ferry project is called Sunshine."
        turn = await self.a.add_turn("user", line, extract=False)

        async def model(system, user):
            await b.clear_turns()
            return json.dumps({"memories": [{"turn": turn["id"], "text": "Ferry project Sunshine.",
                                             "evidence": line}]})
        run = await FactConsolidator(self.a, model).run()
        self.assertFalse(run.error)
        self.assertEqual(await self.a.list_facts(), [])
        self.assertEqual(await b.history_messages(), [])

    async def test_no_stale_or_automatic_replacement_of_pins(self):
        now = time.time()
        for pin in (True, False):
            f = await self.a.add_fact(f"Current studio shade {pin} is purple.", pinned=pin, ts=now)
            old = {"text": f"Current studio shade {pin} is green.", "supersedes": f["id"], "source": "consolidation"}
            self.assertEqual(await self.a.remember([old], ts=now - 500), [])
            if pin:
                self.assertEqual(await self.a.remember([old], ts=now + 500), [])
            await self.a.remember([{"text": f["text"]}], ts=now - 500)
            cur = next(item for item in await self.a.list_facts() if item["id"] == f["id"])
            self.assertEqual(cur["updatedAt"], now)
        newer = await self.a.remember([old], ts=now + 1000)
        self.assertEqual(newer[0]["supersedes"], f["id"])

    async def test_deleted_while_reconsidering_never_reaches_prompt(self):
        b = await self.open()
        f = await self.a.add_fact("The studio theme is hibiscus.")
        async def reconsider(query, facts, **kwargs):
            await b.delete_fact(f["id"])
            return facts
        ctx = await self.a.build_prompt_context("hibiscus", reconsider=reconsider)
        self.assertNotIn("hibiscus", ctx.dynamic)
        self.assertNotIn(f["id"], ctx.card_ids)

    async def test_minilm_reindexes_locally_even_after_restart(self):
        from unittest.mock import patch
        from modules import local_embeddings
        f = await self.a.add_fact("The viewer rides a bicycle.")
        await self.a.close()
        with patch.object(local_embeddings, "available", return_value=True), \
                patch.object(local_embeddings, "embed", side_effect=lambda texts: [[1., 0.]] * len(texts)) as embed:
            b = await self.open(embeddingProvider="minilm")
            await b.drain()
            self.assertEqual((await b.status())["vectorFacts"], 1)
            self.assertIn(f["id"], (await b.build_prompt_context("What about cycling?")).card_ids)
            await b.close()
            embed.reset_mock()
            c = await self.open(embeddingProvider="minilm")
            await c.drain()
            self.assertEqual((await c.status())["vectorFacts"], 1)
            embed.assert_not_called()
            c.update_config({"embeddingProvider": "local"})
            self.assertFalse(await c.recall("What about cycling?"))
            embed.assert_not_called()

    async def test_minilm_never_falls_through_to_hosted(self):
        from unittest.mock import AsyncMock, Mock, patch
        from modules import local_embeddings
        gateway = Mock(configured=True, cfg={}, embed=AsyncMock())
        self.a.gateway = gateway
        self.a.update_config({"embeddingProvider": "minilm"})
        with patch.object(local_embeddings, "available", return_value=True), \
                patch.object(local_embeddings, "embed", side_effect=ValueError("checksum")):
            f = await self.a.add_fact("A small violet piano.")
            await self.a.drain()
            self.assertIn(f["id"], (await self.a.build_prompt_context("violet")).card_ids)
            self.assertEqual((await self.a.status())["embeddingProvider"], "local")
            gateway.embed.assert_not_awaited()

    async def test_live_edits_survive_concurrent_embedding(self):
        from unittest.mock import patch
        from modules import local_embeddings
        f = await self.a.add_fact("The viewer likes swimming.")
        entered, resume = asyncio.Event(), asyncio.Event()
        async def pause(texts):
            entered.set()
            await resume.wait()
            return [[1., 0.]] * len(texts)
        with patch.object(local_embeddings, "available", return_value=True), \
                patch.object(local_embeddings, "embed", side_effect=pause):
            b = await self.open(embeddingProvider="minilm")
            await asyncio.wait_for(entered.wait(), 2)
            await self.a.delete_fact(f["id"])
            resume.set()
            await b.drain()
            self.assertFalse(await b.list_facts())
            self.assertEqual((await b.status())["vectorFacts"], 0)

if __name__ == "__main__":
    unittest.main()
