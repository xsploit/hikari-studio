"""Offline Clear History regression tests. No server, network, credentials or model calls."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from modules import context_notes, server_keys
from modules.ai_companion import AICompanion
from modules.memory_store import MemoryStore
from server import StudioRuntime


class OfflineRuntime:
    clear_conversation = StudioRuntime.clear_conversation
    sync_context_harness = StudioRuntime.sync_context_harness

    def __init__(self, folder: Path) -> None:
        self.memory = MemoryStore(folder, {"embeddingProvider": "local", "autoExtract": False})
        with patch.object(server_keys, "first", return_value=""), patch.object(server_keys, "get", return_value=""):
            self.ai = AICompanion(folder / "audio")
        self.ai.attach_memory(self.memory)
        self.ensure_memory = self.memory.init
        self.onair = None
        self._summarize_notes = AsyncMock(side_effect=AssertionError("unexpected model call"))
        self.config = SimpleNamespace(data={"memory": {"onAirLedger": False, "consolidateFacts": False}})

    def notes(self, enabled: bool) -> None:
        self.config.data["memory"]["notesEnabled"] = enabled
        self.sync_context_harness()
        assert (self.ai.notes is not None) == enabled

    async def close(self) -> None:
        self.notes(False)
        await self.memory.close()
        self._summarize_notes.assert_not_called()


class ClearHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.first = OfflineRuntime(self.root)
        self.addAsyncCleanup(self.first.close)
        await self.first.memory.add_turn("user", "lilac hedgehog")
        await self.first.memory.add_turn("assistant", "hedgehog at the park")
        await self.first.memory.add_fact("Keep this pinned note.", pinned=True)
        notes = context_notes.NotesStore.open(self.root / "context_notes.db")
        try:
            self.assertTrue(notes.apply("private", 1, 1, "Viewer: lilac hedgehog"))
            self.assertTrue(notes.apply("private", 2, 2, "Hikari: hedgehog at the park"))
        finally:
            notes.close()
        self.first.notes(True)
        await self.first.ai.restore_history()
        self.assertIn("hedgehog", self.first.ai.notes.block())

    async def check_erasure(self) -> None:
        rt = self.first
        self.assertEqual(await rt.clear_conversation(), 2)
        self.assertEqual(await rt.memory.recent_turns(), [])
        self.assertEqual(len(rt.memory.pinned_facts()), 1)
        rt.notes(False)
        rt.notes(True)
        self.assertNotIn("hedgehog", str(rt.ai._messages()))
        store = rt.ai.notes.store
        self.assertFalse(store.rollback("private"))
        self.assertEqual(store.floor("private"), 2)
        self.assertFalse(store.apply("private", 2, 2, "Viewer: late hedgehog rewrite"))

    async def test_disabled_notes_cannot_reappear_after_reenable(self):
        self.first.notes(False)
        await self.check_erasure()

    async def test_enabled_notes_and_archive_are_erased_before_success(self):
        await self.check_erasure()

    async def test_notes_erase_error_is_reported_before_transcript_is_lost(self):
        with patch.object(self.first.ai.notes.store, "clear", side_effect=OSError("synthetic failure")):
            with self.assertRaises(OSError):
                await self.first.clear_conversation()
        self.assertEqual(len(await self.first.memory.recent_turns()), 2)

    async def second_build(self) -> OfflineRuntime:
        other = OfflineRuntime(self.root)
        self.addAsyncCleanup(other.close)
        other.notes(True)
        await other.ai.restore_history()
        self.assertIn("hedgehog", str(other.ai._messages()))
        return other

    async def test_second_running_build_drops_cached_prompt_and_interruption(self):
        other = await self.second_build()
        other.ai.record_interruption("hedgehog", "another hedgehog")
        await self.first.clear_conversation()
        await other.ai.begin_turn("new message")
        prompt = str(other.ai._messages())
        self.assertIn("new message", prompt)
        self.assertNotIn("hedgehog", prompt)
        self.assertEqual(other.ai.restored_turns, 0)

    async def test_remote_clear_stops_late_reply(self):
        other = await self.second_build()
        await other.ai.begin_turn("before clear")
        await self.first.clear_conversation()
        await other.ai._finish("a late reply")
        self.assertEqual(other.ai.history, [])
        self.assertEqual(await other.memory.recent_turns(), [])

    async def test_history_snapshot_rejected_if_generation_probe_fails(self):
        rt = self.first
        rt.ai.history.clear()   # simulate a cold start with the same two SQLite rows
        for outcomes in ([0, OSError("unavailable")], [OSError("unavailable"), 0]):
            with patch.object(rt.memory, "history_clear_generation", side_effect=outcomes):
                self.assertEqual(await rt.ai.restore_history(), 0)
                self.assertFalse(rt.ai.history)
        self.assertEqual(await rt.ai.restore_history(), 2)

    async def test_offline_database_does_not_break_private_chat_or_state(self):
        rt = self.first
        rt.profiles = SimpleNamespace(list_profiles=lambda: [])
        rt.full_state = lambda motions, profiles: {"available": True}
        with patch.object(rt.memory, "init", side_effect=OSError("offline")), \
                patch("server._read_motion_index", return_value=[]):
            await rt.ai.begin_turn("Are you there?")
            self.assertEqual(await rt.ai._finish("Still here."), "Still here.")
            self.assertEqual((await StudioRuntime.full_state_async(rt))["available"], True)
            with self.assertRaises(OSError):
                await rt.ai.add_external_turn("user", "please save this")

    async def test_clear_between_user_or_voice_arrival_and_insert(self):
        other = await self.second_build()
        insert = other.memory.add_turn

        async def clear_then_insert(*args, **kwargs):
            await self.first.clear_conversation()
            return await insert(*args, **kwargs)

        with patch.object(other.memory, "add_turn", side_effect=clear_then_insert):
            await other.ai.begin_turn("before clear")
            self.assertFalse(other.ai.history)
            await other.ai.add_external_turn("user", "before clear")
            self.assertFalse(other.ai.history)
        self.assertEqual(await other.memory.recent_turns(), [])

    async def test_remote_clear_between_generation_check_and_insert(self):
        other = await self.second_build()
        await other.ai.begin_turn("before clear")
        insert = other.memory.add_turn

        async def clear_then_insert(*args, **kwargs):
            await self.first.clear_conversation()
            return await insert(*args, **kwargs)

        with patch.object(other.memory, "add_turn", side_effect=clear_then_insert):
            await other.ai._finish("a late reply")
        self.assertEqual(other.ai.history, [])
        self.assertEqual(await other.memory.recent_turns(), [])

    async def test_remote_clear_before_generation_aborts_without_contacting_model(self):
        other = await self.second_build()
        turn = await other.ai.begin_turn("before clear")
        await self.first.clear_conversation()
        with patch.object(other.ai, "_llm_request", side_effect=AssertionError("unexpected model request")) as req:
            self.assertEqual(await other.ai.generate_reply("before clear", turn=turn), "")
            req.assert_not_called()
        self.assertFalse(other.ai.history)


if __name__ == "__main__":
    unittest.main()
