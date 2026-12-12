"""One shared memory for every build (core.paths.memory_root + modules.memory_home). Offline, temp folders only.

    py -3.13 tests/test_memory_home.py
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core.paths import memory_root  # noqa: E402
from modules import memory_home  # noqa: E402
from modules.memory_store import MemoryStore  # noqa: E402


async def make_memory(folder: Path, *turns: tuple[str, str], fact: str = "") -> None:
    store = MemoryStore(folder, {"embeddingProvider": "local", "autoExtract": False})
    await store.init()                                   # the DB file exists even with nothing in it
    for role, text in turns:
        await store.add_turn(role, text, "voice", extract=False)
    if fact:
        await store.add_fact(fact)
    await store.close()


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class AdoptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        self.shared, self.old = root / "shared", root / "build" / "data" / "memory"

    async def asyncTearDown(self) -> None:
        self.td.cleanup()

    async def test_a_build_with_real_chats_is_adopted_and_its_copy_is_left_alone(self) -> None:
        await make_memory(self.old, ("user", "hey hikari"), ("assistant", "hi!"))
        before = digest(self.old / "hikari_memory.db")
        self.assertTrue(memory_home.adopt(self.shared, self.old).startswith("adopted"))
        self.assertEqual(memory_home.private_content(self.shared / "hikari_memory.db"), 2)
        self.assertEqual(digest(self.old / "hikari_memory.db"), before)
        self.assertIn(str(self.old), (self.shared / "adopted_from.txt").read_text(encoding="utf-8"))

    async def test_an_empty_build_adopts_nothing(self) -> None:
        await make_memory(self.old)
        self.assertEqual(memory_home.adopt(self.shared, self.old), "nothing private to adopt")
        self.assertFalse((self.shared / "hikari_memory.db").exists())

    async def test_a_twitch_only_build_is_not_personal_memory(self) -> None:
        await make_memory(self.old, ("user", "Twitch viewer @bob: hi"), ("assistant", "hi bob"))
        self.assertEqual(memory_home.adopt(self.shared, self.old), "nothing private to adopt")

    async def test_a_shared_memory_in_use_is_never_replaced(self) -> None:
        await make_memory(self.shared, fact="The viewer has a cat named Luna.")
        await make_memory(self.old, ("user", "hey hikari"))
        before = digest(self.shared / "hikari_memory.db")
        self.assertEqual(memory_home.adopt(self.shared, self.old), "shared memory already in use")
        self.assertEqual(digest(self.shared / "hikari_memory.db"), before)

    async def test_an_empty_shared_memory_made_by_a_test_build_gives_way_and_is_kept_aside(self) -> None:
        await make_memory(self.shared)                     # a throwaway build started first
        await make_memory(self.old, ("user", "hey hikari"), fact="The viewer likes tea.")
        self.assertTrue(memory_home.adopt(self.shared, self.old).startswith("adopted"))
        self.assertEqual(memory_home.private_content(self.shared / "hikari_memory.db"), 2)
        self.assertTrue(list(self.shared.glob("hikari_memory.db.replaced-*")))

    async def test_old_public_rows_below_the_watermark_do_not_count(self) -> None:
        await make_memory(self.old, ("user", "a viewer line stored before the prefix existed"))
        self.assertEqual(memory_home.adopt(self.shared, self.old, legacy_public_through_id=1),
                         "nothing private to adopt")

    async def test_the_other_memory_files_come_along(self) -> None:
        await make_memory(self.old, ("user", "hey hikari"))
        c = sqlite3.connect(str(self.old / "onair_ledger.db"))
        c.execute("CREATE TABLE t (x)")
        c.commit()
        c.close()
        memory_home.adopt(self.shared, self.old)
        self.assertTrue((self.shared / "onair_ledger.db").is_file())

    async def test_older_build_erases_are_preserved(self) -> None:
        await make_memory(self.old, fact="An old fact.")
        for evidence in ("adoption", "sequence"):
            with self.subTest(evidence=evidence):
                shared = self.shared / evidence
                if evidence == "adoption":
                    self.assertTrue(memory_home.adopt(shared, self.old).startswith("adopted"))
                else:
                    await make_memory(shared, ("user", "one private turn"))
                db = shared / "hikari_memory.db"
                c = sqlite3.connect(db)
                c.execute("DELETE FROM facts")     # old builds did not set a deletion marker
                c.execute("DELETE FROM conversation_turns")
                c.commit()
                c.close()
                self.assertEqual(memory_home.adopt(shared, self.old), "shared memory already in use")
                self.assertEqual(memory_home.private_content(db), 0)

    async def test_explicit_erase_blocks_first_adoption_even_without_a_transcript(self) -> None:
        await make_memory(self.old, ("user", "an old private message"))
        for action in ("clear", "forget"):
            with self.subTest(action=action):
                shared = self.shared / action
                s = MemoryStore(shared, {"embeddingProvider": "local"})
                try:
                    if action == "clear":
                        self.assertEqual(await s.clear_turns(), 0)
                    else:
                        fact = await s.add_fact("An unwanted fact.")
                        self.assertTrue(await s.delete_fact(fact["id"]))
                finally:
                    await s.close()
                self.assertEqual(memory_home.adopt(shared, self.old), "shared memory already in use")
                self.assertEqual(memory_home.private_content(shared / "hikari_memory.db"), 0)

    async def test_existing_ledger_is_untouched_on_first_adoption(self) -> None:
        await make_memory(self.old, ("user", "private chat"))
        await make_memory(self.shared)
        for folder, label in ((self.old, "old"), (self.shared, "current")):
            c = sqlite3.connect(folder / "onair_ledger.db")
            c.execute("CREATE TABLE onair_ledger(text)")
            c.execute("INSERT INTO onair_ledger VALUES (?)", (label,))
            c.commit()
            c.close()
        ledger = self.shared / "onair_ledger.db"
        before = digest(ledger)
        self.assertTrue(memory_home.adopt(self.shared, self.old).startswith("adopted"))
        self.assertEqual(digest(ledger), before)

    async def test_unreadable_shared_database_is_never_replaced(self) -> None:
        await make_memory(self.old, ("user", "private chat"))
        self.shared.mkdir()
        db = self.shared / "hikari_memory.db"
        db.write_bytes(b"unreadable database")
        before = digest(db)
        self.assertIn("unreadable", memory_home.adopt(self.shared, self.old))
        self.assertEqual(digest(db), before)


class RootTests(unittest.TestCase):
    def test_env_override_and_default_outside_any_build(self) -> None:
        with mock.patch.dict(os.environ, {"HIKARI_MEMORY_DIR": str(Path(tempfile.gettempdir()) / "hk-mem")}):
            self.assertEqual(memory_root(), (Path(tempfile.gettempdir()) / "hk-mem").resolve())
        with mock.patch.dict(os.environ, {"HIKARI_MEMORY_DIR": ""}):
            self.assertNotIn(str(HERE), str(memory_root()))


if __name__ == "__main__":
    unittest.main()
