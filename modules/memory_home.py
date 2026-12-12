"""One memory for every build: adopt an existing per-build memory folder into the shared one, once.

Every build used to keep its own data/memory, so each new build started Hikari from a blank memory. The shared
folder (core.paths.memory_root) replaces that. On startup a build offers its own old folder:

  * Only an unused shared memory can be replaced. An explicit deletion or a previous adoption is final,
    even if no rows remain. A test build that merely initialized an empty memory doesn't block adoption.
  * A shared public ledger belongs to the shared build and is never replaced by an older one.
  * A folder is only adopted when it holds something private. Old public Twitch rows don't count, so a stream
    test build's chat log never becomes her personal memory.
  * Copies use SQLite's backup API (consistent even with a WAL), never a file copy. The source is only read.
  * The replaced shared files are moved aside, never deleted, and adopted_from.txt records the source.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
import time
from contextlib import closing

from modules.turn_context import quarantined_ids

DB_FILES = ("hikari_memory.db", "onair_ledger.db", "context_notes.db")


def _readonly(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)


def _shared_used(shared: Path) -> bool:
    """Fail closed if a shared DB is unreadable. An unreadable DB is not proof of an unused one."""
    if (shared / "adopted_from.txt").exists():
        return True
    db = shared / "hikari_memory.db"
    if db.exists():
        with closing(_readonly(db)) as c:
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "meta" in tables and c.execute(
                    "SELECT 1 FROM meta WHERE key='legacy_import_blocked' AND value='1'").fetchone():
                return True
            # Pre-marker versions also left the high-water ID after Clear History.
            if "sqlite_sequence" in tables and c.execute(
                    "SELECT 1 FROM sqlite_sequence WHERE name='conversation_turns' AND seq > 0").fetchone():
                return True
            for table in ("conversation_turns", "facts", "companion_notes"):
                if table in tables and c.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    return True
    notes = shared / "context_notes.db"
    if notes.exists():
        with closing(_readonly(notes)) as c:
            for table in ("conversation_notes", "conversation_notes_history", "conversation_notes_floor"):
                if c.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    return True
    return False


def private_content(db: Path, legacy_public_through_id: int = 0) -> int:
    """Private turns + facts in one memory DB (0 when missing or unreadable). Read-only."""
    if not db.is_file():
        return 0
    try:
        c = _readonly(db)
    except sqlite3.Error:
        return 0
    try:
        n = 0
        try:
            heads = c.execute("SELECT id, role, substr(ltrim(text), 1, 15) FROM conversation_turns ORDER BY id").fetchall()
            bad = quarantined_ids(heads, legacy_public_through_id, head_known=True)
            n += sum(1 for rid, _r, _t in heads if rid not in bad)
        except sqlite3.Error:
            pass
        try:
            n += int(c.execute("SELECT COUNT(*) FROM facts WHERE COALESCE(superseded_by, '')=''").fetchone()[0])
        except sqlite3.Error:
            pass
        return n
    finally:
        c.close()


def _backup(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".adopting")
    tmp.unlink(missing_ok=True)
    s = _readonly(src)
    d = sqlite3.connect(str(tmp))
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()
    tmp.replace(dst)


def adopt(shared: Path, legacy: Path, legacy_public_through_id: int = 0) -> str:
    """Adopt `legacy` into `shared` when the rules above allow it. Returns what happened, for the startup log."""
    shared, legacy = Path(shared), Path(legacy)
    if legacy.resolve() == shared.resolve():
        return "same folder"
    src = legacy / "hikari_memory.db"
    try:
        if _shared_used(shared):
            return "shared memory already in use"
    except (sqlite3.Error, OSError):
        return "shared memory unreadable; adoption skipped"
    if private_content(src, legacy_public_through_id) == 0:
        return "nothing private to adopt"
    shared.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in DB_FILES:
        if name == "onair_ledger.db" and (shared / name).exists():
            continue
        if not (legacy / name).is_file():
            continue
        for suffix in ("", "-wal", "-shm"):
            old = shared / (name + suffix)
            if old.exists():
                old.replace(shared / f"{name}{suffix}.replaced-{stamp}")
        _backup(legacy / name, shared / name)
    (shared / "adopted_from.txt").write_text(f"{legacy}\n{time.ctime()}\n", encoding="utf-8")
    return f"adopted {legacy}"
