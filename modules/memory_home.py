"""One memory for every build: adopt an existing per-build memory folder into the shared one, once.

Every build used to keep its own data/memory, so each new build started Hikari from a blank memory. The shared
folder (core.paths.memory_root) replaces that. On startup a build offers its own old folder:

  * The shared memory is only ever REPLACED when it holds nothing private yet (no private conversation turn,
    no fact). A test build that started first and created an empty shared memory never blocks the real one.
  * A folder is only adopted when it holds something private. Old public Twitch rows don't count, so a stream
    test build's chat log never becomes her personal memory.
  * Copies use SQLite's backup API (consistent even with a WAL), never a file copy. The source is only read.
  * The replaced shared files are moved aside, never deleted, and adopted_from.txt records the source.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
import time

from modules.turn_context import quarantined_ids

DB_FILES = ("hikari_memory.db", "onair_ledger.db", "context_notes.db")


def private_content(db: Path, legacy_public_through_id: int = 0) -> int:
    """Private turns + facts in one memory DB (0 when missing or unreadable). Read-only."""
    if not db.is_file():
        return 0
    try:
        c = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=5.0)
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
    s = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=5.0)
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
    if private_content(src, legacy_public_through_id) == 0:
        return "nothing private to adopt"
    if private_content(shared / "hikari_memory.db") > 0:
        return "shared memory already in use"
    shared.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in DB_FILES:
        for suffix in ("", "-wal", "-shm"):
            old = shared / (name + suffix)
            if old.exists():
                old.replace(shared / f"{name}{suffix}.replaced-{stamp}")
        if (legacy / name).is_file():
            _backup(legacy / name, shared / name)
    (shared / "adopted_from.txt").write_text(f"{legacy}\n{time.ctime()}\n", encoding="utf-8")
    return f"adopted {legacy}"
