"""Frozen-safe root path resolution for dev (`python server.py`) and compiled (`hikari-server.exe`) runs."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def studio_root() -> Path:
    if os.environ.get("HIKARI_STUDIO_DIR"):
        return Path(os.environ["HIKARI_STUDIO_DIR"]).resolve()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        return exe_dir.parent if (exe_dir.parent / "web").is_dir() else exe_dir
    return Path(__file__).resolve().parents[1]


def memory_root() -> Path:
    """Hikari's memory folder, shared by every build on this machine (dev checkout, packaged builds, copies).

    Before this, each build kept data/memory inside its own folder, so switching builds started her from a blank
    memory. HIKARI_MEMORY_DIR overrides it: test harnesses and throwaway builds that start a real Studio should
    point it at a temp folder, so they never write into the owner's memory."""
    if os.environ.get("HIKARI_MEMORY_DIR"):
        return Path(os.environ["HIKARI_MEMORY_DIR"]).resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "HikariStudio" / "memory"
    base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "hikari-studio" / "memory"
