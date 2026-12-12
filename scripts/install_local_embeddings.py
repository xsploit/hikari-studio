"""Explicit one-time download of the pinned MiniLM files, without any chat or settings access."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.local_embeddings import ASSETS, REPOSITORY, REVISION, cache_dir, verify  # noqa: E402


def install() -> None:
    root = cache_dir()
    for name, (size, _) in ASSETS.items():
        target = root / name
        if target.is_file() and target.stat().st_size == size:
            try:
                verify(name, target.read_bytes())
            except ValueError:
                pass
            else:
                print(f"Verified {name}")
                continue
        print(f"Downloading {name} ({size:,} bytes)")
        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
        with urlopen(url, timeout=90) as response:
            data = response.read(size + 1)
        verify(name, data)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / target.name
            staged.write_bytes(data)
            staged.replace(target)
        print(f"Installed {name}")
    print(f"MiniLM assets verified in {root}")


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as exc:
        sys.exit(f"MiniLM installation failed. {exc}")
