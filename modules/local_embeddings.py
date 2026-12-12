"""Optional offline MiniLM embeddings. Only scripts/install_local_embeddings.py downloads files."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import sys

REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_ID = f"{REPOSITORY}-quint8-{REVISION[:8]}"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
TOKENIZER_FILE = "tokenizer.json"
# Hub-relative path -> (bytes, SHA-256). The installer and inference verify the same files.
ASSETS = {
    MODEL_FILE: (23046789, "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    TOKENIZER_FILE: (466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}
# No worker thread starts until the first request. Serialize query and background inference.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-minilm")


def cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "HikariStudio"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "hikari-studio"
    return base / "embeddings" / MODEL_ID.split("/")[-1]


def available() -> bool:
    """Cheap preflight only. Defer native imports and full checksum validation until first use."""
    try:
        root = cache_dir()
        return (all((root / name).stat().st_size == size for name, (size, _) in ASSETS.items())
                and all(find_spec(lib) is not None for lib in ("numpy", "onnxruntime", "tokenizers")))
    except (OSError, ImportError, ValueError):
        return False


def verify(name: str, data: bytes) -> None:
    size, digest = ASSETS[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid MiniLM asset {name}. Run scripts/install_local_embeddings.py again.")


def _read_verified(root: Path, name: str) -> bytes:
    with (root / name).open("rb") as stream:
        data = stream.read(ASSETS[name][0] + 1)
    verify(name, data)
    return data


@lru_cache(maxsize=1)
def _load(root: Path):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_buffer(_read_verified(root, TOKENIZER_FILE))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(_read_verified(root, MODEL_FILE), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def _encode(texts: list[str]) -> list[list[float]]:
    import numpy as np

    tokenizer, session = _load(cache_dir())
    result = []
    # Single sequences need no padding or tokenizer thread pool. This also keeps dynamic
    # quantization independent of other facts in the same indexing request.
    for text in texts:
        tokens = tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        hidden = session.run(["last_hidden_state"], inputs)[0][0]
        vector = hidden[inputs["attention_mask"][0] != 0].mean(axis=0)
        length = np.linalg.norm(vector)
        if vector.shape != (384,) or not np.isfinite(length) or length == 0:
            raise ValueError("Invalid MiniLM embedding")
        result.append((vector / length).tolist())
    return result


async def embed(texts: list[str]) -> list[list[float]]:
    """Return one unit vector per input, in order. Propagate failures to the recall fallback."""
    if not texts:
        return []
    return await asyncio.get_running_loop().run_in_executor(_worker, _encode, texts)
