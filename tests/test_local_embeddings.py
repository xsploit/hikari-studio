"""Offline tests for the optional MiniLM install and runtime. Only the integration test needs assets."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import sanitize_memory_patch  # noqa: E402
from modules import local_embeddings as local  # noqa: E402
from scripts import install_local_embeddings as installer  # noqa: E402


class LocalEmbeddingTests(unittest.TestCase):
    def test_provider_round_trip(self):
        for value, expected in (("local_hash", "local"), ("local", "local"), ("vercel", "vercel"),
                                ("minilm", "minilm"), ([], "vercel")):
            self.assertEqual(sanitize_memory_patch({"embeddingProvider": value}), {"embeddingProvider": expected})
        self.assertIn("/", local.MODEL_ID)

    def test_missing_cache_and_corrupt_download(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch.object(local, "cache_dir", return_value=root):
                self.assertFalse(local.available())
            target = root / local.MODEL_FILE
            target.parent.mkdir()
            target.write_bytes(b"existing")
            with mock.patch("builtins.print"), mock.patch.object(installer, "cache_dir", return_value=root), \
                    mock.patch.object(installer, "urlopen", return_value=io.BytesIO(b"invalid")):
                with self.assertRaisesRegex(ValueError, "Invalid MiniLM asset"):
                    installer.install()
            self.assertEqual(target.read_bytes(), b"existing")

    def test_runtime_checks_same_size_corruption_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / local.TOKENIZER_FILE
            path.write_bytes(bytes(local.ASSETS[local.TOKENIZER_FILE][0]))
            with self.assertRaisesRegex(ValueError, "Invalid MiniLM asset"):
                local._read_verified(path.parent, local.TOKENIZER_FILE)

    def test_nonblocking_and_failure_propagation(self):
        with mock.patch.object(local, "_encode", side_effect=lambda _: threading.get_ident()) as encode:
            self.assertEqual(asyncio.run(local.embed([])), [])
            encode.assert_not_called()
            self.assertNotEqual(asyncio.run(local.embed(["example"])), threading.get_ident())
            encode.side_effect = RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "failed"):
                asyncio.run(local.embed(["example"]))

    @unittest.skipUnless(local.available(), "MiniLM optional dependencies and assets missing")
    def test_real_offline_paraphrase(self):
        texts = ["I ride a bicycle to work.", "I commute by bike.", "This soup needs more salt.", "garden " * 500]
        # Windows asyncio uses a loopback socket pair during loop creation.
        with asyncio.Runner() as runner, mock.patch("socket.socket.connect", side_effect=AssertionError("network")):
            vectors = np.array(runner.run(local.embed(texts)))
        self.assertEqual(vectors.shape, (4, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        self.assertGreater(vectors[0] @ vectors[1], 0.6)
        self.assertLess(vectors[0] @ vectors[2], 0.3)
        self.assertEqual(local._load(local.cache_dir())[1].get_providers(), ["CPUExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
