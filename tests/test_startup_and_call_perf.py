"""Regression tests for startup caching, lazy imports, and Fish call latency optimizations."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.customizer import (  # noqa: E402
    DEFAULT_CUSTOMIZER_CFG,
    custom_model_cache_valid,
    custom_model_fingerprint,
    write_custom_model_cache_meta,
)
from modules.fish_duplex import AGENT_IDENTITIES, FishAgentHTTPError, FishDuplexController  # noqa: E402
from modules.memory_store import MemoryStore  # noqa: E402
import server  # noqa: E402


def run(coro):
    return asyncio.run(coro)


class StartupAndCallPerfTests(unittest.TestCase):
    def test_texture_upscaler_lazy_scipy(self) -> None:
        code = (
            "import sys; "
            "import core.texture_upscaler; "
            "assert 'scipy' not in sys.modules and not any(m.startswith('scipy.') for m in sys.modules), "
            "[m for m in sys.modules if 'scipy' in m]"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_custom_model_cache_validation_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "base.inp"
            out = d / "custom.inp"
            vrm = d / "vrm_eyes"
            vrm.mkdir()
            src.write_bytes(b"TRNSRTS\x00dummy-src")
            out.write_bytes(b"TRNSRTS\x00dummy-out")
            cfg = dict(DEFAULT_CUSTOMIZER_CFG)

            self.assertFalse(custom_model_cache_valid(out, src, vrm, cfg))
            write_custom_model_cache_meta(out, src, vrm, cfg)
            self.assertTrue(custom_model_cache_valid(out, src, vrm, cfg))

            # Config mutation misses cache
            changed_cfg = {**cfg, "hairHue": cfg.get("hairHue", 0) + 15.0}
            self.assertFalse(custom_model_cache_valid(out, src, vrm, changed_cfg))
            self.assertNotEqual(
                custom_model_fingerprint(src, vrm, cfg),
                custom_model_fingerprint(src, vrm, changed_cfg),
            )

            # Modifying output bytes/size invalidates cache
            out.write_bytes(b"TRNSRTS\x00dummy-out-modified")
            self.assertFalse(custom_model_cache_valid(out, src, vrm, cfg))

            # Re-writing meta restores validity; corrupt magic header invalidates
            write_custom_model_cache_meta(out, src, vrm, cfg)
            self.assertTrue(custom_model_cache_valid(out, src, vrm, cfg))
            bad_bytes = b"BADMAGIC" + b"x" * (len(out.read_bytes()) - 8)
            st = out.stat()
            out.write_bytes(bad_bytes)
            os.utime(out, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertFalse(custom_model_cache_valid(out, src, vrm, cfg))

    def test_studio_runtime_lazy_customizer_property(self) -> None:
        rt = server.StudioRuntime.__new__(server.StudioRuntime)
        rt._customizer = None
        sentinel = object()
        rt.customizer = sentinel  # type: ignore[assignment]
        self.assertIs(rt.customizer, sentinel)
        self.assertIs(rt._customizer, sentinel)

    def test_fish_agent_cache_invalidation_and_retry(self) -> None:
        fd = FishDuplexController()
        fd.set_key_override("key-one")
        calls: list[tuple[str, str]] = []
        agent_id = "ag-first"
        post_404_once = False

        async def fake_req(method: str, path: str, body=None):
            nonlocal post_404_once
            calls.append((method, path))
            if path == "/agents":
                return {
                    "agents": [
                        {
                            "agent_id": agent_id,
                            "name": AGENT_IDENTITIES["drama-3"]["name"],
                            "description": AGENT_IDENTITIES["drama-3"]["description"],
                            "public_enabled": False,
                        }
                    ]
                }
            if path == "/sessions":
                if post_404_once and body and body.get("agent_id") == "ag-first":
                    post_404_once = False
                    raise FishAgentHTTPError(404, "agent stale")
                return {"session_id": f"sess-{len(calls)}", "transport": "livekit"}
            if path.endswith("/end"):
                return {"ended": True}
            return {}

        fd._req = fake_req  # type: ignore[method-assign]

        # 1. Warm populates cache; second lookup reuses cache (1 GET /agents total)
        self.assertTrue(run(fd.warm_agent("drama-3")))
        ag = run(fd._find_private_agent("drama-3"))
        self.assertEqual(ag["agent_id"], "ag-first")
        self.assertEqual(sum(1 for m, p in calls if p == "/agents"), 1)

        # 2. Key override clears cache
        fd.set_key_override("key-two")
        run(fd._find_private_agent("drama-3"))
        self.assertEqual(sum(1 for m, p in calls if p == "/agents"), 2)

        # 3. 404 on POST /sessions invalidates cached agent and retries with fresh lookup
        post_404_once = True
        agent_id = "ag-second"
        sess = run(fd.start_session("drama-3"))
        self.assertEqual(sess["transport"], "livekit")
        self.assertEqual(sum(1 for m, p in calls if p == "/agents"), 3)
        self.assertEqual(sum(1 for m, p in calls if p == "/sessions"), 2)

        # 4. Closing controller refuses warm_agent immediately
        fd.mark_closing()
        self.assertFalse(run(fd.warm_agent("drama-3")))

    def test_memory_reconsider_timeout_respected(self) -> None:
        async def exercise() -> float:
            with tempfile.TemporaryDirectory() as td:
                store = MemoryStore(Path(td), {"enabled": True, "embeddingProvider": "local"})
                await store.init()
                await store.remember(
                    [{"category": "fact", "text": "User builds tiny robots", "evidence": "tiny robots"}],
                    ts=time.time(),
                )

                async def slow_reconsider(query, recalled, *, now=None):
                    await asyncio.sleep(5.0)
                    return []

                t0 = time.perf_counter()
                ctx = await store.build_prompt_context(
                    "robots",
                    session_start=True,
                    reconsider=slow_reconsider,
                    reconsider_timeout=0.12,
                )
                elapsed = time.perf_counter() - t0
                await store.close()
                # Failed open due to timeout -> recalled card survives
                self.assertEqual(len(ctx.card_ids), 1)
                return elapsed

        elapsed = run(exercise())
        self.assertLess(elapsed, 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
