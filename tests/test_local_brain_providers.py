"""Offline Basalt status and spoken route contract tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import basalt_client, http_pool, text_route
from test_studio_wiring import FakeRuntime, with_client
from modules.text_route import LANES, LocalTextRoute, RouteFailure, sanitize_local_route_patch

MODEL = "Qwen4-35B-A3B"
MESSAGES = [{"role": "user", "content": "Test line"}]
ANSWER = "The bridge is clear."


def delta(**fields):
    return {"choices": [{"delta": fields}]}


class FakeBasalt:
    def __init__(self):
        self.calls = []
        self.headers = []
        self.bodies = []
        self.status = {}
        self.delays = {}
        self.documents = {
            "/health": {"service": "basalt", "loaded": True, "model": MODEL, "max_context": 16384},
            "/v1/models": {"data": [{"id": MODEL, "status": {"value": "loaded"}}, {"id": "second-model"}]},
            "/metrics": {
                "engine": {"model": MODEL, "max_context": 16384, "version": "0.7.1", "path": "private fixture"},
                "live": {"state": "generating", "tok_s": 44.1, "slots": {"total": 2, "active": 1, "queue_depth": 0}},
                "requests": [{"decode_tok_s": 43.5, "ttft_s": 0.34, "prompt_tokens": 100, "reused": 75,
                              "hit_rate": 0.99, "text": "private fixture"}],
                "conversation": {"parked": 2},
                "totals": {"requests": 12},
            },
            "/slots": [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}],
        }
        self.events = [delta(content=ANSWER), {"choices": [{"finish_reason": "stop", "delta": {}}],
                      "timings": {"predicted_per_second": 43.5}},
                       {"usage": {"prompt_tokens": 100, "completion_tokens": 5,
                                  "prompt_tokens_details": {"cached_tokens": 75}}}]
        self.app = web.Application()
        self.app.router.add_get("/{path:.*}", self.get)
        self.app.router.add_post("/v1/chat/completions", self.chat)

    async def get(self, req):
        self.calls.append(req.path)
        self.headers.append(req.headers)
        if req.path in self.delays:
            await asyncio.sleep(self.delays[req.path])
        if req.path not in self.documents:
            return web.Response(status=404)
        return web.json_response(self.documents[req.path], status=self.status.get(req.path, 200))

    async def chat(self, req):
        self.headers.append(req.headers)
        self.bodies.append(await req.json())
        if self.status.get(req.path) == 400:
            return web.Response(status=400)
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in self.events) + "data: [DONE]\n\n"
        return web.Response(text=body, content_type="text/event-stream")


class BasaltTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = FakeBasalt()
        server = TestServer(self.fake.app, host="127.0.0.1", port=0)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.addAsyncCleanup(http_pool.aclose)
        self.cfg = {"spokenTextRoute": "local", "localTextBaseUrl": str(server.make_url("/v1")),
                    "localTextModel": MODEL, "localSessionPrefix": "test", "localTextLanes": ["chat", "commentary"]}
        self.route = LocalTextRoute(self.cfg)

    async def test_native_diagnostics_and_stream_metrics(self):
        self.assertEqual(await self.route.complete(MESSAGES, "chat"), ANSWER)
        self.assertEqual(await self.route.complete(MESSAGES, "commentary"), ANSWER)
        status = await self.route.status_with_basalt()
        health = status["basalt"]
        self.assertCountEqual(self.fake.calls, ["/health", "/v1/models", "/metrics", "/slots"])
        self.assertTrue(all("Authorization" not in headers for headers in self.fake.headers))
        self.assertEqual([headers["x-session-id"] for headers in self.fake.headers[:2]],
                         ["test-chat", "test-commentary"])
        self.assertEqual(health["state"], "ready")
        self.assertTrue(health["reachable"])
        self.assertEqual(health["loadedModel"], MODEL)
        self.assertEqual(health["contextTokens"], 16384)
        self.assertEqual(health["models"], [{"id": MODEL, "loaded": True}, {"id": "second-model", "loaded": False}])
        self.assertEqual(health["engineVersion"], "0.7.1")
        self.assertEqual((health["activeSlots"], health["slotCount"], health["queued"]), (1, 2, 0))
        self.assertEqual(health["liveDecodeTps"], 44.1)
        self.assertEqual(health["requests"], 12)
        self.assertEqual(health["parkedConversations"], 2)
        self.assertEqual(health["lastRequest"], {"decodeTps": 43.5, "ttftSec": 0.34,
                                               "promptTokens": 100, "cachedTokens": 75})
        self.assertEqual(status["laneStatus"]["twitch"], {"route": "hosted", "reason": "lane_off", "session": "test-twitch"})
        self.assertEqual(status["lanes"], ["chat", "commentary"])
        attempt = status["last"]["chat"]
        self.assertTrue(attempt["ok"])
        self.assertEqual(attempt["cachedTokens"], 75)
        self.assertIn("firstTextMs", attempt)
        self.assertEqual(attempt["serverTimings"]["predicted_per_second"], 43.5)
        self.assertNotIn("private fixture", json.dumps(status))
        self.assertNotIn(ANSWER, json.dumps(status))

    async def test_older_build_without_diagnostics(self):
        self.fake.documents = {"/v1/models": {"data": [{"id": "older-model"}]}}
        health = (await self.route.status_with_basalt())["basalt"]
        self.assertEqual(health["state"], "reachable")
        self.assertEqual(health["models"], [{"id": "older-model", "loaded": False}])
        self.assertIsNone(health["loadedModel"])
        self.assertIsNone(health["slotCount"])

    async def test_native_loading_responses(self):
        cases = [
            (503, {"status": "starting", "service": "basalt", "api_key": True,
                   "startup": {"state": "registering"}}, None, True),
            (200, {"status": "ok", "service": "basalt", "loaded": False, "loading": True,
                   "model": MODEL, "percent": 44}, 44, False),
            (503, {"status": "starting", "loaded": False, "load": {"percent": 44}}, 44, False),
        ]
        for code, body, percent, auth_required in cases:
            with self.subTest(code=code, body=body):
                self.fake.documents = {"/health": body}
                self.fake.status["/health"] = code
                health = await basalt_client.probe(self.cfg["localTextBaseUrl"])
                self.assertTrue(health["reachable"])
                self.assertEqual((health["state"], health["loadPercent"], health["authRequired"]),
                                 ("loading", percent, auth_required))
                self.assertIsNone(health["loadedModel"])

    async def test_spoken_brain_requests_share_probe_and_cache_by_endpoint(self):
        paths = ["/health", "/v1/models", "/metrics", "/slots"]
        self.fake.delays["/health"] = 0.05
        other = FakeBasalt()
        other.documents["/health"]["model"] = "second-model"

        async def read_status(client):
            async with client.get("/api/state?view=spoken-brain") as response:
                self.assertEqual(response.status, 200)
                return (await response.json())["brain"]["textRoute"]

        async def exercise(client):
            snapshots = await asyncio.gather(*(read_status(client) for _ in range(8)))
            self.assertTrue(all(status["basalt"]["loadedModel"] == MODEL for status in snapshots))
            self.assertCountEqual(self.fake.calls, paths)

            self.route.latched = "thinking_tag"
            cached = await read_status(client)
            self.assertEqual(cached["basalt"], snapshots[0]["basalt"])
            self.assertEqual(cached["laneStatus"]["chat"]["route"], "hosted_fallback")
            self.assertCountEqual(self.fake.calls, paths)

            async with TestServer(other.app, host="127.0.0.1", port=0) as server:
                self.route.update_config({**self.cfg, "localTextBaseUrl": str(server.make_url("/v1"))})
                self.assertEqual((await read_status(client))["basalt"]["loadedModel"], "second-model")
                self.assertCountEqual(other.calls, paths)

            self.route.update_config(self.cfg)
            self.assertEqual((await read_status(client))["basalt"]["loadedModel"], MODEL)
            self.assertCountEqual(self.fake.calls, paths)
            clock.monotonic.return_value += text_route.BASALT_PROBE_TTL_SEC + 0.01
            self.fake.documents["/health"]["model"] = "reloaded-model"
            self.assertEqual((await read_status(client))["basalt"]["loadedModel"], "reloaded-model")
            self.assertCountEqual(self.fake.calls, paths * 2)

        with tempfile.TemporaryDirectory() as directory, patch.object(text_route, "time", wraps=time) as clock:
            clock.monotonic.return_value = time.monotonic()
            runtime = FakeRuntime(Path(directory), ai=SimpleNamespace(text_route=self.route))
            await with_client(runtime, exercise)

    async def test_timeouts_are_bounded_and_diagnostics_do_not_trip_breaker(self):
        self.fake.delays = {path: 0.5 for path in self.fake.documents}
        start = time.monotonic()
        with patch.object(basalt_client, "PROBE_TIMEOUT_SEC", 0.08):
            status = await self.route.status_with_basalt()
        self.assertLess(time.monotonic() - start, 0.45)
        self.assertEqual(status["basalt"]["state"], "unreachable")
        self.assertEqual(status["counts"]["failed"], 0)
        self.assertEqual(status["laneStatus"]["chat"]["route"], "local")

    async def test_rejects_invalid_urls_before_network_and_never_follows_redirect(self):
        async def redirect(_req):
            raise web.HTTPFound(location="/redirect-target")

        bad = ["https://example.invalid/v1", "http://u:p@localhost:9000/v1",
               "http://localhost:abc/v1", "http://127.0.0.1/v1?query=1", "ws://127.0.0.1/v1"]
        for base_url in bad:
            with self.subTest(base_url=base_url), patch.object(basalt_client.httpx, "AsyncClient") as client:
                self.route.update_config({**self.cfg, "localTextBaseUrl": base_url})
                self.assertEqual((await self.route.status_with_basalt())["basalt"]["state"], "invalid_endpoint")
                with self.assertRaisesRegex(RouteFailure, "not_loopback"):
                    await self.route.complete(MESSAGES, "chat")
                client.assert_not_called()
                self.assertNotEqual(sanitize_local_route_patch({"localTextBaseUrl": base_url})["localTextBaseUrl"], base_url)
        app = web.Application()
        app.router.add_get("/health", redirect)
        visited = []

        async def target(_req):
            visited.append(True)
            return web.json_response({"loaded": True})

        app.router.add_get("/redirect-target", target)
        async with TestServer(app, host="127.0.0.1", port=0) as server:
            health = await basalt_client.probe(str(server.make_url("/v1")))
        self.assertEqual(visited, [])
        self.assertEqual(health["state"], "reachable")

    async def test_thinking_is_pinned_and_a_400_latches_until_operator_change(self):
        self.assertEqual(self.route.request(MESSAGES, "chat")[2]["reasoning_effort"], "off")
        self.route.update_config({**self.cfg, "localThinkingOff": "none"})
        self.fake.status["/v1/chat/completions"] = 400
        with self.assertRaisesRegex(RouteFailure, "before_output: http_400"):
            await self.route.complete(MESSAGES, "chat")
        self.assertEqual(self.fake.bodies[0]["reasoning_effort"], "none")
        self.assertEqual(self.route.status()["laneStatus"]["chat"]["route"], "hosted_fallback")
        with self.assertRaisesRegex(RouteFailure, "latched:http_400"):
            await self.route.complete(MESSAGES, "chat")
        self.assertEqual(len(self.fake.bodies), 1)
        self.route.update_config(self.cfg)
        del self.fake.status["/v1/chat/completions"]
        self.assertEqual(await self.route.complete(MESSAGES, "chat"), ANSWER)

    async def test_thinking_tag_is_never_yielded(self):
        self.fake.events = [delta(content="  <th"), delta(content="ink>hidden")]
        with self.assertRaisesRegex(RouteFailure, "before_output: thinking_tag"):
            async for text in self.route.stream(MESSAGES, "chat"):
                self.fail(f"Unexpected streamed text: {text}")
        self.assertEqual(self.route.status()["latched"], "thinking_tag")

    async def test_after_output_thinking_and_barge_in_keep_distinct_stages(self):
        stream = self.route.stream(MESSAGES, "chat")
        self.assertEqual(await anext(stream), ANSWER)
        await stream.aclose()
        self.assertEqual(self.route.counts["barged"], 1)
        self.assertEqual(self.route.counts["failed"], 0)
        self.fake.events = [delta(content=ANSWER), delta(reasoning_content="hidden")]
        stream = self.route.stream(MESSAGES, "chat")
        self.assertEqual(await anext(stream), ANSWER)
        with self.assertRaisesRegex(RouteFailure, "after_output: thinking_text"):
            await anext(stream)
        self.assertEqual(self.route.status()["latched"], "thinking_text")

    async def test_hosted_is_the_default_and_never_probes_basalt(self):
        self.route.update_config({"localTextBaseUrl": self.cfg["localTextBaseUrl"]})
        status = await self.route.status_with_basalt()
        self.assertNotIn("basalt", status)
        self.assertEqual(status["selected"], "hosted")
        self.assertEqual([status["laneStatus"][lane]["route"] for lane in LANES], ["hosted"] * len(LANES))
        self.assertEqual(self.fake.calls, [])
        self.assertEqual(self.fake.bodies, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
