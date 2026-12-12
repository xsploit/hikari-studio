"""Tests for the Neuro SDK game bridge, pure protocol layer, and core game-integration hooks.

Runs fully offline on ephemeral 127.0.0.1 ports using injected fake deciders and loopback
HTTP stand-ins (never port 8000, never port 8800, never live API calls).

    py -3.13 -B tests/test_neuro_sdk_bridge.py
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from websockets.asyncio.client import connect as ws_connect  # noqa: E402
from websockets.exceptions import InvalidStatus  # noqa: E402

import server  # noqa: E402
from core.config import ConfigStore  # noqa: E402
from core.events import HOOK_NAMES, HookRegistry  # noqa: E402
from core.game_events import effective_speak, effective_urgency, make_event  # noqa: E402
from core.plugins import GameIntegrationPlugin, PluginManager  # noqa: E402
from modules import http_pool  # noqa: E402
from modules.ai_companion import AICompanion  # noqa: E402
from modules.decision_engine import Decision  # noqa: E402
from modules.lipsync import LiveLipSyncEngine  # noqa: E402
from modules.neuro_sdk import (  # noqa: E402
    ActionSpec,
    GameSession,
    MAX_PATTERN_LENGTH,
    NeuroSdkServer,
    parse_client_message,
    prepare_action_schema,
    validate_action_data,
    validate_action_schema,
)
from plugins.neuro_sdk_bridge import sanitize_neuro_settings  # noqa: E402
from scripts.neuro_sdk_fake_game import FakeNeuroGameClient, run_demo_session  # noqa: E402


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def wait_until(predicate: Any, timeout: float = 3.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.015)
    return False


def _reserve_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class FakeStudio:
    """Minimal Studio runtime stand-in capturing commentary events without touching server.py."""

    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []
        self.decisions: Any = SimpleNamespace(
            resolve_decider=lambda: "heuristic",
            cfg={},
            get_mood_state=lambda: {"valence": 0.2, "arousal": 0.3, "label": "upbeat and relaxed"},
        )
        self.ai: Any = None

    def enqueue_commentary(self, event: dict[str, Any]) -> bool:
        self.enqueued.append(event)
        return True


def _load_bridge(studio: Any) -> tuple[HookRegistry, PluginManager, Any]:
    hooks = HookRegistry()
    pm = PluginManager(HERE / "plugins", hooks)
    pm.discover_and_load(studio)
    assert not pm.load_errors, f"Plugin load errors: {pm.load_errors}"
    plugin = pm.plugins["neuro_sdk_bridge"]
    assert isinstance(plugin, GameIntegrationPlugin)
    assert type(plugin).__name__ == "NeuroSdkBridgePlugin"
    return hooks, pm, plugin


# ---------------------------------------------------------------------------
# 1. Core extension points (core/events.py & core/plugins.py)
# ---------------------------------------------------------------------------

class CoreExtensionPointTests(unittest.TestCase):
    def test_on_game_event_hook_and_studio_started_flag(self) -> None:
        self.assertIn("on_game_event", HOOK_NAMES)
        hooks = HookRegistry()
        self.assertFalse(hooks.studio_started)

        seen: list[dict[str, Any]] = []
        hooks.register("observer", "on_game_event", lambda _ctx, ev: seen.append(ev))

        async def go() -> None:
            await hooks.emit_async("on_studio_start", None, None)
            self.assertTrue(hooks.studio_started)
            ev = make_event("game_context", source="neuro:Demo", facts={"game": "Demo", "message": "Hi"}, speak="maybe")
            hooks.emit_sync("on_game_event", None, ev)
            await hooks.emit_async("on_studio_stop", None, None)
            self.assertFalse(hooks.studio_started)

        run(go())
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["source"], "neuro:Demo")

    def test_game_integration_base_class_skipped_lifecycle_and_ttl_stamping(self) -> None:
        studio = FakeStudio()
        hooks = HookRegistry()
        pm = PluginManager(HERE / "plugins", hooks)
        pm.discover_and_load(studio)
        self.assertNotIn("unnamed", pm.plugins)
        self.assertTrue(GameIntegrationPlugin.is_abstract)

        class DummyGame(GameIntegrationPlugin):
            id = "dummy_game"
            name = "Dummy Game"

            def __init__(self) -> None:
                super().__init__()
                self.starts = 0
                self.stops = 0

            async def start(self) -> None:
                self.starts += 1

            async def stop(self) -> None:
                self.stops += 1

            def describe(self) -> str:
                return "Dummy state"

        dummy = DummyGame()
        dummy.register(hooks, studio)
        hooks.set_plugin_enabled(dummy.id, dummy.enabled)
        pm.plugins[dummy.id] = dummy

        observed: list[dict[str, Any]] = []
        hooks.register("obs", "on_game_event", lambda _ctx, ev: observed.append(ev))

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            self.assertEqual(dummy.starts, 0)
            ctx_disabled = await hooks.emit_async("on_prompt_context", studio, {})
            self.assertNotIn("Dummy state", ctx_disabled)

            pm.set_enabled(dummy.id, True)
            self.assertTrue(await wait_until(lambda: dummy.starts == 1))
            ctx_enabled = await hooks.emit_async("on_prompt_context", studio, {})
            self.assertIn("Dummy state", ctx_enabled)

            silent_ev = make_event("game_context", source="dummy", facts={"m": "quiet"}, speak="silent")
            loud_ev = make_event("game_context", source="dummy", facts={"m": "loud"}, speak="maybe")
            custom_ttl_ev = make_event("game_context", source="dummy", facts={"m": "short"}, speak="maybe")
            explicit_exp_ev = make_event("game_context", source="dummy", facts={"m": "fixed"}, speak="maybe", expires_at=999999.0)

            now_before = time.monotonic()
            self.assertFalse(dummy.emit_game_event(silent_ev))
            self.assertTrue(dummy.emit_game_event(loud_ev))
            self.assertTrue(dummy.emit_game_event(custom_ttl_ev, ttl_sec=5.0))
            self.assertTrue(dummy.emit_game_event(explicit_exp_ev))

            self.assertEqual(len(observed), 4)
            self.assertEqual(len(studio.enqueued), 3)
            # Default TTL stamped > now, custom TTL honored, explicit expires_at preserved.
            self.assertGreater(studio.enqueued[0]["expires_at"], now_before + 30.0)
            self.assertLess(studio.enqueued[1]["expires_at"], now_before + 10.0)
            self.assertEqual(studio.enqueued[2]["expires_at"], 999999.0)
            # Caller dict was not mutated in place.
            self.assertNotIn("expires_at", loud_ev)

            pm.set_enabled(dummy.id, False)
            self.assertTrue(await wait_until(lambda: dummy.stops == 1))
            await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_lifecycle_race_live_enable_then_immediate_studio_stop_and_error_observation(self) -> None:
        studio = FakeStudio()
        hooks = HookRegistry()
        pm = PluginManager(HERE / "plugins", hooks)

        class SlowStartGame(GameIntegrationPlugin):
            id = "slow_start"
            name = "Slow Start"

            def __init__(self) -> None:
                super().__init__()
                self.running_flag = False
                self.fail_next = False

            async def start(self) -> None:
                if self.fail_next:
                    raise RuntimeError("boom on start")
                await asyncio.sleep(0.05)
                self.running_flag = True

            async def stop(self) -> None:
                self.running_flag = False

        p = SlowStartGame()
        p.register(hooks, studio)
        hooks.set_plugin_enabled(p.id, p.enabled)
        pm.plugins[p.id] = p

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            # Queue live-enable and immediately stop Studio before start finishes.
            pm.set_enabled(p.id, True)
            await hooks.emit_async("on_studio_stop", studio, None)
            await asyncio.sleep(0.08)
            self.assertFalse(p.running_flag)
            self.assertFalse(p._running)
            self.assertEqual(len(p._lifecycle_tasks), 0)

            # Task failures during live enable are observed and stored in last_lifecycle_error.
            pm.set_enabled(p.id, False)
            p.fail_next = True
            await hooks.emit_async("on_studio_start", studio, None)
            pm.set_enabled(p.id, True)
            self.assertTrue(await wait_until(lambda: "boom on start" in p.last_lifecycle_error))
            self.assertFalse(p._running)
            await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_abstract_base_in_temporary_plugin_dir_not_instantiated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "sample_game.py").write_text(
                "from core.plugins import GameIntegrationPlugin\n"
                "class SampleGame(GameIntegrationPlugin):\n"
                "    id = 'sample_game'\n"
                "    name = 'Sample'\n",
                encoding="utf-8",
            )
            hooks = HookRegistry()
            pm = PluginManager(pdir, hooks)
            pm.discover_and_load(FakeStudio())
            self.assertEqual(pm.load_errors, {})
            self.assertEqual(list(pm.plugins.keys()), ["sample_game"])
            self.assertFalse(pm.plugins["sample_game"].enabled)


# ---------------------------------------------------------------------------
# 2. Pure protocol, single deterministic validator & bounds (modules/neuro_sdk.py)
# ---------------------------------------------------------------------------

class NeuroProtocolUnitTests(unittest.TestCase):
    def test_parse_ignores_malformed_binary_deep_json_and_removed_proposals(self) -> None:
        self.assertIsNone(parse_client_message(b'{"command":"startup","game":"G"}'))
        self.assertIsNone(parse_client_message("{not json"))
        self.assertIsNone(parse_client_message("[]"))
        self.assertIsNone(parse_client_message(json.dumps({"command": "startup"})))
        self.assertIsNone(parse_client_message(json.dumps({"command": "vendor/custom", "game": "G"})))
        # Removed proposal command is silently ignored like any unrecognized command.
        self.assertIsNone(parse_client_message(json.dumps({"command": "shutdown/ready", "game": "G"})))
        # Deeply nested JSON fails safely inside parse_client_message without RecursionError.
        deep = '{"a":' * 200 + "1" + "}" * 200
        self.assertIsNone(parse_client_message(deep))
        self.assertIsNone(parse_client_message(json.dumps({
            "command": "context", "game": "G", "data": {"message": "hi", "silent": "no"},
        })))
        self.assertIsNone(parse_client_message(json.dumps({
            "command": "actions/force", "game": "G", "data": {"query": "q", "action_names": []},
        })))
        self.assertIsNone(parse_client_message(json.dumps({
            "command": "actions/force", "game": "G",
            "data": {"query": "q", "action_names": ["a"], "priority": "urgent"},
        })))

    def test_deterministic_validator_enforces_accepted_constraints_and_rejects_unsupported_at_registration(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "move": {"type": "string", "enum": ["attack", "defend"], "description": "chosen move"},
                "power": {"type": "integer", "minimum": 1, "maximum": 10},
                "tags": {"type": "array", "items": {"type": "string", "minLength": 2}, "uniqueItems": True},
                "title": {"type": "string", "maxLength": 16},
            },
            "required": ["move", "power"],
            "additionalProperties": False,
        }
        self.assertEqual(validate_action_schema(schema), (True, None))

        ok, err = validate_action_data(schema, {"move": "attack", "power": 5, "tags": ["aa", "bb"], "title": "Hero"})
        self.assertTrue(ok, err)

        # Deterministic strict typing: float 1.0 and bool True are NOT integers.
        self.assertFalse(validate_action_data(schema, {"move": "attack", "power": 1.0})[0])
        self.assertFalse(validate_action_data(schema, {"move": "attack", "power": True})[0])

        # additionalProperties: false is accepted at registration AND strictly enforced on payloads.
        ok_extra, err_extra = validate_action_data(schema, {"move": "attack", "power": 5, "sneaky": 1})
        self.assertFalse(ok_extra)
        self.assertIn("additional property", str(err_extra))

        # Standard constraints enforced.
        self.assertFalse(validate_action_data(schema, {"move": "attack"})[0])
        self.assertFalse(validate_action_data(schema, {"move": "attack", "power": 0})[0])
        self.assertFalse(validate_action_data(schema, {"move": "fly", "power": 3})[0])
        self.assertFalse(validate_action_data(schema, {"move": "attack", "power": 3, "tags": ["aa", "aa"]})[0])
        self.assertFalse(validate_action_data(schema, {"move": "attack", "power": 3, "title": "x" * 20})[0])

        # Parameterless action rejects unexpected keys.
        self.assertTrue(validate_action_data(None, {})[0])
        self.assertFalse(validate_action_data(None, {"extra": 1})[0])

        # Only impossible reference keywords ($ref / $dynamicRef) and structural errors reject registration.
        for bad_schema in (
            {"type": "array"},
            {"type": "object", "$ref": "#/defs/x"},
            {"type": "object", "$dynamicRef": "#meta"},
        ):
            self.assertFalse(validate_action_schema(bad_schema)[0], f"Expected rejection for {bad_schema}")

        # Unused $defs / $vocabulary / $dynamicAnchor and poorly-supported non-ref keywords are
        # accepted-and-skipped with a warning (never drop an otherwise valid action).
        for warn_schema in (
            {"type": "object", "$defs": {"a": {"type": "string"}}, "properties": {"x": {"type": "string"}}},
            {"type": "object", "$vocabulary": {"https://example.invalid/v": True}},
            {"type": "object", "$dynamicAnchor": "meta"},
            {"type": "object", "oneOf": [{"type": "object"}]},
            {"type": "object", "properties": {"n": {"type": "integer", "multipleOf": 2}}},
            {"type": "object", "additionalProperties": {"type": "string"}},
        ):
            ok_w, err_w, _prep, warns = prepare_action_schema(warn_schema)
            self.assertTrue(ok_w, err_w)
            self.assertTrue(warns, f"Expected schema warning for {warn_schema}")

    def test_unity_format_pattern_and_inscryption_godot_schemas(self) -> None:
        # 1) Official Unity SDK schema using `pattern` + `format`: both accepted with ZERO warnings,
        #    neither enforced locally (so catastrophic regexes cannot stall the event loop).
        unity_schema = {
            "type": "object",
            "properties": {
                "player_tag": {"type": "string", "pattern": "^(a+)+$", "format": "uuid", "minLength": 3},
                "timestamp": {"type": "string", "format": "date-time"},
            },
            "required": ["player_tag"],
        }
        ok_u, err_u, prep_u, warns_u = prepare_action_schema(unity_schema)
        self.assertTrue(ok_u, err_u)
        self.assertEqual(warns_u, [])
        self.assertEqual(prep_u["properties"]["player_tag"]["pattern"], "^(a+)+$")
        # Non-matching pattern & format strings pass local validation without regex execution; minLength still applies.
        self.assertTrue(validate_action_data(prep_u, {"player_tag": "BAD TAG!", "timestamp": "not-iso"})[0])
        self.assertTrue(validate_action_data(prep_u, {"player_tag": "a" * 300 + "!"})[0])
        self.assertFalse(validate_action_data(prep_u, {"player_tag": "ab"})[0])

        # 2) Oversized pattern (>256 chars) is truncated to MAX_PATTERN_LENGTH for the model with zero warnings.
        long_pat = "a" * (MAX_PATTERN_LENGTH + 40)
        long_pat_schema = {"type": "object", "properties": {"s": {"type": "string", "pattern": long_pat}}}
        ok_lp, err_lp, prep_lp, warns_lp = prepare_action_schema(long_pat_schema)
        self.assertTrue(ok_lp, err_lp)
        self.assertEqual(warns_lp, [])
        self.assertEqual(len(prep_lp["properties"]["s"]["pattern"]), MAX_PATTERN_LENGTH)

        # 3) Sampled Inscryption (ChooseAction / ChooseMultipleAction) & Godot (JsonUtils.wrap_schema) schemas.
        inscryption_choose = {
            "type": "object",
            "properties": {"choice": {"enum": ["Stoat", "Wolf", "Bullfrog"]}},
            "required": ["choice"],
        }
        inscryption_multi = {
            "type": "object",
            "properties": {
                "choices": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "uniqueItems": True,
                    "items": {"enum": ["slot_0", "slot_1", "slot_2"]},
                }
            },
            "required": ["choices"],
        }
        godot_buckshot = {
            "type": "object",
            "properties": {"target": {"type": "string", "enum": ["dealer", "self"]}},
            "required": ["target"],
        }
        for sample, valid_payload in (
            (inscryption_choose, {"choice": "Stoat"}),
            (inscryption_multi, {"choices": ["slot_0", "slot_2"]}),
            (godot_buckshot, {"target": "dealer"}),
        ):
            self.assertEqual(validate_action_schema(sample), (True, None))
            self.assertEqual(validate_action_data(sample, valid_payload), (True, None))

    def test_exact_integer_comparisons_above_float_precision(self) -> None:
        big = 2**53
        big_plus_one = big + 1
        big_minus_one = big - 1

        max_schema = {"type": "object", "properties": {"n": {"type": "integer", "maximum": big}}, "required": ["n"]}
        self.assertTrue(validate_action_data(max_schema, {"n": big})[0])
        self.assertFalse(validate_action_data(max_schema, {"n": big_plus_one})[0])

        min_schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": big}}, "required": ["n"]}
        self.assertTrue(validate_action_data(min_schema, {"n": big})[0])
        self.assertFalse(validate_action_data(min_schema, {"n": big_minus_one})[0])

        const_schema = {"type": "object", "properties": {"n": {"const": big}}, "required": ["n"]}
        self.assertTrue(validate_action_data(const_schema, {"n": big})[0])
        self.assertFalse(validate_action_data(const_schema, {"n": big_plus_one})[0])

        enum_schema = {"type": "object", "properties": {"n": {"enum": [big]}}, "required": ["n"]}
        self.assertTrue(validate_action_data(enum_schema, {"n": big})[0])
        self.assertFalse(validate_action_data(enum_schema, {"n": big_plus_one})[0])

    def test_ephemeral_vs_persistent_force_context_and_session_caps(self) -> None:
        session = GameSession("DeckGame", max_actions=2, max_speech_lines=2)
        added, dropped = session.register_actions([
            ActionSpec("draw", "Draw"),
            ActionSpec("pass", "Pass"),
            ActionSpec("overflow", "Over limit"),
        ])
        self.assertEqual(added, ["draw", "pass"])
        self.assertEqual(dropped, 1)
        self.assertNotIn("overflow", session.actions)

        # Open speech cap enforced.
        self.assertIsNotNone(session.start_speech("s1", "NPC", text="one"))
        self.assertIsNotNone(session.start_speech("s2", "NPC", text="two"))
        self.assertIsNone(session.start_speech("s3", "NPC", text="three"))

        force, err = session.begin_force(
            state="Secret temporary board", query="Pick fast", action_names=("draw",), ephemeral_context=True,
        )
        self.assertIsNotNone(force)
        self.assertIsNone(err)
        self.assertIsNotNone(session.register_in_flight("id-1", "draw", {}, from_force=True, timeout_sec=10.0))
        # Single outstanding-action slot rejects a second in-flight action.
        self.assertIsNone(session.register_in_flight("id-extra", "pass", {}, from_force=False, timeout_sec=10.0))
        session.resolve_action_result("id-1", success=True)
        self.assertEqual(len(session.context_log), 0)

        force2, _ = session.begin_force(
            state="Turn 2 board", query="Play card", action_names=("draw",), ephemeral_context=False,
        )
        self.assertIsNotNone(force2)
        session.register_in_flight("id-2", "draw", {}, from_force=True, timeout_sec=10.0)
        session.resolve_action_result("id-2", success=True)
        self.assertEqual(len(session.context_log), 1)
        self.assertIn("Turn 2 board", session.context_log[0].message)


# ---------------------------------------------------------------------------
# 3. Plugin discovery, settings, live restart, WebSocket security & dispatch
# ---------------------------------------------------------------------------

class NeuroSdkBridgeIntegrationTests(unittest.TestCase):
    def test_discovered_disabled_by_default_and_nothing_listening(self) -> None:
        studio = FakeStudio()
        hooks, _pm, plugin = _load_bridge(studio)
        self.assertFalse(plugin.enabled)
        self.assertFalse(plugin.default_enabled)
        self.assertFalse(plugin.is_listening)
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 8000)
        self.assertFalse(plugin.settings["proactive"])

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            self.assertFalse(plugin.is_listening)
            self.assertIsNone(plugin.bound_port)
            await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_settings_sanitizing(self) -> None:
        studio = FakeStudio()
        _hooks, pm, plugin = _load_bridge(studio)

        pm.update_plugin_settings("neuro_sdk_bridge", {
            "host": "0.0.0.0",
            "port": 99999,
            "proactive": "yes",
            "proactiveIntervalSec": -5,
            "actionTimeoutSec": 999,
            "decisionTimeoutSec": 999,
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 8000)
        self.assertFalse(plugin.settings["proactive"])
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 1.0)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 120.0)
        self.assertEqual(plugin.settings["decisionTimeoutSec"], 60.0)

        pm.update_plugin_settings("neuro_sdk_bridge", {
            "host": "192.168.1.50",
            "port": 80,
            "proactiveIntervalSec": float("nan"),
            "actionTimeoutSec": True,
            "decisionTimeoutSec": False,
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 8000)
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 1.0)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 120.0)
        self.assertEqual(plugin.settings["decisionTimeoutSec"], 60.0)

        pm.update_plugin_settings("neuro_sdk_bridge", {
            "host": "localhost",
            "port": 0,
            "proactive": True,
            "proactiveIntervalSec": 12.5,
            "actionTimeoutSec": 0.25,
            "decisionTimeoutSec": 0.5,
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 0)
        self.assertTrue(plugin.settings["proactive"])
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 12.5)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 0.25)
        self.assertEqual(plugin.settings["decisionTimeoutSec"], 0.5)
        self.assertEqual(sanitize_neuro_settings("not-a-dict"), {})  # type: ignore[arg-type]

    def test_enabling_and_studio_start_listens_on_loopback_only(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "host": "0.0.0.0"})
        pm.set_enabled("neuro_sdk_bridge", True)
        self.assertFalse(plugin.is_listening)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                self.assertTrue(plugin.is_listening)
                self.assertEqual(plugin.bound_host, "127.0.0.1")
                self.assertGreater(plugin.bound_port or 0, 0)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)
            self.assertFalse(plugin.is_listening)

        run(go())

    def test_live_port_change_restarts_without_deadlock_and_surfaces_occupied_port(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                old_port = plugin.bound_port
                self.assertIsNotNone(old_port)
                new_port = _reserve_ephemeral_port()
                while new_port == old_port:
                    new_port = _reserve_ephemeral_port()

                # Live port change restarts cleanly without deadlock.
                pm.update_plugin_settings("neuro_sdk_bridge", {"port": new_port})
                self.assertTrue(await wait_until(lambda: plugin.is_listening and plugin.bound_port == new_port, timeout=3.0))

                # Old port is closed and refuses connections.
                with self.assertRaises(OSError):
                    async with ws_connect(f"ws://127.0.0.1:{old_port}", open_timeout=1):
                        pass

                # New port accepts a Neuro SDK game client.
                async with FakeNeuroGameClient(f"ws://127.0.0.1:{new_port}", game="PortSwap") as game:
                    await game.send_startup()
                    ack = await game.recv_message()
                    self.assertEqual(ack["command"], "startup")

                # Switching to an occupied port surfaces the bind error in status() and list_metadata().
                blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    blocker.bind(("127.0.0.1", 0))
                    blocker.listen(1)
                    busy_port = int(blocker.getsockname()[1])
                    pm.update_plugin_settings("neuro_sdk_bridge", {"port": busy_port})
                    self.assertTrue(await wait_until(lambda: bool(plugin.last_lifecycle_error), timeout=3.0))
                    self.assertIn("OSError", plugin.last_lifecycle_error)
                    self.assertFalse(plugin.is_listening)
                    self.assertIn("OSError", plugin.status()["lastError"])
                    meta = next(m for m in pm.list_metadata() if m["id"] == "neuro_sdk_bridge")
                    self.assertIn("OSError", meta.get("lastError", ""))
                    self.assertIn("OSError", meta["status"]["lastError"])

                    # Fixing the port while still enabled recovers and brings the bridge online.
                    recovery_port = _reserve_ephemeral_port()
                    while recovery_port in (old_port, new_port, busy_port):
                        recovery_port = _reserve_ephemeral_port()
                    pm.update_plugin_settings("neuro_sdk_bridge", {"port": recovery_port})
                    self.assertTrue(await wait_until(
                        lambda: plugin.is_listening and plugin.bound_port == recovery_port and not plugin.last_lifecycle_error,
                        timeout=3.0,
                    ))
                    async with FakeNeuroGameClient(f"ws://127.0.0.1:{recovery_port}", game="Recovered") as game:
                        await game.send_startup()
                        self.assertEqual((await game.recv_message())["command"], "startup")
                finally:
                    blocker.close()
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_port_edit_during_initial_bind_reconciles_to_newest_port_and_disable_before_stop_cleans_up(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        port_a = _reserve_ephemeral_port()
        port_b = _reserve_ephemeral_port()
        while port_b == port_a:
            port_b = _reserve_ephemeral_port()
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": port_a})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            bind_started = asyncio.Event()
            release_bind = asyncio.Event()
            assert plugin.server is not None
            real_start = plugin.server.start
            calls = {"n": 0}

            async def gated_start(host: str = "127.0.0.1", port: int = 8000) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    bind_started.set()
                    await release_bind.wait()
                await real_start(host=host, port=port)

            plugin.server.start = gated_start  # type: ignore[method-assign]
            start_task = asyncio.create_task(hooks.emit_async("on_studio_start", studio, None))
            await asyncio.wait_for(bind_started.wait(), timeout=2.0)

            # Edit port while initial bind is in flight.
            pm.update_plugin_settings("neuro_sdk_bridge", {"port": port_b})
            release_bind.set()
            await start_task

            self.assertTrue(await wait_until(lambda: plugin.is_listening and plugin.bound_port == port_b, timeout=3.0))
            with self.assertRaises(OSError):
                async with ws_connect(f"ws://127.0.0.1:{port_a}", open_timeout=1):
                    pass

            # Disabling the plugin immediately before on_studio_stop must await cleanup before stop returns.
            pm.set_enabled("neuro_sdk_bridge", False)
            await hooks.emit_async("on_studio_stop", studio, None)
            self.assertFalse(plugin.is_listening)
            with self.assertRaises(OSError):
                async with ws_connect(f"ws://127.0.0.1:{port_b}", open_timeout=1):
                    pass

        run(go())

    def test_origin_header_rejected_and_disconnected_session_evicted(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                # Browser Origin header is rejected with HTTP 403.
                with self.assertRaises(InvalidStatus) as ctx:
                    async with ws_connect(url, origin="http://evil.example", open_timeout=2):
                        pass
                self.assertEqual(ctx.exception.response.status_code, 403)
                assert plugin.server is not None
                self.assertEqual(plugin.server.stats["origins_rejected"], 1)

                # Connect, start session, then disconnect -> session is evicted cleanly.
                async with FakeNeuroGameClient(url, game="EphemeralSession") as game:
                    await game.send_startup()
                    await game.recv_message()
                    self.assertIsNotNone(plugin.server.sessions.get("EphemeralSession"))
                self.assertTrue(await wait_until(lambda: plugin.server.sessions.get("EphemeralSession") is None))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_connection_ownership_prevents_hijack_and_foreign_disconnect_wipe(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def fake_decider(_game, _state, _query, actions, _context_tail, _last_failure):
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="SharedName") as owner:
                    await owner.send_startup()
                    await owner.recv_message()
                    await owner.register_actions([{"name": "legit_move", "description": "Owner action"}])
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(
                        lambda: "legit_move" in (plugin.server.sessions.get("SharedName").actions if plugin.server.sessions.get("SharedName") else {})
                    ))

                    await owner.force_actions("Owner turn", ["legit_move"])
                    act = await owner.recv_action()

                    # A second connection reporting the same game name cannot hijack or spoof results.
                    async with FakeNeuroGameClient(url, game="SharedName") as intruder:
                        await intruder.send_startup()
                        await intruder.register_actions([{"name": "hijack_move", "description": "Bad"}])
                        await intruder.send_action_result(act["data"]["id"], success=True, message="Spoofed!")
                        await intruder.send_context("Spoofed context", silent=False)
                        self.assertTrue(await wait_until(lambda: plugin.server.stats["ownership_rejected"] >= 4))

                    # Intruder disconnected: owner's session, actions, and in-flight work MUST survive!
                    await asyncio.sleep(0.05)
                    session = plugin.server.sessions.get("SharedName")
                    self.assertIsNotNone(session)
                    assert session is not None
                    self.assertEqual(list(session.actions.keys()), ["legit_move"])
                    self.assertIsNotNone(session.in_flight)
                    self.assertFalse(any("Spoofed" in json.dumps(e) for e in studio.enqueued))

                    # Real owner resolves its own in-flight action cleanly.
                    await owner.send_action_result(act["data"]["id"], success=True, message="Owner resolved!")
                    self.assertTrue(await wait_until(lambda: session.pending_force is None and session.in_flight is None))
                    self.assertTrue(any(e["facts"].get("message") == "Owner resolved!" for e in studio.enqueued))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_handshake_register_unregister_deep_json_and_startup_clears_actions(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="Buckshot Roulette") as game:
                    await game.send_startup()
                    ack = await game.recv_message()
                    self.assertEqual(ack["command"], "startup")
                    self.assertNotIn("game", ack)
                    self.assertEqual(ack["data"]["session"]["displayName"], "Hikari")

                    await game.register_actions([
                        {"name": "shoot_dealer", "description": "Shoot the dealer"},
                        {"name": "shoot_self", "description": "Shoot yourself"},
                        {"name": "bad_schema", "description": "Bad", "schema": {"type": "object", "$ref": "#/x"}},
                    ])
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(
                        lambda: set(plugin.server.sessions.get("Buckshot Roulette").actions) == {"shoot_dealer", "shoot_self"}
                    ))
                    self.assertEqual(plugin.server.stats["actions_rejected_schema"], 1)

                    await game.unregister_actions(["shoot_self", "nonexistent"])
                    self.assertTrue(await wait_until(
                        lambda: list(plugin.server.sessions.get("Buckshot Roulette").actions) == ["shoot_dealer"]
                    ))

                    # Malformed, binary, and deeply nested JSON are ignored without killing the socket.
                    await game.send_raw(b"\x00\x01binary")
                    await game.send_raw("{broken json")
                    await game.send_raw('{"a":' * 120 + "1" + "}" * 120)
                    await game.send_raw(json.dumps({"command": "unknown/cmd", "game": "Buckshot Roulette"}))

                    # Second startup on the same connection still works and clears actions.
                    await game.send_startup()
                    ack2 = await game.recv_message()
                    self.assertEqual(ack2["command"], "startup")
                    self.assertEqual(plugin.server.sessions.get("Buckshot Roulette").actions, {})
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_force_action_with_schema_valid_data_and_fake_game_runner(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        calls: list[dict[str, Any]] = []

        async def fake_decider(game, state, query, actions, context_tail, last_failure):
            calls.append({
                "game": game, "state": state, "query": query,
                "actions": [a.name for a in actions], "context_tail": context_tail,
                "last_failure": last_failure,
            })
            return "choose_move", {"move": "attack", "power": 7}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                action_msg = await run_demo_session(url, game="Arena Demo", timeout=5.0, verbose=False)
                self.assertEqual(action_msg["command"], "action")
                self.assertNotIn("game", action_msg)
                self.assertEqual(action_msg["data"]["name"], "choose_move")
                decoded = json.loads(action_msg["data"]["data"])
                self.assertEqual(decoded, {"move": "attack", "power": 7})
                self.assertTrue(await wait_until(
                    lambda: any(e["kind"] == "game_action_result" for e in studio.enqueued)
                ))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["game"], "Arena Demo")
        self.assertIn("choose_move", calls[0]["actions"])

    def test_single_outstanding_action_slot_and_unregister_during_inference(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "proactive": True})
        pm.set_enabled("neuro_sdk_bridge", True)

        gate = asyncio.Event()
        slow_mode = {"on": False}

        async def fake_decider(_game, _state, query, actions, _context_tail, _last_failure):
            if slow_mode["on"]:
                await gate.wait()
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                assert plugin.server is not None
                plugin.server.configure(proactive_interval_sec=0.05)
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="SlotGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([
                        {"name": "idle_ping", "description": "Proactive action"},
                        {"name": "forced_move", "description": "Forced action"},
                    ])
                    # Proactive loop sends one action occupying the single slot.
                    proactive_act = await game.recv_action(timeout=2.0)
                    self.assertEqual(proactive_act["data"]["name"], "idle_ping")

                    # Force arrives while proactive action is still awaiting action/result -> MUST NOT send a second action!
                    await game.force_actions("Force now", ["forced_move"])
                    with self.assertRaises(asyncio.TimeoutError):
                        await game.recv_action(timeout=0.15)

                    # Once proactive result returns, the waiting force dispatches cleanly.
                    await game.send_action_result(proactive_act["data"]["id"], success=True)
                    forced_act = await game.recv_action(timeout=2.0)
                    self.assertEqual(forced_act["data"]["name"], "forced_move")
                    await game.send_action_result(forced_act["data"]["id"], success=True)

                    # Turn off proactive and test unregister-during-inference.
                    plugin.server.configure(proactive=False)
                    session = plugin.server.sessions.get("SlotGame")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: session.pending_force is None and session.in_flight is None))

                    slow_mode["on"] = True
                    await game.force_actions("Will be unregistered", ["forced_move"])
                    await asyncio.sleep(0.05)
                    await game.unregister_actions(["forced_move"])
                    self.assertTrue(await wait_until(lambda: "forced_move" not in session.actions))
                    gate.set()

                    # Decider finishes, but send-time re-check drops the removed action.
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["actions_dropped_unregistered"] == 1))
                    self.assertIsNone(session.in_flight)
                    with self.assertRaises(asyncio.TimeoutError):
                        await game.recv_action(timeout=0.15)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_proactive_decision_held_across_startup_reset_is_dropped_by_epoch(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "proactive": True})
        pm.set_enabled("neuro_sdk_bridge", True)

        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_proactive(_game, _state, _query, actions, _context_tail, _last_failure):
            entered.set()
            await release.wait()
            return actions[0].name, {}

        plugin.set_decider(slow_proactive)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                assert plugin.server is not None
                plugin.server.configure(proactive_interval_sec=0.05)
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="ResetGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "ping", "description": "Ping"}])
                    await asyncio.wait_for(entered.wait(), timeout=2.0)

                    # Slow down future proactive ticks without cancelling the in-flight proactive task,
                    # reset with same-connection startup, and re-register "ping".
                    plugin.server.configure(proactive_interval_sec=60.0)
                    await game.send_startup()
                    ack2 = await game.recv_message()
                    self.assertEqual(ack2["command"], "startup")
                    await game.register_actions([{"name": "ping", "description": "Ping v2"}])
                    session = plugin.server.sessions.get("ResetGame")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: "ping" in session.actions and session.epoch == 2))

                    # Release pre-reset proactive decision -> MUST NOT dispatch into epoch 2!
                    release.set()
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["actions_dropped_stale_epoch"] >= 1))
                    with self.assertRaises(asyncio.TimeoutError):
                        await game.recv_action(timeout=0.15)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_studio_stop_awaits_in_progress_websocket_teardown_after_live_disable(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            assert plugin.server is not None and plugin.server._server is not None
            srv = plugin.server._server
            real_wait_closed = srv.wait_closed
            wait_entered = asyncio.Event()
            allow_close = asyncio.Event()
            close_finished = False

            async def slow_wait_closed() -> None:
                nonlocal close_finished
                wait_entered.set()
                await allow_close.wait()
                await real_wait_closed()
                close_finished = True

            srv.wait_closed = slow_wait_closed  # type: ignore[method-assign]

            # Live disable starts teardown and blocks inside wait_closed().
            pm.set_enabled("neuro_sdk_bridge", False)
            await asyncio.wait_for(wait_entered.wait(), timeout=2.0)

            # Studio stop cancels the live-disable task, but MUST still await shielded teardown!
            stop_task = asyncio.create_task(hooks.emit_async("on_studio_stop", studio, None))
            await asyncio.sleep(0.06)
            self.assertFalse(stop_task.done(), "on_studio_stop returned before wait_closed() finished")
            self.assertFalse(close_finished)

            allow_close.set()
            await asyncio.wait_for(stop_task, timeout=2.0)
            self.assertTrue(close_finished)
            self.assertFalse(plugin.is_listening)

        run(go())

    def test_ephemeral_retry_exhaustion_and_epoch_failure_isolation(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        seen_failures: list[str | None] = []
        mode = {"stale_fail": False}
        stale_entered = asyncio.Event()
        stale_release = asyncio.Event()

        async def decider(_game, _state, query, actions, _context_tail, last_failure):
            if mode["stale_fail"]:
                stale_entered.set()
                await stale_release.wait()
                return "bogus_invalid_action", {}
            seen_failures.append(last_failure)
            return actions[0].name, {}

        plugin.set_decider(decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                assert plugin.server is not None
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="IsoGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "act", "description": "Do action"}])
                    session = plugin.server.sessions.get("IsoGame")
                    assert session is not None

                    # 1) Exhaust all retries on an ephemeral force: its failure text must stay off session.last_failure.
                    await game.force_actions("Ephemeral turn", ["act"], ephemeral_context=True)
                    for i in range(plugin.server.max_force_attempts):
                        a = await game.recv_action()
                        await game.send_action_result(
                            a["data"]["id"],
                            success=False,
                            message=f"EPHEMERAL_FAIL_SECRET_{i}",
                        )
                    self.assertTrue(await wait_until(lambda: session.pending_force is None and session.in_flight is None))
                    self.assertIsNone(session.last_failure)

                    # Subsequent non-ephemeral force must NOT see the exhausted ephemeral failure.
                    seen_failures.clear()
                    await game.force_actions("Normal turn", ["act"], ephemeral_context=False)
                    a_norm = await game.recv_action()
                    self.assertEqual(seen_failures, [None])
                    await game.send_action_result(a_norm["data"]["id"], success=True)
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    # 2) Pre-reset failing proactive decision cannot write session.last_failure or retry after startup;
                    #    fresh post-reset decision captures the new epoch and still dispatches cleanly.
                    mode["stale_fail"] = True
                    plugin.server.configure(proactive=True, proactive_interval_sec=0.05)
                    await asyncio.wait_for(stale_entered.wait(), timeout=2.0)
                    plugin.server.configure(proactive_interval_sec=60.0)

                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "act", "description": "Do action v2"}])
                    self.assertTrue(await wait_until(lambda: session.epoch == 2 and "act" in session.actions))

                    retries_before = plugin.server.stats["validation_retries"]
                    stale_release.set()
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["actions_dropped_stale_epoch"] >= 1))
                    self.assertIsNone(session.last_failure)
                    self.assertEqual(plugin.server.stats["validation_retries"], retries_before)

                    # Fresh post-reset decision captures epoch 2 and dispatches cleanly.
                    mode["stale_fail"] = False
                    seen_failures.clear()
                    await game.force_actions("Post-reset turn", ["act"])
                    a_post = await game.recv_action()
                    self.assertEqual(a_post["data"]["name"], "act")
                    self.assertEqual(seen_failures, [None])
                    await game.send_action_result(a_post["data"]["id"], success=True)
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

    def test_invalid_data_retries_once_then_succeeds_or_fails_gracefully(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        attempts: list[tuple[str | None, Any]] = []
        scripted_responses: list[tuple[str, dict[str, Any]]] = [
            ("cast", {"spell": "fire", "power": 99}),
            ("cast", {"spell": "fire", "power": 5}),
            ("cast", {"spell": "invalid_spell", "power": 2}),
            ("unregistered_action", {}),
        ]

        async def fake_decider(_game, _state, _query, _actions, _context_tail, last_failure):
            resp = scripted_responses.pop(0)
            attempts.append((last_failure, resp))
            return resp

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="Wizard Duel") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{
                        "name": "cast",
                        "description": "Cast a spell",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "spell": {"type": "string", "enum": ["fire", "ice"]},
                                "power": {"type": "integer", "minimum": 1, "maximum": 10},
                            },
                            "required": ["spell", "power"],
                            "additionalProperties": False,
                        },
                    }])

                    await game.force_actions("Cast something", ["cast"])
                    act = await game.recv_action()
                    self.assertEqual(act["data"]["name"], "cast")
                    self.assertEqual(json.loads(act["data"]["data"]), {"spell": "fire", "power": 5})
                    await game.send_action_result(act["data"]["id"], success=True)
                    assert plugin.server is not None
                    session = plugin.server.sessions.get("Wizard Duel")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    await game.force_actions("Cast again", ["cast"])
                    self.assertTrue(await wait_until(lambda: len(attempts) == 4 and session.pending_force is None))
                    with self.assertRaises(asyncio.TimeoutError):
                        await game.recv_action(timeout=0.15)
                    self.assertEqual(plugin.server.stats["validation_retries"], 2)
                    self.assertEqual(plugin.server.stats["decision_failures"], 1)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertIsNone(attempts[0][0])
        self.assertIn("Invalid action output", str(attempts[1][0]))
        self.assertIn("Invalid action output", str(attempts[3][0]))

    def test_failed_action_result_message_reaches_next_decision(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        seen_failures: list[str | None] = []

        async def fake_decider(_game, _state, _query, _actions, _context_tail, last_failure):
            seen_failures.append(last_failure)
            if last_failure and "locked" in last_failure:
                return "pick_lock", {}
            return "open_door", {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="Dungeon") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([
                        {"name": "open_door", "description": "Try opening the door"},
                        {"name": "pick_lock", "description": "Pick the lock"},
                    ])
                    await game.force_actions("Leave the room", ["open_door", "pick_lock"])

                    first = await game.recv_action()
                    self.assertEqual(first["data"]["name"], "open_door")
                    await game.send_action_result(
                        first["data"]["id"],
                        success=False,
                        message="The door is locked from the outside.",
                    )

                    second = await game.recv_action()
                    self.assertEqual(second["data"]["name"], "pick_lock")
                    await game.send_action_result(
                        second["data"]["id"],
                        success=True,
                        message="Click! The door swings open.",
                    )
                    assert plugin.server is not None
                    session = plugin.server.sessions.get("Dungeon")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertEqual(seen_failures[0], None)
        self.assertEqual(seen_failures[1], "The door is locked from the outside.")

    def test_one_force_at_a_time(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        decider_calls = 0

        async def fake_decider(_game, _state, _query, actions, _context_tail, _last_failure):
            nonlocal decider_calls
            decider_calls += 1
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="CardGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([
                        {"name": "play_a", "description": "Play A"},
                        {"name": "play_b", "description": "Play B"},
                    ])
                    await game.force_actions("First force", ["play_a"])
                    act1 = await game.recv_action()
                    self.assertEqual(act1["data"]["name"], "play_a")

                    await game.force_actions("Second overlapping force", ["play_b"])
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["forces_rejected_busy"] == 1))
                    self.assertEqual(decider_calls, 1)

                    await game.send_action_result(act1["data"]["id"], success=True)
                    session = plugin.server.sessions.get("CardGame")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    await game.force_actions("Next force", ["play_b"])
                    act2 = await game.recv_action()
                    self.assertEqual(act2["data"]["name"], "play_b")
                    await game.send_action_result(act2["data"]["id"], success=True)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertEqual(decider_calls, 2)

    def test_action_timeout_and_decision_deadline_paths(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "actionTimeoutSec": 0.15, "decisionTimeoutSec": 0.12})
        pm.set_enabled("neuro_sdk_bridge", True)

        seen_failures: list[str | None] = []
        hang = {"on": False}

        async def fake_decider(_game, _state, _query, actions, _context_tail, last_failure):
            seen_failures.append(last_failure)
            if hang["on"]:
                await asyncio.sleep(2.0)
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="SlowGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "wait_move", "description": "Slow move"}])

                    # 1) Action result watchdog timeout + late result discarded.
                    await game.force_actions("Take your turn", ["wait_move"])
                    act = await game.recv_action()
                    timed_out_id = act["data"]["id"]

                    assert plugin.server is not None
                    session = plugin.server.sessions.get("SlowGame")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["action_timeouts"] == 1, timeout=2.0))
                    self.assertIsNone(session.pending_force)
                    self.assertIn(timed_out_id, session.expired_action_ids)

                    enqueued_before = len(studio.enqueued)
                    await game.send_action_result(timed_out_id, success=True, message="Too late!")
                    await asyncio.sleep(0.08)
                    self.assertEqual(len(studio.enqueued), enqueued_before)
                    self.assertEqual(plugin.server.stats["action_results_ok"], 0)

                    # 2) Total decision deadline stops a hanging decider cleanly.
                    hang["on"] = True
                    await game.force_actions("Hanging turn", ["wait_move"])
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["decision_timeouts"] == 1, timeout=2.0))
                    self.assertIsNone(session.pending_force)
                    self.assertIsNone(session.in_flight)

                    # 3) Recovery force sees the decision-timeout failure and succeeds.
                    hang["on"] = False
                    await game.force_actions("Try again", ["wait_move"])
                    act2 = await game.recv_action()
                    await game.send_action_result(act2["data"]["id"], success=True)
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["action_results_ok"] == 1))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertIsNone(seen_failures[0])
        self.assertIn("timed out", str(seen_failures[1]))
        self.assertIn("Decision timed out", str(seen_failures[2]))

    def test_silent_context_and_ephemeral_force_never_leak_to_commentary(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        hook_events: list[dict[str, Any]] = []
        hooks.register("spy", "on_game_event", lambda _ctx, ev: hook_events.append(ev))
        captured_tails: list[list[dict[str, Any]]] = []

        async def fake_decider(_game, _state, _query, actions, context_tail, _last_failure):
            captured_tails.append(list(context_tail))
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="StealthGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.send_context("Internal HUD telemetry: stamina 42", silent=True)
                    await game.send_context("A guard spotted you!", silent=False)
                    await game.register_actions([{"name": "hide", "description": "Hide in shadows"}])
                    # Ephemeral force query/state MUST NOT be copied into commentary or context_log.
                    await game.force_actions(
                        "EPHEMERAL_SECRET_QUERY",
                        ["hide"],
                        state="EPHEMERAL_SECRET_STATE",
                        ephemeral_context=True,
                        priority="high",
                    )
                    act = await game.recv_action()
                    await game.send_action_result(
                        act["data"]["id"],
                        success=True,
                        message="EPHEMERAL_RESULT_SECRET",
                    )
                    assert plugin.server is not None
                    session = plugin.server.sessions.get("StealthGame")
                    assert session is not None
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))
                    self.assertFalse(any("EPHEMERAL_SECRET" in e.message for e in session.context_log))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        messages_seen = [c["message"] for c in captured_tails[0]]
        self.assertIn("Internal HUD telemetry: stamina 42", messages_seen)
        self.assertIn("A guard spotted you!", messages_seen)

        ctx_enqueued = [e for e in studio.enqueued if e["kind"] == "game_context"]
        self.assertEqual(len(ctx_enqueued), 1)
        self.assertEqual(ctx_enqueued[0]["facts"], {"game": "StealthGame", "message": "A guard spotted you!"})
        self.assertEqual(effective_speak(ctx_enqueued[0]), "maybe")
        self.assertFalse(any("stamina 42" in json.dumps(e) for e in studio.enqueued))
        self.assertFalse(any("EPHEMERAL_SECRET" in json.dumps(e) for e in studio.enqueued))
        self.assertFalse(any("EPHEMERAL_SECRET" in json.dumps(e) for e in hook_events))
        self.assertFalse(any("EPHEMERAL_RESULT_SECRET" in json.dumps(e) for e in studio.enqueued))
        self.assertFalse(any("EPHEMERAL_RESULT_SECRET" in json.dumps(e) for e in hook_events))

        silent_hook = [e for e in hook_events if e["kind"] == "game_context" and effective_speak(e) == "silent"]
        self.assertEqual(len(silent_hook), 1)

    def test_events_make_event_urgency_mapping_and_speech_auto_expiry(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def fake_decider(_game, _state, _query, actions, _context_tail, _last_failure):
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="Inscryption") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "ring_bell", "description": "End turn"}])

                    for prio in ("low", "medium", "high", "critical"):
                        await game.force_actions(f"Turn ({prio})", ["ring_bell"], priority=prio)
                        act = await game.recv_action()
                        await game.send_action_result(
                            act["data"]["id"],
                            success=True,
                            message=f"Bell rung at {prio}",
                        )
                        assert plugin.server is not None
                        session = plugin.server.sessions.get("Inscryption")
                        assert session is not None
                        self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    # Speech with explicit speech/ended
                    await game.send_speech_started("line-1", "Leshy", text="Play a card.", reply="always")
                    await game.send_speech_ended("line-1")
                    self.assertTrue(await wait_until(lambda: any(e["kind"] == "speech" for e in studio.enqueued)))

                    # Speech without speech/ended auto-closes at expected_duration_ms.
                    await game.send_speech_started(
                        "line-2", "Leshy", text="The lantern flickers.", reply="maybe", expected_duration_ms=80,
                    )
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["speech_expired"] == 1, timeout=2.0))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        results = [e for e in studio.enqueued if e["kind"] == "game_action_result"]
        self.assertEqual(len(results), 4)
        for prio, ev in zip(("low", "medium", "high", "critical"), results):
            self.assertEqual(ev["source"], "neuro:Inscryption")
            self.assertEqual(effective_speak(ev), "maybe")
            self.assertEqual(effective_urgency(ev), prio)
            self.assertGreater(ev.get("expires_at", 0.0), 0.0)
            self.assertEqual(ev["facts"]["message"], f"Bell rung at {prio}")

        speech = [e for e in studio.enqueued if e["kind"] == "speech"]
        self.assertEqual(len(speech), 2)
        self.assertEqual(speech[0]["facts"]["text"], "Play a card.")
        self.assertEqual(speech[1]["facts"]["text"], "The lantern flickers.")

    def test_an_action_result_in_personal_is_still_recorded_as_a_game_fact(self) -> None:
        """Game results are public whatever the mode: in Personal the narrator refuses the result (it is not voiced),
        but it is recorded like an ET map result, so a later public prompt has it."""
        class PersonalStudio(FakeStudio):
            def __init__(self) -> None:
                super().__init__()
                self.facts: list[str] = []

            def enqueue_commentary(self, event: dict[str, Any]) -> bool:
                self.enqueued.append(event)
                return False                                     # Personal: no public lane takes it

            def record_round_result(self, sentence: str) -> None:
                self.facts.append(sentence)

        studio = PersonalStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def fake_decider(_game, _state, _query, actions, _context_tail, _last_failure):
            return actions[0].name, {}

        plugin.set_decider(fake_decider)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                async with FakeNeuroGameClient(f"ws://127.0.0.1:{plugin.bound_port}", game="Inscryption") as game:
                    await game.send_startup()
                    await game.recv_message()
                    await game.register_actions([{"name": "ring_bell", "description": "End turn"}])
                    await game.force_actions("Your turn", ["ring_bell"])
                    act = await game.recv_action()
                    await game.send_action_result(act["data"]["id"], success=True, message="The bell rang; Leshy lost a candle.")
                    self.assertTrue(await wait_until(lambda: bool(studio.facts)))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertEqual(len(studio.facts), 1, studio.facts)
        self.assertIn("The bell rang; Leshy lost a candle.", studio.facts[0])
        self.assertIn("Inscryption", studio.facts[0])

    def test_default_decide_reuses_hikari_decision_engine_and_gateway(self) -> None:
        studio = FakeStudio()
        studio.decisions = SimpleNamespace(
            resolve_decider=lambda: "pplx",
            cfg={"decisionMode": "pplx"},
            get_mood_state=lambda: {"valence": 0.1, "arousal": 0.1, "label": "calm, at baseline"},
        )
        gateway_calls: list[dict[str, Any]] = []

        class FakeGateway:
            def chat_request(self, messages, **kw):
                gateway_calls.append({"messages": messages, "kw": kw})
                return "http://127.0.0.1:9/v1/chat/completions", {}, {"model": "test", "messages": messages}

        studio.ai = SimpleNamespace(cfg={}, gateway=FakeGateway())
        _hooks, _pm, plugin = _load_bridge(studio)

        async def go() -> None:
            actions_simple = [
                ActionSpec("stand", "Stand pat"),
                ActionSpec("hit", "Draw another card"),
            ]
            mocked_td = AsyncMock(return_value={"action": "hit"})
            with patch.dict(plugin.decide.__globals__, {"run_typed_decision": mocked_td}):
                name, data = await plugin.decide("Blackjack", "Hand: 12", "Hit or stand?", actions_simple, [], None)
                self.assertEqual((name, data), ("hit", {}))
                self.assertEqual(mocked_td.await_count, 1)

            actions_param = [
                ActionSpec("bet", "Place a bet", schema={
                    "type": "object",
                    "properties": {"amount": {"type": "integer", "minimum": 1}},
                    "required": ["amount"],
                }),
                ActionSpec("fold", "Fold hand"),
            ]
            with patch.dict(plugin.decide.__globals__, {
                "run_typed_decision": AsyncMock(return_value={"action": "bet"}),
                "complete_openai_compat": AsyncMock(return_value='{"amount": 50}'),
            }):
                name2, data2 = await plugin.decide("Poker", "Pot: 100", "Bet or fold?", actions_param, [], None)
                self.assertEqual((name2, data2), ("bet", {"amount": 50}))

        run(go())
        self.assertEqual(len(gateway_calls), 1)


# ---------------------------------------------------------------------------
# 4. Production commentary enqueue/drain delivery test (real server.build_app)
# ---------------------------------------------------------------------------

class ProductionCommentaryDeliveryTests(unittest.TestCase):
    def test_neuro_bridge_event_reaches_narrator_through_production_build_app(self) -> None:
        """Drive a live Neuro SDK context message through server.build_app's REAL enqueue_commentary
        and drain_commentary worker, verifying it is NOT dropped and reaches the narrator LLM."""

        async def go() -> None:
            narrator_requests: list[dict[str, Any]] = []

            async def fake_chat(req: web.Request) -> web.Response:
                body = await req.json()
                narrator_requests.append(body)
                return web.json_response({
                    "choices": [{"message": {"content": "Whoa, Leshy just slapped a Grizzly on the board!"}}]
                })

            llm_app = web.Application()
            llm_app.router.add_post("/v1/chat/completions", fake_chat)
            llm_runner = web.AppRunner(llm_app)
            await llm_runner.setup()
            llm_site = web.TCPSite(llm_runner, "127.0.0.1", 0)
            await llm_site.start()
            llm_port = llm_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

            orig_prune = server._prune_audio_cache
            server._prune_audio_cache = lambda keep=20: None  # type: ignore[assignment]
            try:
                with tempfile.TemporaryDirectory(prefix="hikari-neuro-prod-") as td:
                    tmp = Path(td)
                    (tmp / "cfg").mkdir(exist_ok=True)
                    ai = AICompanion(tmp / "audio")
                    ai.update_config({
                        "brainMode": "vercel_fish",
                        "ttsProvider": "fish",
                        "ttsEnabled": False,
                        "vercelApiKey": "local-test-key",
                        "vercelModel": "qwen/qwen3-test",
                        "gatewayReasoningEffort": "none",
                    })
                    ai.gateway.base_url = f"http://127.0.0.1:{llm_port}/v1"

                    class ProdRuntime(server.StudioRuntime):
                        def __init__(self) -> None:
                            self.config = ConfigStore(tmp / "cfg" / "settings.json")
                            self.config.data["ai"].update({
                                "twitchChatEnabled": False,
                                "twitchOutputReview": False,
                                "segmentedPlayback": False,
                            })
                            self.config.data["studio"] = {"mode": "stream"}   # live: the narrator speaks
                            self.ai = ai
                            self.lipsync = LiveLipSyncEngine()
                            self.rig = SimpleNamespace(
                                trigger_temp_action=lambda *a, **k: None,
                                trigger_barge_in=lambda: None,
                                trigger_emote=lambda *a, **k: None,
                                get_interaction_state=lambda: "idle",
                            )
                            self.hooks = HookRegistry()
                            self.plugins = PluginManager(HERE / "plugins", self.hooks)
                            self.plugins.discover_and_load(self)
                            self.receipts = server.Receipts()
                            self.decisions = SimpleNamespace(
                                resolve_decider=lambda: "heuristic",
                                cfg={},
                                decide=AsyncMock(return_value=Decision(source="reply")),
                                get_mood_state=lambda: {"valence": 0.3, "arousal": 0.4, "label": "upbeat and energetic"},
                            )
                            self.decide_and_apply = AsyncMock(return_value=Decision(source="user"))
                            self.ensure_memory = AsyncMock()
                            self.memory = SimpleNamespace(close=AsyncMock(), last_recall=[], last_recall_ms=0.0)
                            self.onair = None
                            self._shutdown_task = None
                            self._fish_ended_on_shutdown = True
                            self._chat_turn = None
                            self._segment_player = None
                            self._active_speech = None
                            self._subtitle = ""
                            self._interaction_state = "idle"
                            self._turn_tasks: set = set()
                            self._write_tasks: set = set()
                            self._wave_task = None
                            self._pending_reply_emote = None
                            self._pending_reply_at = 0.0
                            self._bg: set = set()
                            self.onair_lines: list[tuple[str, str]] = []

                        def start_loop(self, _loop: Any) -> None:
                            pass

                        def stop_loop(self) -> None:
                            pass

                        def _viewer_lanes(self, exclude: Any = None) -> list[Any]:
                            return []

                        def spawn(self, coro: Any) -> asyncio.Task:
                            t = asyncio.ensure_future(coro)
                            self._bg.add(t)
                            t.add_done_callback(self._bg.discard)
                            return t

                        def set_interaction(self, state: str) -> None:
                            self._interaction_state = state

                        async def apply_decision(self, _d: Any) -> None:
                            pass

                        def onair_block(self, skip: Any = (), kinds: Any = None) -> str:
                            return ""

                        async def onair_record(self, lane: str, text: str, **_k: Any) -> bool:
                            self.onair_lines.append((lane, text))
                            return True

                    rt = ProdRuntime()
                    rt.plugins.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
                    rt.plugins.set_enabled("neuro_sdk_bridge", True)
                    bridge = rt.plugins.plugins["neuro_sdk_bridge"]

                    app = server.build_app(rt)
                    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
                        self.assertNotEqual(client.server.port, 8800)
                        self.assertTrue(bridge.is_listening)
                        url = f"ws://127.0.0.1:{bridge.bound_port}"
                        async with FakeNeuroGameClient(url, game="Inscryption") as game:
                            await game.send_startup()
                            await game.recv_message()
                            await game.send_context(
                                "Leshy played a Grizzly right in front of your Stoat!",
                                silent=False,
                            )
                            delivered = await wait_until(lambda: bool(rt.onair_lines), timeout=6.0)
                            self.assertTrue(delivered, f"Narrator did not deliver event; reqs={narrator_requests}")

                    self.assertTrue(narrator_requests)
                    prompt_blob = json.dumps(narrator_requests[0]["messages"])
                    self.assertIn("Grizzly", prompt_blob)
                    self.assertIn("Inscryption", prompt_blob)
                    self.assertEqual(rt.onair_lines[0][0], "commentary")
            finally:
                server._prune_audio_cache = orig_prune  # type: ignore[assignment]
                await llm_runner.cleanup()
                await http_pool.aclose()

        run(go())


if __name__ == "__main__":
    unittest.main(verbosity=2)
