"""Tests for the Neuro SDK game bridge, pure protocol layer, and core game-integration hooks.

Runs fully offline on ephemeral 127.0.0.1 ports using injected fake deciders (never port 8000,
never Studio, never live API calls).

    py -3.13 -B tests/test_neuro_sdk_bridge.py
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core.events import HOOK_NAMES, HookRegistry  # noqa: E402
from core.game_events import effective_speak, effective_urgency, make_event  # noqa: E402
from core.plugins import GameIntegrationPlugin, PluginManager  # noqa: E402
from modules.neuro_sdk import (  # noqa: E402
    ActionSpec,
    GameSession,
    HAS_JSONSCHEMA,
    UNSUPPORTED_SCHEMA_KEYWORDS,
    find_unsupported_schema_keywords,
    parse_client_message,
    strip_unsupported_schema_keywords,
    validate_action_data,
    validate_action_schema,
)
from plugins.neuro_sdk_bridge import NeuroSdkBridgePlugin, sanitize_neuro_settings  # noqa: E402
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


def _load_bridge(studio: FakeStudio) -> tuple[HookRegistry, PluginManager, Any]:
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

    def test_game_integration_base_class_skipped_and_lifecycle_works(self) -> None:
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
            # Disabled by default: studio start does not start it, describe returns empty.
            await hooks.emit_async("on_studio_start", studio, None)
            self.assertEqual(dummy.starts, 0)
            ctx_disabled = await hooks.emit_async("on_prompt_context", studio, {})
            self.assertNotIn("Dummy state", ctx_disabled)

            # Live enable after studio start starts it automatically.
            pm.set_enabled(dummy.id, True)
            self.assertTrue(await wait_until(lambda: dummy.starts == 1))
            ctx_enabled = await hooks.emit_async("on_prompt_context", studio, {})
            self.assertIn("Dummy state", ctx_enabled)

            # emit_game_event notifies on_game_event for all events, but skips enqueue_commentary for silent.
            silent_ev = make_event("game_context", source="dummy", facts={"m": "quiet"}, speak="silent")
            loud_ev = make_event("game_context", source="dummy", facts={"m": "loud"}, speak="maybe")
            self.assertFalse(dummy.emit_game_event(silent_ev))
            self.assertTrue(dummy.emit_game_event(loud_ev))
            self.assertEqual(len(observed), 2)
            self.assertEqual(len(studio.enqueued), 1)
            self.assertEqual(studio.enqueued[0]["facts"]["m"], "loud")

            # Live disable stops it.
            pm.set_enabled(dummy.id, False)
            self.assertTrue(await wait_until(lambda: dummy.stops == 1))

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
# 2. Pure protocol & schema validation (modules/neuro_sdk.py)
# ---------------------------------------------------------------------------

class NeuroProtocolUnitTests(unittest.TestCase):
    def test_parse_ignores_malformed_binary_and_unknown_commands(self) -> None:
        self.assertIsNone(parse_client_message(b'{"command":"startup","game":"G"}'))
        self.assertIsNone(parse_client_message("{not json"))
        self.assertIsNone(parse_client_message("[]"))
        self.assertIsNone(parse_client_message(json.dumps({"command": "startup"})))
        self.assertIsNone(parse_client_message(json.dumps({"command": "vendor/custom", "game": "G"})))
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

    def test_schema_validation_both_jsonschema_and_minimal_fallback(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "move": {"type": "string", "enum": ["attack", "defend"], "description": "ignored keyword"},
                "power": {"type": "integer", "minimum": 1, "maximum": 10},
                "tags": {"type": "array", "items": {"type": "string", "minLength": 2}, "uniqueItems": True},
                "title": {"type": "string", "pattern": "^[A-Z]"},
            },
            "required": ["move", "power"],
            "additionalProperties": False,
        }
        # Property named "title" must NOT be flagged, while schema keywords "description" and "additionalProperties" MUST be.
        unsupported = find_unsupported_schema_keywords(schema)
        self.assertIn("description", unsupported)
        self.assertIn("additionalProperties", unsupported)
        self.assertNotIn("title", unsupported)
        self.assertIn("$ref", UNSUPPORTED_SCHEMA_KEYWORDS)
        cleaned = strip_unsupported_schema_keywords(schema)
        self.assertNotIn("additionalProperties", cleaned)
        self.assertIn("title", cleaned["properties"])

        modes = [False, True] if HAS_JSONSCHEMA else [False]
        for use_js in modes:
            ok, err = validate_action_data(schema, {"move": "attack", "power": 5, "tags": ["aa", "bb"], "title": "Hero"}, use_jsonschema=use_js)
            self.assertTrue(ok, f"use_jsonschema={use_js}: {err}")

            # bool is NOT an integer in JSON Schema
            ok_bool, _ = validate_action_data(schema, {"move": "attack", "power": True}, use_jsonschema=use_js)
            self.assertFalse(ok_bool, f"use_jsonschema={use_js} accepted bool as int")

            # missing required field
            ok_req, _ = validate_action_data(schema, {"move": "attack"}, use_jsonschema=use_js)
            self.assertFalse(ok_req)

            # out-of-range minimum / maximum
            ok_min, _ = validate_action_data(schema, {"move": "attack", "power": 0}, use_jsonschema=use_js)
            self.assertFalse(ok_min)

            # bad enum
            ok_enum, _ = validate_action_data(schema, {"move": "fly", "power": 3}, use_jsonschema=use_js)
            self.assertFalse(ok_enum)

            # duplicate array items with uniqueItems=True
            ok_dup, _ = validate_action_data(schema, {"move": "attack", "power": 3, "tags": ["aa", "aa"]}, use_jsonschema=use_js)
            self.assertFalse(ok_dup)

            # pattern mismatch
            ok_pat, _ = validate_action_data(schema, {"move": "attack", "power": 3, "title": "lower"}, use_jsonschema=use_js)
            self.assertFalse(ok_pat)

            # parameterless action rejects unexpected arguments
            self.assertEqual(validate_action_data(None, {}, use_jsonschema=use_js)[0], True)
            self.assertEqual(validate_action_data(None, {"extra": 1}, use_jsonschema=use_js)[0], False)

        self.assertFalse(validate_action_schema({"type": "array"})[0])
        self.assertTrue(validate_action_schema({})[0])

    def test_ephemeral_vs_persistent_force_context(self) -> None:
        session = GameSession("DeckGame")
        session.register_actions([ActionSpec("draw", "Draw a card")])

        force, err = session.begin_force(
            state="Secret temporary board", query="Pick fast", action_names=("draw",), ephemeral_context=True,
        )
        self.assertIsNotNone(force)
        self.assertIsNone(err)
        session.register_in_flight("id-1", "draw", {}, from_force=True, timeout_sec=10.0)
        session.resolve_action_result("id-1", success=True)
        self.assertEqual(len(session.context_log), 0)

        force2, err2 = session.begin_force(
            state="Turn 2 board", query="Play card", action_names=("draw",), ephemeral_context=False,
        )
        self.assertIsNotNone(force2)
        self.assertIsNone(err2)
        session.register_in_flight("id-2", "draw", {}, from_force=True, timeout_sec=10.0)
        session.resolve_action_result("id-2", success=True)
        self.assertEqual(len(session.context_log), 1)
        self.assertIn("Turn 2 board", session.context_log[0].message)


# ---------------------------------------------------------------------------
# 3. Plugin discovery, settings sanitization, and full WebSocket integration
# ---------------------------------------------------------------------------

class NeuroSdkBridgeIntegrationTests(unittest.TestCase):
    def test_discovered_disabled_by_default_and_nothing_listening(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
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
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 8000)
        self.assertFalse(plugin.settings["proactive"])
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 1.0)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 120.0)

        # Privileged ports, booleans, NaN, and remote hosts are ignored.
        pm.update_plugin_settings("neuro_sdk_bridge", {
            "host": "192.168.1.50",
            "port": 80,
            "proactiveIntervalSec": float("nan"),
            "actionTimeoutSec": True,
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 8000)
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 1.0)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 120.0)

        # Valid loopback + valid port + valid toggles apply cleanly.
        pm.update_plugin_settings("neuro_sdk_bridge", {
            "host": "localhost",
            "port": 0,
            "proactive": True,
            "proactiveIntervalSec": 12.5,
            "actionTimeoutSec": 0.25,
        })
        self.assertEqual(plugin.settings["host"], "127.0.0.1")
        self.assertEqual(plugin.settings["port"], 0)
        self.assertTrue(plugin.settings["proactive"])
        self.assertEqual(plugin.settings["proactiveIntervalSec"], 12.5)
        self.assertEqual(plugin.settings["actionTimeoutSec"], 0.25)

        # Direct helper sanity check
        self.assertEqual(sanitize_neuro_settings("not-a-dict"), {})  # type: ignore[arg-type]

    def test_enabling_and_studio_start_listens_on_loopback_only(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "host": "0.0.0.0"})
        pm.set_enabled("neuro_sdk_bridge", True)
        self.assertFalse(plugin.is_listening)  # not started until on_studio_start

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                self.assertTrue(plugin.is_listening)
                self.assertEqual(plugin.bound_host, "127.0.0.1")
                self.assertIsNotNone(plugin.bound_port)
                self.assertGreater(plugin.bound_port or 0, 0)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)
            self.assertFalse(plugin.is_listening)

        run(go())

    def test_handshake_register_unregister_and_startup_clears_actions(self) -> None:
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
                    ])
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(
                        lambda: set(plugin.server.sessions.get_or_create("Buckshot Roulette").actions) == {"shoot_dealer", "shoot_self"}
                    ))

                    await game.unregister_actions(["shoot_self", "nonexistent"])
                    self.assertTrue(await wait_until(
                        lambda: list(plugin.server.sessions.get_or_create("Buckshot Roulette").actions) == ["shoot_dealer"]
                    ))

                    # Malformed/binary frames are silently ignored without disconnecting.
                    await game.send_raw(b"\x00\x01binary")
                    await game.send_raw("{broken json")
                    await game.send_raw(json.dumps({"command": "unknown/cmd", "game": "Buckshot Roulette"}))

                    # Second startup clears previously registered actions.
                    await game.send_startup()
                    ack2 = await game.recv_message()
                    self.assertEqual(ack2["command"], "startup")
                    self.assertEqual(plugin.server.sessions.get_or_create("Buckshot Roulette").actions, {})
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

    def test_invalid_data_retries_once_then_succeeds_or_fails_gracefully(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        attempts: list[tuple[str | None, Any]] = []
        scripted_responses: list[tuple[str, dict[str, Any]]] = [
            # Force 1: first output invalid (power out of range), second valid -> succeeds on retry
            ("cast", {"spell": "fire", "power": 99}),
            ("cast", {"spell": "fire", "power": 5}),
            # Force 2: both attempts invalid -> graceful failure, no action sent to game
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
                        },
                    }])

                    # Force 1: retry succeeds
                    await game.force_actions("Cast something", ["cast"])
                    act = await game.recv_action()
                    self.assertEqual(act["data"]["name"], "cast")
                    self.assertEqual(json.loads(act["data"]["data"]), {"spell": "fire", "power": 5})
                    await game.send_action_result(act["data"]["id"], success=True)
                    assert plugin.server is not None
                    session = plugin.server.sessions.get_or_create("Wizard Duel")
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    # Force 2: invalid twice -> graceful failure, no action sent, force cleared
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
        self.assertIsNotNone(attempts[1][0])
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
                    session = plugin.server.sessions.get_or_create("Dungeon")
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

                    # Send a second force while the first is still awaiting action/result.
                    await game.force_actions("Second overlapping force", ["play_b"])
                    assert plugin.server is not None
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["forces_rejected_busy"] == 1))
                    self.assertEqual(decider_calls, 1)

                    # Finish first force -> second force can now be accepted.
                    await game.send_action_result(act1["data"]["id"], success=True)
                    session = plugin.server.sessions.get_or_create("CardGame")
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    await game.force_actions("Next force", ["play_b"])
                    act2 = await game.recv_action()
                    self.assertEqual(act2["data"]["name"], "play_b")
                    await game.send_action_result(act2["data"]["id"], success=True)
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertEqual(decider_calls, 2)

    def test_action_timeout_path_and_late_result_discarded(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0, "actionTimeoutSec": 0.15})
        pm.set_enabled("neuro_sdk_bridge", True)

        seen_failures: list[str | None] = []

        async def fake_decider(_game, _state, _query, actions, _context_tail, last_failure):
            seen_failures.append(last_failure)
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
                    await game.force_actions("Take your turn", ["wait_move"])
                    act = await game.recv_action()
                    timed_out_id = act["data"]["id"]

                    assert plugin.server is not None
                    session = plugin.server.sessions.get_or_create("SlowGame")
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["action_timeouts"] == 1, timeout=2.0))
                    self.assertIsNone(session.pending_force)
                    self.assertIn(timed_out_id, session.expired_action_ids)

                    # Late action/result is silently discarded (no commentary, no ok counter increment).
                    enqueued_before = len(studio.enqueued)
                    await game.send_action_result(timed_out_id, success=True, message="Too late!")
                    await asyncio.sleep(0.08)
                    self.assertEqual(len(studio.enqueued), enqueued_before)
                    self.assertEqual(plugin.server.stats["action_results_ok"], 0)

                    # Next force succeeds and receives the timeout reason in last_failure.
                    await game.force_actions("Try again", ["wait_move"])
                    act2 = await game.recv_action()
                    await game.send_action_result(act2["data"]["id"], success=True)
                    self.assertTrue(await wait_until(lambda: plugin.server.stats["action_results_ok"] == 1))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        self.assertIsNone(seen_failures[0])
        self.assertIsNotNone(seen_failures[1])
        self.assertIn("timed out", str(seen_failures[1]))

    def test_silent_context_stored_for_decisions_and_not_voiced(self) -> None:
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
                    await game.force_actions("React", ["hide"], silent=True)
                    act = await game.recv_action()
                    await game.send_action_result(act["data"]["id"], success=True)
                    assert plugin.server is not None
                    session = plugin.server.sessions.get_or_create("StealthGame")
                    self.assertTrue(await wait_until(lambda: session.pending_force is None))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        # Silent context reached the decider's context_tail...
        self.assertTrue(captured_tails)
        messages_seen = [c["message"] for c in captured_tails[0]]
        self.assertIn("Internal HUD telemetry: stamina 42", messages_seen)
        self.assertIn("A guard spotted you!", messages_seen)

        # ...and was NEVER enqueued on studio.enqueue_commentary!
        ctx_enqueued = [e for e in studio.enqueued if e["kind"] == "game_context"]
        self.assertEqual(len(ctx_enqueued), 1)
        self.assertEqual(ctx_enqueued[0]["facts"], {"game": "StealthGame", "message": "A guard spotted you!"})
        self.assertEqual(effective_speak(ctx_enqueued[0]), "maybe")
        self.assertFalse(any("stamina 42" in json.dumps(e) for e in studio.enqueued))

        # Meanwhile on_game_event saw both (silent tagged speak="silent").
        silent_hook = [e for e in hook_events if e["kind"] == "game_context" and effective_speak(e) == "silent"]
        self.assertEqual(len(silent_hook), 1)

    def test_events_use_make_event_with_source_speak_and_urgency_mapping(self) -> None:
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
                        session = plugin.server.sessions.get_or_create("Inscryption")
                        self.assertTrue(await wait_until(lambda: session.pending_force is None))

                    # Speech started/ended maps cleanly to speech_event.
                    await game.send_speech_started("line-1", "Leshy", text="Play a card.", reply="always")
                    await game.send_speech_ended("line-1")
                    self.assertTrue(await wait_until(lambda: any(e["kind"] == "speech" for e in studio.enqueued)))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())
        results = [e for e in studio.enqueued if e["kind"] == "game_action_result"]
        self.assertEqual(len(results), 4)
        for prio, ev in zip(("low", "medium", "high", "critical"), results):
            self.assertEqual(ev["source"], "neuro:Inscryption")
            self.assertEqual(effective_speak(ev), "maybe")
            self.assertEqual(effective_urgency(ev), prio)
            self.assertEqual(ev["facts"]["game"], "Inscryption")
            self.assertEqual(ev["facts"]["action"], "ring_bell")
            self.assertEqual(ev["facts"]["message"], f"Bell rung at {prio}")

        forces = [e for e in studio.enqueued if e["kind"] == "game_force"]
        self.assertEqual([effective_urgency(e) for e in forces], ["low", "medium", "high", "critical"])

        speech = [e for e in studio.enqueued if e["kind"] == "speech"]
        self.assertEqual(len(speech), 1)
        self.assertEqual(speech[0]["source"], "neuro:Inscryption")
        self.assertEqual(effective_speak(speech[0]), "always")
        self.assertEqual(speech[0]["facts"]["speaker"], "Leshy")

    def test_proposals_reregister_and_shutdown_flow(self) -> None:
        studio = FakeStudio()
        hooks, pm, plugin = _load_bridge(studio)
        pm.update_plugin_settings("neuro_sdk_bridge", {"port": 0})
        pm.set_enabled("neuro_sdk_bridge", True)

        async def go() -> None:
            await hooks.emit_async("on_studio_start", studio, None)
            try:
                url = f"ws://127.0.0.1:{plugin.bound_port}"
                async with FakeNeuroGameClient(url, game="ShutGame") as game:
                    await game.send_startup()
                    await game.recv_message()
                    assert plugin.server is not None

                    self.assertEqual(await plugin.server.request_reregister_all("ShutGame"), 1)
                    msg1 = await game.recv_message()
                    self.assertEqual(msg1, {"command": "actions/reregister_all"})

                    self.assertEqual(await plugin.server.request_graceful_shutdown("ShutGame", wants_shutdown=True), 1)
                    msg2 = await game.recv_message()
                    self.assertEqual(msg2, {"command": "shutdown/graceful", "data": {"wants_shutdown": True}})

                    self.assertEqual(await plugin.server.request_immediate_shutdown("ShutGame"), 1)
                    msg3 = await game.recv_message()
                    self.assertEqual(msg3, {"command": "shutdown/immediate"})

                    await game.send_shutdown_ready()
                    session = plugin.server.sessions.get_or_create("ShutGame")
                    self.assertTrue(await wait_until(lambda: session.shutdown_ready))
            finally:
                await hooks.emit_async("on_studio_stop", studio, None)

        run(go())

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
        hooks, pm, plugin = _load_bridge(studio)
        _ = hooks, pm

        async def go() -> None:
            # Parameterless choice goes purely through run_typed_decision.
            actions_simple = [
                ActionSpec("stand", "Stand pat"),
                ActionSpec("hit", "Draw another card"),
            ]
            mocked_td = AsyncMock(return_value={"action": "hit"})
            with patch.dict(plugin.decide.__globals__, {"run_typed_decision": mocked_td}):
                name, data = await plugin.decide("Blackjack", "Hand: 12", "Hit or stand?", actions_simple, [], None)
                self.assertEqual((name, data), ("hit", {}))
                self.assertEqual(mocked_td.await_count, 1)

            # Parameterized action uses run_typed_decision + Hikari's gateway complete_openai_compat.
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
