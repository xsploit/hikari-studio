"""Hikari Studio plugin: Neuro SDK-compatible game bridge.

Runs a local loopback WebSocket server speaking the official VedalAI Neuro SDK
protocol so Hikari can play compatible indie games/mods and comment on them
through the shared ``core.game_events`` contract.

Silent-context policy:
    Incoming ``context`` messages with ``silent: true`` are stored in the game's
    session context log for future decisions and broadcast to ``on_game_event``
    with ``speak="silent"``, and are **never** enqueued onto
    ``studio.enqueue_commentary``.

Ephemeral-force policy:
    ``actions/force`` messages with ``ephemeral_context: true`` keep their
    ``state`` and ``query`` strictly scoped to the force's lifetime: they are
    neither persisted to ``context_log`` nor copied into a commentary event.
"""
from __future__ import annotations

import json
import math
from typing import Any

from core.game_events import make_event, speech_event
from core.plugins import GameIntegrationPlugin
from modules.decision_engine import ChoiceQuestion, TYPED_DECIDERS, run_typed_decision
from modules.neuro_sdk import (
    ActionSpec,
    DEFAULT_ACTION_TIMEOUT_SEC,
    DEFAULT_DECISION_TIMEOUT_SEC,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PROACTIVE_INTERVAL_SEC,
    DecideCallback,
    InFlightAction,
    NeuroSdkServer,
    PRIORITY_TO_QUEUE_PRIORITY,
    PRIORITY_TO_URGENCY,
    PendingForce,
    SpeechLine,
)
from modules.vercel_gateway import complete_openai_compat

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def sanitize_neuro_settings(patch: dict[str, Any], current: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return only sanitized setting updates for :class:`NeuroSdkBridgePlugin`.

    - ``host``: strictly loopback (``127.0.0.1``; ``localhost`` normalized to ``127.0.0.1``).
    - ``port``: ``0`` (ephemeral) or ``1024..65535`` (never privileged ports or booleans).
    - ``proactive``: ``bool`` only.
    - ``proactiveIntervalSec``: finite float clamped to ``[1.0, 300.0]``.
    - ``actionTimeoutSec``: finite float clamped to ``[0.05, 120.0]``.
    - ``decisionTimeoutSec``: finite float clamped to ``[0.05, 60.0]``.
    """
    _ = current
    if not isinstance(patch, dict):
        return {}
    clean: dict[str, Any] = {}

    if "host" in patch and isinstance(patch["host"], str):
        host = patch["host"].strip().lower()
        if host in _ALLOWED_LOOPBACK_HOSTS:
            clean["host"] = "127.0.0.1"

    if "port" in patch and not isinstance(patch["port"], bool):
        raw_port = patch["port"]
        if isinstance(raw_port, (int, str)):
            try:
                parsed = int(raw_port)
            except (TypeError, ValueError):
                parsed = -1
            if parsed == 0 or 1024 <= parsed <= 65535:
                clean["port"] = parsed

    if "proactive" in patch and isinstance(patch["proactive"], bool):
        clean["proactive"] = patch["proactive"]

    for key, low, high in (
        ("proactiveIntervalSec", 1.0, 300.0),
        ("actionTimeoutSec", 0.05, 120.0),
        ("decisionTimeoutSec", 0.05, 60.0),
    ):
        if key in patch and not isinstance(patch[key], bool):
            try:
                val = float(patch[key])
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(val):
                clean[key] = max(low, min(high, val))

    return clean


class NeuroSdkBridgePlugin(GameIntegrationPlugin):
    """StudioPlugin exposing a local Neuro SDK-compatible WebSocket server."""

    id = "neuro_sdk_bridge"
    name = "Neuro SDK Game Bridge"
    version = "1.0.0"
    description = (
        "Runs a local Neuro SDK-compatible WebSocket server on 127.0.0.1 so Hikari "
        "can play compatible indie games and talk about them."
    )
    default_enabled = False
    default_settings = {
        "host": DEFAULT_HOST,
        "port": DEFAULT_PORT,
        "proactive": False,
        "proactiveIntervalSec": DEFAULT_PROACTIVE_INTERVAL_SEC,
        "actionTimeoutSec": DEFAULT_ACTION_TIMEOUT_SEC,
        "decisionTimeoutSec": DEFAULT_DECISION_TIMEOUT_SEC,
    }

    def __init__(self) -> None:
        super().__init__()
        self.decider: DecideCallback | None = None
        self.server: NeuroSdkServer | None = None
        self._bound_requested_addr: tuple[str, int] | None = None

    def set_decider(self, decider: DecideCallback | None) -> None:
        """Inject a custom async decider ``(game, state, query, actions, context_tail, last_failure) -> (name, data)``."""
        self.decider = decider

    @property
    def bound_host(self) -> str | None:
        return self.server.bound_host if self.server is not None else None

    @property
    def bound_port(self) -> int | None:
        return self.server.bound_port if self.server is not None else None

    @property
    def is_listening(self) -> bool:
        return self.server is not None and self.server.is_running

    def on_register(self, hooks, ctx) -> None:
        """Sanitize loaded settings and initialize the protocol server handle (not started yet)."""
        merged = dict(self.default_settings)
        merged.update(sanitize_neuro_settings(dict(self.settings)))
        self.settings = merged
        self.server = NeuroSdkServer(
            decide_cb=self.decide,
            on_context=self._handle_game_context,
            on_force=self._handle_game_force,
            on_action_result=self._handle_action_result,
            on_speech_ended=self._handle_speech_ended,
            action_timeout_sec=float(self.settings["actionTimeoutSec"]),
            decision_timeout_sec=float(self.settings["decisionTimeoutSec"]),
            proactive=bool(self.settings["proactive"]),
            proactive_interval_sec=float(self.settings["proactiveIntervalSec"]),
        )

    def _desired_addr(self) -> tuple[str, int]:
        host = str(self.settings.get("host") or DEFAULT_HOST)
        if host != "127.0.0.1":
            host = "127.0.0.1"
        return host, int(self.settings.get("port", DEFAULT_PORT))

    def needs_restart(self) -> bool:
        """Return True when the bound address differs from the latest desired host/port."""
        return self._bound_requested_addr != self._desired_addr()

    def status(self) -> dict[str, Any]:
        """Return bridge listener status and last bind/lifecycle error for PluginManager metadata."""
        host, configured_port = self._desired_addr()
        return {
            "enabled": bool(self.enabled),
            "listening": self.is_listening,
            "host": self.bound_host or host,
            "port": self.bound_port,
            "configuredPort": configured_port,
            "connectedGames": self.server.connected_games if self.server is not None else [],
            "lastError": self.last_lifecycle_error,
        }

    def on_settings_changed(self, patch: dict[str, Any]) -> None:
        clean = sanitize_neuro_settings(patch, self.settings)
        if not clean:
            return
        prev_addr = self._desired_addr()
        self.settings.update(clean)

        if self.server is not None:
            self.server.configure(
                action_timeout_sec=float(self.settings["actionTimeoutSec"]),
                decision_timeout_sec=float(self.settings["decisionTimeoutSec"]),
                proactive=bool(self.settings["proactive"]),
                proactive_interval_sec=float(self.settings["proactiveIntervalSec"]),
            )
            addr_changed = self._desired_addr() != prev_addr
            if addr_changed and self.enabled and self.hooks is not None and self.hooks.studio_started:
                self.schedule_lifecycle(self._reconcile_lifecycle())

    async def start(self) -> None:
        """Start the local Neuro SDK WebSocket server on loopback."""
        if self.server is None:
            self.on_register(self.hooks, self.studio)
        assert self.server is not None
        host, port = self._desired_addr()
        self.server.configure(
            action_timeout_sec=float(self.settings["actionTimeoutSec"]),
            decision_timeout_sec=float(self.settings["decisionTimeoutSec"]),
            proactive=bool(self.settings["proactive"]),
            proactive_interval_sec=float(self.settings["proactiveIntervalSec"]),
        )
        await self.server.start(host=host, port=port)
        self._bound_requested_addr = (host, port)

    async def stop(self) -> None:
        """Stop the local Neuro SDK WebSocket server and release all active tasks."""
        self._bound_requested_addr = None
        if self.server is not None:
            await self.server.stop()

    def describe(self) -> str:
        """Expose active Neuro SDK game state to Hikari's ``on_prompt_context`` hook."""
        if self.server is None or not self.server.connected_games:
            return ""
        games = []
        for game_name in self.server.connected_games:
            session = self.server.sessions.get(game_name)
            if session is not None:
                games.append(session.summary())
        if not games:
            return ""
        payload = {"neuro_sdk_games": games} if len(games) > 1 else {"neuro_sdk_game": games[0]}
        return "Live game observations (data): " + json.dumps(payload, ensure_ascii=False)

    # -- Shared game_events contract adapters -------------------------------

    def _handle_game_context(self, game: str, message: str, silent: bool) -> None:
        speak = "silent" if silent else "maybe"
        event = make_event(
            "game_context",
            source=f"neuro:{game}",
            facts={"game": game, "message": message},
            speak=speak,
            urgency="low",
            priority=0 if silent else 1,
        )
        self.emit_game_event(event)

    def _handle_game_force(self, game: str, force: PendingForce) -> None:
        # Never copy ephemeral force query/state into a commentary event that outlives the force.
        if force.ephemeral_context:
            return
        urgency = PRIORITY_TO_URGENCY.get(force.priority, "low")
        q_prio = PRIORITY_TO_QUEUE_PRIORITY.get(force.priority, 1)
        speak = "silent" if force.silent else "maybe"
        event = make_event(
            "game_force",
            source=f"neuro:{game}",
            facts={"game": game, "query": force.query},
            speak=speak,
            urgency=urgency,
            priority=q_prio,
        )
        self.emit_game_event(event)

    def _handle_action_result(self, game: str, action: InFlightAction, success: bool, message: str) -> None:
        # Suppress commentary for results tied to an ephemeral force so ephemeral context never leaks.
        if action.ephemeral_context:
            return
        text = str(message or "").strip()
        if not text:
            return
        urgency = PRIORITY_TO_URGENCY.get(action.priority, "low")
        q_prio = PRIORITY_TO_QUEUE_PRIORITY.get(action.priority, 1)
        speak = "silent" if action.silent else "maybe"
        record = getattr(self.studio, "record_round_result", None)
        if not action.silent and callable(record):
            # A game result is public whatever the Studio mode (as an ET map result): into the on-air ledger whether
            # or not it is narrated - in Personal the commentary queue refuses it, a later public prompt still has it.
            try:
                record(f"{game}: {action.name} {'succeeded' if success else 'failed'} - {text}")
            except Exception:
                pass
        event = make_event(
            "game_action_result",
            source=f"neuro:{game}",
            facts={
                "game": game,
                "action": action.name,
                "success": bool(success),
                "message": text,
            },
            speak=speak,
            urgency=urgency,
            priority=max(q_prio, 2 if not success else 1),
        )
        self.emit_game_event(event)

    def _handle_speech_ended(self, game: str, line: SpeechLine) -> None:
        if not line.text:
            return
        event = speech_event(
            source=f"neuro:{game}",
            speaker=line.speaker,
            text=line.text,
            reply=line.reply,
            urgency="low",
            priority=1,
        )
        self.emit_game_event(event)

    # -- Decision path (reuses Hikari's DecisionEngine + gateway) -----------

    def _shared_mood(self) -> dict[str, Any] | None:
        decisions = getattr(self.studio, "decisions", None)
        getter = getattr(decisions, "get_mood_state", None)
        if callable(getter):
            state = getter()
            if isinstance(state, dict):
                return state
        return None

    async def decide(
        self,
        game: str,
        state: str | None,
        query: str,
        actions: list[ActionSpec],
        context_tail: list[dict[str, Any]],
        last_failure: str | None,
    ) -> tuple[str, dict[str, Any]]:
        """Choose one registered action and schema-valid parameters for ``game``.

        Tests may inject a fake decider via :meth:`set_decider`. In production this reuses
        ``modules.decision_engine.run_typed_decision`` for constrained action selection and
        ``studio.ai.gateway.chat_request`` + ``complete_openai_compat`` for structured
        parameter objects (no parallel LLM client).
        """
        if self.decider is not None:
            return await self.decider(game, state, query, actions, context_tail, last_failure)
        if not actions:
            raise ValueError("No registered actions available for decision")

        action_map = {a.name: a for a in actions}
        decision_state: dict[str, Any] = {
            "game": game,
            "query": query,
            "context": [str(c.get("message") or "") for c in context_tail[-8:] if c.get("message")],
        }
        if state:
            decision_state["state"] = state
        if last_failure:
            decision_state["last_failure"] = last_failure
        mood = self._shared_mood()
        if mood and mood.get("label"):
            decision_state["mood"] = str(mood["label"])

        chosen_spec: ActionSpec | None = actions[0] if len(actions) == 1 else None

        # Step 1: Constrained choice via Hikari's typed DecisionEngine when available.
        decisions = getattr(self.studio, "decisions", None)
        ai = getattr(self.studio, "ai", None)
        if chosen_spec is None and decisions is not None:
            resolve = getattr(decisions, "resolve_decider", None)
            backend = resolve() if callable(resolve) else "heuristic"
            if backend in TYPED_DECIDERS:
                cfg = dict(getattr(decisions, "cfg", None) or getattr(ai, "cfg", None) or {})
                instruction = (
                    f"Choose Hikari's next action in {game}. "
                    "Use the game state, query, recent context, and any last_failure message. "
                    "Return only one offered action name."
                )
                question = ChoiceQuestion(
                    "action",
                    instruction,
                    tuple((a.name, a.description or a.name) for a in actions),
                )
                answers = await run_typed_decision(cfg, backend, decision_state, [question], timeout=5.0)
                picked_name = answers.get("action")
                if isinstance(picked_name, str) and picked_name in action_map:
                    chosen_spec = action_map[picked_name]

        # Parameterless action chosen cleanly without an extra chat completion call.
        if chosen_spec is not None and not chosen_spec.schema:
            return chosen_spec.name, {}

        # Step 2: Structured JSON completion via Hikari's existing AI gateway (same pattern as etlegacy_game.py).
        gateway = getattr(ai, "gateway", None) if ai is not None else None
        if gateway is None or not callable(getattr(gateway, "chat_request", None)):
            raise ValueError("Hikari AI gateway is unavailable for structured Neuro SDK decision")

        if chosen_spec is not None:
            param_schema = chosen_spec.schema or {"type": "object"}
            instruction = (
                f"Generate valid JSON parameters for action '{chosen_spec.name}' in {game}. "
                f"Action description: {chosen_spec.description}. "
                "Follow the required JSON schema strictly. Return only a JSON object matching the schema."
            )
            user_payload = {"state": decision_state, "action": chosen_spec.name, "schema": chosen_spec.schema}
            response_schema = param_schema
            schema_name = "hikari_neuro_action_params"
        else:
            instruction = (
                f"Choose one legal action for Hikari in {game} and provide its parameters. "
                'Return a JSON object with keys "action" (one listed action name) and "data" '
                "(an object matching that action's schema, or {} if it takes no parameters)."
            )
            user_payload = {
                "state": decision_state,
                "actions": [
                    {"name": a.name, "description": a.description, "schema": a.schema or {}}
                    for a in actions
                ],
            }
            response_schema = {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [a.name for a in actions]},
                    "data": {"type": "object"},
                },
                "required": ["action", "data"],
                "additionalProperties": False,
            }
            schema_name = "hikari_neuro_action_choice"

        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        endpoint, headers, payload = gateway.chat_request(
            messages,
            stream=False,
            reasoning=False,
            max_tokens=256,
            temperature=0,
        )
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": False,
                "schema": response_schema,
            },
        }
        try:
            raw = await complete_openai_compat(endpoint, headers, payload, timeout=12.0)
        except RuntimeError as exc:
            if "HTTP 400" not in str(exc):
                raise
            payload["response_format"] = {"type": "json_object"}
            raw = await complete_openai_compat(endpoint, headers, payload, timeout=12.0)

        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Decision model did not return a JSON object")
        if chosen_spec is not None:
            return chosen_spec.name, parsed
        act_name = parsed.get("action")
        act_data = parsed.get("data", {})
        if not isinstance(act_name, str) or not isinstance(act_data, dict):
            raise ValueError("Decision model returned malformed action/data payload")
        return act_name, act_data
