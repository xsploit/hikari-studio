"""Pure Neuro SDK WebSocket protocol, session state, schema validation, and server.

Implements the server (AI) side of the official VedalAI Neuro SDK protocol
(``API/SPECIFICATION.md`` and selected ``API/PROPOSALS.md`` messages) with no
dependency on Hikari Studio internals so every protocol rule can be tested in
isolation.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Awaitable, Callable
import uuid

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

try:
    import jsonschema as _jsonschema  # type: ignore[import-untyped]
    HAS_JSONSCHEMA = True
except ImportError:
    _jsonschema = None
    HAS_JSONSCHEMA = False


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_ACTION_TIMEOUT_SEC = 20.0
DEFAULT_PROACTIVE_INTERVAL_SEC = 15.0
DEFAULT_MAX_FORCE_ATTEMPTS = 3
DEFAULT_CONTEXT_LOG_LIMIT = 50
DEFAULT_CHARACTER_ID = "hikari"
DEFAULT_DISPLAY_NAME = "Hikari"

FORCE_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "critical")
SPEECH_REPLY_MODES: tuple[str, ...] = ("never", "maybe", "always")

PRIORITY_TO_URGENCY: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "critical": "critical",
}

PRIORITY_TO_QUEUE_PRIORITY: dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}

# Exact list of JSON Schema keywords noted as unsupported in VedalAI/neuro-sdk API/SPECIFICATION.md.
UNSUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset({
    "$anchor",
    "$comment",
    "$defs",
    "$dynamicAnchor",
    "$dynamicRef",
    "$id",
    "$ref",
    "$schema",
    "$vocabulary",
    "additionalProperties",
    "allOf",
    "anyOf",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "dependentRequired",
    "dependentSchemas",
    "deprecated",
    "description",
    "else",
    "if",
    "maxProperties",
    "minProperties",
    "multipleOf",
    "not",
    "oneOf",
    "patternProperties",
    "readOnly",
    "then",
    "title",
    "unevaluatedItems",
    "unevaluatedProperties",
    "writeOnly",
})


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionSpec:
    """One registered Neuro SDK action."""
    name: str
    description: str
    schema: dict[str, Any] | None = None
    unsupported_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextEntry:
    """One context entry stored in a game session's bounded history."""
    message: str
    silent: bool
    timestamp: float


@dataclass
class PendingForce:
    """Currently active ``actions/force`` request for a game (at most one per game)."""
    game: str
    query: str
    action_names: tuple[str, ...]
    state: str | None = None
    ephemeral_context: bool = False
    priority: str = "low"
    silent: bool = False
    created_at: float = field(default_factory=time.monotonic)
    attempts: int = 0
    last_failure: str | None = None
    in_flight_action_id: str | None = None


@dataclass
class InFlightAction:
    """An ``action`` message sent to a game awaiting its matching ``action/result``."""
    action_id: str
    game: str
    name: str
    data: dict[str, Any]
    from_force: bool
    priority: str = "low"
    silent: bool = False
    sent_at: float = field(default_factory=time.monotonic)
    timeout_sec: float = DEFAULT_ACTION_TIMEOUT_SEC


@dataclass
class SpeechLine:
    """An open in-game dialogue line reported via ``speech/started``."""
    id: str
    speaker: str
    text: str = ""
    reply: str = "maybe"
    responder: str | None = None
    expected_duration_ms: int | None = None
    started_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class ClientMessage:
    """Validated C2S Neuro SDK protocol message."""
    command: str
    game: str
    data: dict[str, Any]
    parsed: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# JSON Schema helpers (Neuro SDK supported subset)
# ---------------------------------------------------------------------------

def find_unsupported_schema_keywords(schema: Any) -> list[str]:
    """Return sorted unique unsupported JSON Schema keywords used in ``schema``.

    Keys inside ``properties`` are field names, not schema keywords, and are never flagged.
    """
    found: set[str] = set()

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if key in UNSUPPORTED_SCHEMA_KEYWORDS:
                found.add(key)
            if key == "properties" and isinstance(value, dict):
                for prop_schema in value.values():
                    _walk(prop_schema)
            elif key == "items":
                if isinstance(value, dict):
                    _walk(value)
                elif isinstance(value, list):
                    for item in value:
                        _walk(item)
            elif isinstance(value, dict) and key not in ("const",):
                _walk(value)
            elif isinstance(value, list) and key in ("allOf", "anyOf", "oneOf", "prefixItems"):
                for item in value:
                    _walk(item)

    _walk(schema)
    return sorted(found)


def strip_unsupported_schema_keywords(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``schema`` restricted to the Neuro SDK's supported keyword subset."""
    def _clean(node: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in UNSUPPORTED_SCHEMA_KEYWORDS:
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {
                    str(prop_name): (_clean(prop_schema) if isinstance(prop_schema, dict) else prop_schema)
                    for prop_name, prop_schema in value.items()
                }
            elif key == "items" and isinstance(value, dict):
                out[key] = _clean(value)
            else:
                out[key] = value
        return out

    return _clean(schema)


def validate_action_schema(schema: Any) -> tuple[bool, str | None]:
    """Validate an action's registration schema against the Neuro SDK rules.

    Empty or omitted schemas are valid (parameterless actions). Non-empty schemas must be
    dicts of ``type: "object"``.
    """
    if schema is None or schema == {}:
        return True, None
    if not isinstance(schema, dict):
        return False, "Action schema must be a JSON object"
    if schema.get("type") != "object":
        return False, "Action schema root type must be 'object'"
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict) or not all(isinstance(v, dict) for v in props.values()):
            return False, "Action schema 'properties' must map field names to schema objects"
    req = schema.get("required")
    if req is not None:
        if not isinstance(req, list) or not all(isinstance(item, str) for item in req):
            return False, "Action schema 'required' must be a list of strings"
    return True, None


def _is_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _json_equal(a: Any, b: Any) -> bool:
    """JSON-typed equality where ``True != 1`` and ``False != 0``."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def validate_action_data_minimal(schema: dict[str, Any], value: Any, path: str = "$") -> tuple[bool, str | None]:
    """Minimal pure-Python validator for the Neuro SDK's supported JSON Schema subset."""
    if not isinstance(schema, dict):
        return True, None

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _is_json_type(value, expected_type):
            return False, f"{path}: expected type '{expected_type}', got {type(value).__name__}"
    elif isinstance(expected_type, list):
        if not any(_is_json_type(value, t) for t in expected_type if isinstance(t, str)):
            return False, f"{path}: expected one of types {expected_type}, got {type(value).__name__}"

    if "const" in schema and not _json_equal(value, schema["const"]):
        return False, f"{path}: value must equal {schema['const']!r}"

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_json_equal(value, candidate) for candidate in schema["enum"]):
            return False, f"{path}: value {value!r} is not in enum {schema['enum']!r}"

    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            return False, f"{path}: string shorter than minLength {schema['minLength']}"
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            return False, f"{path}: string longer than maxLength {schema['maxLength']}"
        if isinstance(schema.get("pattern"), str):
            try:
                if re.search(schema["pattern"], value) is None:
                    return False, f"{path}: string does not match pattern {schema['pattern']!r}"
            except re.error:
                return False, f"{path}: invalid regex pattern {schema['pattern']!r}"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if not math.isfinite(fval):
            return False, f"{path}: number must be finite"
        if isinstance(schema.get("minimum"), (int, float)) and not isinstance(schema["minimum"], bool):
            if fval < float(schema["minimum"]):
                return False, f"{path}: {value} < minimum {schema['minimum']}"
        if isinstance(schema.get("maximum"), (int, float)) and not isinstance(schema["maximum"], bool):
            if fval > float(schema["maximum"]):
                return False, f"{path}: {value} > maximum {schema['maximum']}"
        if isinstance(schema.get("exclusiveMinimum"), (int, float)) and not isinstance(schema["exclusiveMinimum"], bool):
            if fval <= float(schema["exclusiveMinimum"]):
                return False, f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}"
        if isinstance(schema.get("exclusiveMaximum"), (int, float)) and not isinstance(schema["exclusiveMaximum"], bool):
            if fval >= float(schema["exclusiveMaximum"]):
                return False, f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}"

    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            return False, f"{path}: array shorter than minItems {schema['minItems']}"
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            return False, f"{path}: array longer than maxItems {schema['maxItems']}"
        if schema.get("uniqueItems") is True:
            for idx, item in enumerate(value):
                for prev in value[:idx]:
                    if _json_equal(item, prev):
                        return False, f"{path}: array items must be unique"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                ok, err = validate_action_data_minimal(item_schema, item, f"{path}[{idx}]")
                if not ok:
                    return False, err

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if req_key not in value:
                    return False, f"{path}: missing required property '{req_key}'"
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for prop_name, prop_schema in properties.items():
                if prop_name in value and isinstance(prop_schema, dict):
                    ok, err = validate_action_data_minimal(prop_schema, value[prop_name], f"{path}.{prop_name}")
                    if not ok:
                        return False, err

    return True, None


def validate_action_data(schema: dict[str, Any] | None, data: Any, *,
                         use_jsonschema: bool = True) -> tuple[bool, str | None]:
    """Validate action payload ``data`` against an action's JSON schema.

    Uses ``jsonschema`` when installed (against the Neuro SDK's supported keyword subset) and
    falls back cleanly to :func:`validate_action_data_minimal` when ``jsonschema`` is absent.
    """
    if not isinstance(data, dict):
        return False, f"Action data must be a JSON object, got {type(data).__name__}"
    if not schema:
        if data:
            return False, "Action takes no parameters; expected an empty object {}"
        return True, None
    ok_schema, schema_err = validate_action_schema(schema)
    if not ok_schema:
        return False, schema_err

    cleaned = strip_unsupported_schema_keywords(schema)
    if use_jsonschema and HAS_JSONSCHEMA and _jsonschema is not None:
        try:
            validator = _jsonschema.Draft7Validator(cleaned)
            err = next(iter(validator.iter_errors(data)), None)
            if err is not None:
                loc = ".".join(str(p) for p in err.absolute_path)
                prefix = f"$.{loc}: " if loc else "$: "
                return False, f"{prefix}{err.message}"
            return True, None
        except Exception as exc:
            return False, f"Schema validation error: {exc}"
    return validate_action_data_minimal(cleaned, data)


# ---------------------------------------------------------------------------
# Protocol parsing & S2C message builders
# ---------------------------------------------------------------------------

def parse_client_message(raw: str | bytes) -> ClientMessage | None:
    """Parse and validate a single plaintext C2S Neuro SDK JSON message.

    Per ``API/SPECIFICATION.md``, binary frames, malformed JSON, missing required fields, and
    unrecognized commands return ``None`` so the server silently ignores them without disconnecting.
    """
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None

    command = obj.get("command")
    game = obj.get("game")
    if not isinstance(command, str) or not command.strip():
        return None
    if not isinstance(game, str) or not game.strip():
        return None
    command = command.strip()
    game = game.strip()

    data_raw = obj.get("data")
    if data_raw is None:
        data: dict[str, Any] = {}
    elif isinstance(data_raw, dict):
        data = data_raw
    else:
        return None

    if command == "startup":
        return ClientMessage(command, game, data, {})

    if command == "context":
        message = data.get("message")
        silent = data.get("silent")
        if not isinstance(message, str) or not isinstance(silent, bool):
            return None
        return ClientMessage(command, game, data, {"message": message, "silent": silent})

    if command == "actions/register":
        actions_raw = data.get("actions")
        if not isinstance(actions_raw, list):
            return None
        specs: list[ActionSpec] = []
        for item in actions_raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            desc = item.get("description")
            if not isinstance(name, str) or not name.strip() or not isinstance(desc, str):
                continue
            raw_schema = item.get("schema")
            if raw_schema == {}:
                raw_schema = None
            ok_schema, _ = validate_action_schema(raw_schema)
            if not ok_schema:
                continue
            unsupported = tuple(find_unsupported_schema_keywords(raw_schema)) if raw_schema else ()
            specs.append(ActionSpec(
                name=name.strip(),
                description=desc,
                schema=dict(raw_schema) if isinstance(raw_schema, dict) else None,
                unsupported_keywords=unsupported,
            ))
        return ClientMessage(command, game, data, {"actions": specs})

    if command == "actions/unregister":
        names_raw = data.get("action_names")
        if not isinstance(names_raw, list) or not all(isinstance(n, str) for n in names_raw):
            return None
        names = [n.strip() for n in names_raw if n.strip()]
        return ClientMessage(command, game, data, {"action_names": names})

    if command == "actions/force":
        query = data.get("query")
        names_raw = data.get("action_names")
        if not isinstance(query, str) or not query.strip():
            return None
        if not isinstance(names_raw, list) or not names_raw or not all(isinstance(n, str) and n.strip() for n in names_raw):
            return None
        state = data.get("state")
        if state is not None and not isinstance(state, str):
            return None
        ephemeral = data.get("ephemeral_context", False)
        if not isinstance(ephemeral, bool):
            return None
        priority = data.get("priority", "low")
        if not isinstance(priority, str) or priority not in FORCE_PRIORITIES:
            return None
        silent = data.get("silent", False)
        if not isinstance(silent, bool):
            return None
        return ClientMessage(command, game, data, {
            "state": state,
            "query": query,
            "action_names": tuple(n.strip() for n in names_raw),
            "ephemeral_context": ephemeral,
            "priority": priority,
            "silent": silent,
        })

    if command == "action/result":
        action_id = data.get("id")
        success = data.get("success")
        message = data.get("message")
        if not isinstance(action_id, str) or not action_id.strip():
            return None
        if not isinstance(success, bool):
            return None
        if message is not None and not isinstance(message, str):
            return None
        return ClientMessage(command, game, data, {
            "id": action_id.strip(),
            "success": success,
            "message": message or "",
        })

    if command == "speech/started":
        line_id = data.get("id")
        speaker = data.get("speaker")
        text = data.get("text")
        expected_ms = data.get("expected_duration_ms")
        reply = data.get("reply", "maybe")
        responder = data.get("responder")
        if not isinstance(line_id, str) or not line_id.strip() or len(line_id) > 256:
            return None
        if not isinstance(speaker, str) or not speaker.strip() or len(speaker) > 200:
            return None
        if text is not None and (not isinstance(text, str) or len(text) > 4000):
            return None
        if expected_ms is not None:
            if isinstance(expected_ms, bool) or not isinstance(expected_ms, (int, float)):
                return None
            if expected_ms < 0 or expected_ms > 600000:
                return None
            expected_ms = int(expected_ms)
        if not isinstance(reply, str) or reply not in SPEECH_REPLY_MODES:
            return None
        if responder is not None and not isinstance(responder, str):
            return None
        return ClientMessage(command, game, data, {
            "id": line_id.strip(),
            "speaker": speaker.strip(),
            "text": (text or "").strip(),
            "expected_duration_ms": expected_ms,
            "reply": reply,
            "responder": responder,
        })

    if command == "speech/ended":
        line_id = data.get("id")
        if not isinstance(line_id, str) or not line_id.strip() or len(line_id) > 256:
            return None
        return ClientMessage(command, game, data, {"id": line_id.strip()})

    if command == "shutdown/ready":
        return ClientMessage(command, game, data, {})

    return None


def build_startup_ack_message(session_id: str, *, character_id: str = DEFAULT_CHARACTER_ID,
                              display_name: str = DEFAULT_DISPLAY_NAME) -> dict[str, Any]:
    """Build the S2C ``startup`` acknowledgement message (no ``game`` field per spec)."""
    return {
        "command": "startup",
        "data": {
            "session": {
                "sessionId": session_id,
                "characterId": character_id,
                "displayName": display_name,
            }
        },
    }


def build_action_message(action_id: str, name: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the S2C ``action`` command with JSON-stringified ``data`` (no ``game`` field)."""
    payload_str = json.dumps(data if data is not None else {}, ensure_ascii=False)
    return {
        "command": "action",
        "data": {
            "id": action_id,
            "name": name,
            "data": payload_str,
        },
    }


def build_reregister_all_message() -> dict[str, Any]:
    """Build the S2C ``actions/reregister_all`` proposal command."""
    return {"command": "actions/reregister_all"}


def build_shutdown_graceful_message(wants_shutdown: bool = True) -> dict[str, Any]:
    """Build the S2C ``shutdown/graceful`` proposal command."""
    return {
        "command": "shutdown/graceful",
        "data": {"wants_shutdown": bool(wants_shutdown)},
    }


def build_shutdown_immediate_message() -> dict[str, Any]:
    """Build the S2C ``shutdown/immediate`` proposal command."""
    return {"command": "shutdown/immediate"}


# ---------------------------------------------------------------------------
# Pure per-game session state
# ---------------------------------------------------------------------------

class GameSession:
    """Mutable per-game Neuro SDK session state (pure, no I/O)."""

    def __init__(self, game: str, *, context_limit: int = DEFAULT_CONTEXT_LOG_LIMIT,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.game: str = game
        self._clock = clock
        self.started: bool = False
        self.actions: dict[str, ActionSpec] = {}
        self.context_log: deque[ContextEntry] = deque(maxlen=max(1, int(context_limit)))
        self.pending_force: PendingForce | None = None
        self.in_flight: dict[str, InFlightAction] = {}
        self.expired_action_ids: deque[str] = deque(maxlen=64)
        self.active_speech: dict[str, SpeechLine] = {}
        self.ended_speech_ids: deque[str] = deque(maxlen=128)
        self.last_failure: str | None = None
        self.wants_shutdown: bool = False
        self.shutdown_ready: bool = False

    def handle_startup(self) -> None:
        """Reset registered actions and active transactional state per the ``startup`` spec."""
        self.started = True
        self.actions.clear()
        self.pending_force = None
        self.in_flight.clear()
        self.active_speech.clear()
        self.last_failure = None
        self.wants_shutdown = False
        self.shutdown_ready = False

    def register_actions(self, specs: list[ActionSpec]) -> list[str]:
        """Register or replace actions by name; returns the list of registered names."""
        added: list[str] = []
        for spec in specs:
            self.actions[spec.name] = spec
            added.append(spec.name)
        return added

    def unregister_actions(self, action_names: list[str]) -> list[str]:
        """Remove registered actions by name; unknown names are safely ignored."""
        removed: list[str] = []
        for name in action_names:
            if name in self.actions:
                del self.actions[name]
                removed.append(name)
        return removed

    def add_context(self, message: str, *, silent: bool) -> ContextEntry:
        """Append a context message to the bounded history."""
        entry = ContextEntry(message=message, silent=silent, timestamp=self._clock())
        self.context_log.append(entry)
        return entry

    def begin_force(self, *, state: str | None, query: str, action_names: tuple[str, ...],
                    ephemeral_context: bool = False, priority: str = "low",
                    silent: bool = False) -> tuple[PendingForce | None, str | None]:
        """Start a forced-action turn if no other force is active and at least one action exists."""
        if self.pending_force is not None:
            return None, "force_already_in_progress"
        available = tuple(name for name in action_names if name in self.actions)
        if not available:
            return None, "no_registered_actions"
        force = PendingForce(
            game=self.game,
            query=query,
            action_names=available,
            state=state,
            ephemeral_context=ephemeral_context,
            priority=priority if priority in FORCE_PRIORITIES else "low",
            silent=silent,
            created_at=self._clock(),
        )
        self.pending_force = force
        return force, None

    def finish_force(self, *, persist_context: bool = True) -> PendingForce | None:
        """Clear the active force, persisting non-ephemeral context when ``persist_context`` is True."""
        force = self.pending_force
        self.pending_force = None
        if force is not None and persist_context and not force.ephemeral_context:
            parts: list[str] = []
            if force.state:
                parts.append(force.state)
            if force.query:
                parts.append(force.query)
            if parts:
                self.add_context("\n".join(parts), silent=True)
        return force

    def register_in_flight(self, action_id: str, name: str, data: dict[str, Any], *,
                           from_force: bool, timeout_sec: float,
                           priority: str = "low", silent: bool = False) -> InFlightAction:
        """Track an outgoing ``action`` waiting on ``action/result``."""
        item = InFlightAction(
            action_id=action_id,
            game=self.game,
            name=name,
            data=dict(data),
            from_force=from_force,
            priority=priority,
            silent=silent,
            sent_at=self._clock(),
            timeout_sec=timeout_sec,
        )
        self.in_flight[action_id] = item
        if from_force and self.pending_force is not None:
            self.pending_force.in_flight_action_id = action_id
        return item

    def resolve_action_result(self, action_id: str, *, success: bool,
                              message: str = "") -> tuple[InFlightAction | None, bool]:
        """Apply an incoming ``action/result``.

        Returns ``(in_flight_action, should_retry_force)``. Unknown or already-expired ids
        return ``(None, False)`` and are discarded cleanly.
        """
        item = self.in_flight.pop(action_id, None)
        if item is None:
            return None, False

        should_retry = False
        if success:
            self.last_failure = None
            if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
                self.finish_force(persist_context=True)
        else:
            fail_msg = message.strip() if message else f"Action '{item.name}' failed."
            self.last_failure = fail_msg
            if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
                self.pending_force.in_flight_action_id = None
                self.pending_force.last_failure = fail_msg
                should_retry = True

        return item, should_retry

    def expire_in_flight(self, action_id: str, *, reason: str = "") -> InFlightAction | None:
        """Mark an in-flight action timed out, releasing any waiting force cleanly."""
        item = self.in_flight.pop(action_id, None)
        if item is None:
            return None
        self.expired_action_ids.append(action_id)
        self.last_failure = reason or f"Action '{item.name}' timed out after {item.timeout_sec:.1f}s."
        if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
            self.finish_force(persist_context=False)
        return item

    def start_speech(self, line_id: str, speaker: str, *, text: str = "", reply: str = "maybe",
                     expected_duration_ms: int | None = None,
                     responder: str | None = None) -> SpeechLine | None:
        """Record a ``speech/started`` line; ignores ids that already ended or are already open."""
        if line_id in self.ended_speech_ids or line_id in self.active_speech:
            return None
        line = SpeechLine(
            id=line_id,
            speaker=speaker,
            text=text,
            reply=reply,
            responder=responder,
            expected_duration_ms=expected_duration_ms,
            started_at=self._clock(),
        )
        self.active_speech[line_id] = line
        return line

    def end_speech(self, line_id: str) -> SpeechLine | None:
        """Close an open speech line and remember its id so duplicates are ignored."""
        line = self.active_speech.pop(line_id, None)
        if line is not None and line_id not in self.ended_speech_ids:
            self.ended_speech_ids.append(line_id)
        return line

    def clear_active_speech_on_disconnect(self) -> None:
        """Close any open speech lines without triggering replies when a socket disconnects."""
        for line_id in list(self.active_speech):
            self.end_speech(line_id)

    def context_tail(self, limit: int = 12) -> list[dict[str, Any]]:
        """Recent context entries (including silent context) formatted for decision calls."""
        entries = list(self.context_log)[-max(1, int(limit)):]
        return [{"message": e.message, "silent": e.silent} for e in entries]

    def summary(self) -> dict[str, Any]:
        """Compact public summary of this game session for prompt context or diagnostics."""
        return {
            "game": self.game,
            "actions": list(self.actions.keys()),
            "recent_context": [e.message for e in list(self.context_log)[-6:]],
            "has_pending_force": self.pending_force is not None,
            "in_flight_count": len(self.in_flight),
        }


class NeuroSessionStore:
    """Registry of per-game :class:`GameSession` objects."""

    def __init__(self, *, context_limit: int = DEFAULT_CONTEXT_LOG_LIMIT,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._context_limit = context_limit
        self._clock = clock
        self._sessions: dict[str, GameSession] = {}

    def get(self, game: str) -> GameSession | None:
        return self._sessions.get(game)

    def get_or_create(self, game: str) -> GameSession:
        session = self._sessions.get(game)
        if session is None:
            session = GameSession(game, context_limit=self._context_limit, clock=self._clock)
            self._sessions[game] = session
        return session

    def all_sessions(self) -> list[GameSession]:
        return list(self._sessions.values())

    def clear(self) -> None:
        self._sessions.clear()


# ---------------------------------------------------------------------------
# Async WebSocket Server (AI side of the Neuro SDK protocol)
# ---------------------------------------------------------------------------

DecideCallback = Callable[
    [str, str | None, str, list[ActionSpec], list[dict[str, Any]], str | None],
    Awaitable[tuple[str, dict[str, Any]]],
]
ContextCallback = Callable[[str, str, bool], None]
ForceCallback = Callable[[str, PendingForce], None]
ActionResultCallback = Callable[[str, InFlightAction, bool, str], None]
SpeechCallback = Callable[[str, SpeechLine], None]


class NeuroSdkServer:
    """WebSocket server implementing the AI side of the Neuro SDK protocol.

    Uses ``websockets.asyncio.server.serve`` (websockets 15.x). Binds to loopback by default
    and keeps protocol/session handling cleanly decoupled from Hikari Studio via callbacks.
    """

    def __init__(
        self,
        *,
        decide_cb: DecideCallback,
        on_context: ContextCallback | None = None,
        on_force: ForceCallback | None = None,
        on_action_result: ActionResultCallback | None = None,
        on_speech_ended: SpeechCallback | None = None,
        action_timeout_sec: float = DEFAULT_ACTION_TIMEOUT_SEC,
        proactive: bool = False,
        proactive_interval_sec: float = DEFAULT_PROACTIVE_INTERVAL_SEC,
        max_force_attempts: int = DEFAULT_MAX_FORCE_ATTEMPTS,
        character_id: str = DEFAULT_CHARACTER_ID,
        display_name: str = DEFAULT_DISPLAY_NAME,
    ) -> None:
        self._decide_cb = decide_cb
        self._on_context = on_context
        self._on_force = on_force
        self._on_action_result = on_action_result
        self._on_speech_ended = on_speech_ended
        self.action_timeout_sec = float(action_timeout_sec)
        self.proactive = bool(proactive)
        self.proactive_interval_sec = float(proactive_interval_sec)
        self.max_force_attempts = max(1, int(max_force_attempts))
        self.character_id = character_id
        self.display_name = display_name

        self.sessions = NeuroSessionStore()
        self._server: Server | None = None
        self._bound_host: str | None = None
        self._bound_port: int | None = None
        self._connections: set[ServerConnection] = set()
        self._game_conns: dict[str, ServerConnection] = {}
        self._conn_games: dict[ServerConnection, set[str]] = {}
        self._timeout_tasks: dict[str, asyncio.Task[Any]] = {}
        self._force_tasks: dict[str, asyncio.Task[Any]] = {}
        self._proactive_task: asyncio.Task[Any] | None = None
        self.stats: dict[str, int] = {
            "messages_received": 0,
            "messages_ignored": 0,
            "actions_sent": 0,
            "action_results_ok": 0,
            "action_results_failed": 0,
            "action_timeouts": 0,
            "validation_retries": 0,
            "decision_failures": 0,
            "forces_rejected_busy": 0,
        }

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    @property
    def bound_host(self) -> str | None:
        return self._bound_host

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def connected_games(self) -> list[str]:
        return list(self._game_conns.keys())

    async def start(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        """Start listening for Neuro SDK game clients on ``(host, port)``."""
        if self.is_running:
            return
        self._server = await serve(
            self._handle_connection,
            host,
            port,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=3,
        )
        sockets = self._server.sockets
        if sockets:
            sockname = sockets[0].getsockname()
            self._bound_host = str(sockname[0])
            self._bound_port = int(sockname[1])
        else:
            self._bound_host = host
            self._bound_port = port
        self._sync_proactive_task()

    async def stop(self) -> None:
        """Stop the WebSocket server, close connections, and cancel all pending tasks."""
        tasks: list[asyncio.Task[Any]] = []
        if self._proactive_task is not None:
            tasks.append(self._proactive_task)
            self._proactive_task = None
        tasks.extend(self._timeout_tasks.values())
        self._timeout_tasks.clear()
        tasks.extend(self._force_tasks.values())
        self._force_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        srv = self._server
        self._server = None
        self._bound_host = None
        self._bound_port = None
        if srv is not None:
            srv.close(close_connections=True)
            await srv.wait_closed()

        self._connections.clear()
        self._game_conns.clear()
        self._conn_games.clear()

    def configure(self, *, action_timeout_sec: float | None = None, proactive: bool | None = None,
                  proactive_interval_sec: float | None = None) -> None:
        """Update runtime tuning knobs without restarting the socket."""
        if action_timeout_sec is not None:
            self.action_timeout_sec = float(action_timeout_sec)
        if proactive_interval_sec is not None:
            self.proactive_interval_sec = float(proactive_interval_sec)
        if proactive is not None:
            self.proactive = bool(proactive)
        if self.is_running:
            self._sync_proactive_task()

    def _sync_proactive_task(self) -> None:
        if self.proactive and self.is_running:
            if self._proactive_task is None or self._proactive_task.done():
                self._proactive_task = asyncio.create_task(self._proactive_loop())
        elif self._proactive_task is not None:
            self._proactive_task.cancel()
            self._proactive_task = None

    async def _send_json(self, ws: ServerConnection, payload: dict[str, Any]) -> bool:
        try:
            await ws.send(json.dumps(payload, ensure_ascii=False))
            return True
        except (ConnectionClosed, OSError, RuntimeError):
            return False

    async def _handle_connection(self, ws: ServerConnection) -> None:
        session_id = uuid.uuid4().hex
        self._connections.add(ws)
        self._conn_games[ws] = set()
        try:
            async for raw in ws:
                msg = parse_client_message(raw)
                if msg is None:
                    self.stats["messages_ignored"] += 1
                    continue
                self.stats["messages_received"] += 1
                self._conn_games[ws].add(msg.game)
                self._game_conns[msg.game] = ws
                await self._dispatch(ws, session_id, msg)
        except ConnectionClosed:
            pass
        finally:
            self._connections.discard(ws)
            games = self._conn_games.pop(ws, set())
            for game in games:
                if self._game_conns.get(game) is ws:
                    del self._game_conns[game]
                    session = self.sessions.get(game)
                    if session is not None:
                        session.clear_active_speech_on_disconnect()
                        session.finish_force(persist_context=False)
                        for action_id in list(session.in_flight):
                            self._cancel_timeout(action_id)
                        session.in_flight.clear()
                    ftask = self._force_tasks.pop(game, None)
                    if ftask is not None and not ftask.done():
                        ftask.cancel()

    async def _dispatch(self, ws: ServerConnection, session_id: str, msg: ClientMessage) -> None:
        session = self.sessions.get_or_create(msg.game)

        if msg.command == "startup":
            old_ids = list(session.in_flight)
            for action_id in old_ids:
                self._cancel_timeout(action_id)
            ftask = self._force_tasks.pop(msg.game, None)
            if ftask is not None and not ftask.done():
                ftask.cancel()
            session.handle_startup()
            await self._send_json(
                ws,
                build_startup_ack_message(
                    session_id,
                    character_id=self.character_id,
                    display_name=self.display_name,
                ),
            )
            return

        if msg.command == "context":
            message = msg.parsed["message"]
            silent = msg.parsed["silent"]
            session.add_context(message, silent=silent)
            if self._on_context is not None:
                self._on_context(msg.game, message, silent)
            return

        if msg.command == "actions/register":
            session.register_actions(msg.parsed["actions"])
            return

        if msg.command == "actions/unregister":
            session.unregister_actions(msg.parsed["action_names"])
            return

        if msg.command == "actions/force":
            force, err = session.begin_force(
                state=msg.parsed["state"],
                query=msg.parsed["query"],
                action_names=msg.parsed["action_names"],
                ephemeral_context=msg.parsed["ephemeral_context"],
                priority=msg.parsed["priority"],
                silent=msg.parsed["silent"],
            )
            if force is None:
                if err == "force_already_in_progress":
                    self.stats["forces_rejected_busy"] += 1
                return
            if self._on_force is not None:
                self._on_force(msg.game, force)
            self._schedule_force_decision(msg.game, force)
            return

        if msg.command == "action/result":
            action_id = msg.parsed["id"]
            success = msg.parsed["success"]
            result_msg = msg.parsed["message"]
            item, should_retry = session.resolve_action_result(
                action_id,
                success=success,
                message=result_msg,
            )
            if item is None:
                return
            self._cancel_timeout(action_id)
            if success:
                self.stats["action_results_ok"] += 1
            else:
                self.stats["action_results_failed"] += 1
            if self._on_action_result is not None:
                self._on_action_result(msg.game, item, success, result_msg)
            if should_retry and session.pending_force is not None:
                if session.pending_force.attempts < self.max_force_attempts:
                    self._schedule_force_decision(msg.game, session.pending_force)
                else:
                    self.stats["decision_failures"] += 1
                    session.finish_force(persist_context=False)
            return

        if msg.command == "speech/started":
            session.start_speech(
                msg.parsed["id"],
                msg.parsed["speaker"],
                text=msg.parsed["text"],
                reply=msg.parsed["reply"],
                expected_duration_ms=msg.parsed["expected_duration_ms"],
                responder=msg.parsed["responder"],
            )
            return

        if msg.command == "speech/ended":
            line = session.end_speech(msg.parsed["id"])
            if line is not None and self._on_speech_ended is not None:
                self._on_speech_ended(msg.game, line)
            return

        if msg.command == "shutdown/ready":
            session.shutdown_ready = True
            return

    def _schedule_force_decision(self, game: str, force: PendingForce) -> None:
        prev = self._force_tasks.get(game)
        if prev is not None and not prev.done():
            prev.cancel()
        task = asyncio.create_task(self._execute_force_step(game, force))
        self._force_tasks[game] = task
        task.add_done_callback(lambda t, g=game: self._force_tasks.pop(g, None) if self._force_tasks.get(g) is t else None)

    async def _decide_and_validate(
        self,
        session: GameSession,
        *,
        state: str | None,
        query: str,
        candidate_names: tuple[str, ...],
        last_failure: str | None,
    ) -> tuple[ActionSpec, dict[str, Any]] | None:
        """Run decision, validate action name + schema, and retry ONCE with validation error."""
        allowed = [session.actions[n] for n in candidate_names if n in session.actions]
        if not allowed:
            return None
        allowed_map = {a.name: a for a in allowed}
        context_tail = session.context_tail()

        failure_hint = last_failure
        for attempt in range(2):
            try:
                chosen_name, chosen_data = await self._decide_cb(
                    session.game,
                    state,
                    query,
                    allowed,
                    context_tail,
                    failure_hint,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stats["decision_failures"] += 1
                session.last_failure = f"Decision error: {exc}"
                return None

            spec = allowed_map.get(chosen_name) if isinstance(chosen_name, str) else None
            if spec is None:
                err = f"Unknown or disallowed action '{chosen_name}'. Allowed: {sorted(allowed_map)}."
            else:
                ok, err = validate_action_data(spec.schema, chosen_data)
                if ok:
                    return spec, dict(chosen_data)

            if attempt == 0:
                self.stats["validation_retries"] += 1
                failure_hint = f"Invalid action output: {err}"
                continue

            self.stats["decision_failures"] += 1
            session.last_failure = f"Invalid action output after retry: {err}"
            return None

        return None

    async def _execute_force_step(self, game: str, force: PendingForce) -> None:
        session = self.sessions.get(game)
        if session is None or session.pending_force is not force:
            return
        force.attempts += 1
        failure_hint = force.last_failure if force.last_failure is not None else session.last_failure
        picked = await self._decide_and_validate(
            session,
            state=force.state,
            query=force.query,
            candidate_names=force.action_names,
            last_failure=failure_hint,
        )
        if session.pending_force is not force:
            return
        if picked is None:
            session.finish_force(persist_context=False)
            return

        spec, data_dict = picked
        sent = await self._send_action(
            session,
            spec,
            data_dict,
            from_force=True,
            priority=force.priority,
            silent=force.silent,
        )
        if not sent and session.pending_force is force:
            session.finish_force(persist_context=False)

    async def _send_action(
        self,
        session: GameSession,
        spec: ActionSpec,
        data_dict: dict[str, Any],
        *,
        from_force: bool,
        priority: str = "low",
        silent: bool = False,
    ) -> bool:
        ws = self._game_conns.get(session.game)
        if ws is None:
            return False
        action_id = uuid.uuid4().hex
        timeout = max(0.05, float(self.action_timeout_sec))
        session.register_in_flight(
            action_id,
            spec.name,
            data_dict,
            from_force=from_force,
            timeout_sec=timeout,
            priority=priority,
            silent=silent,
        )
        ok = await self._send_json(ws, build_action_message(action_id, spec.name, data_dict))
        if not ok:
            session.in_flight.pop(action_id, None)
            if from_force and session.pending_force is not None and session.pending_force.in_flight_action_id == action_id:
                session.pending_force.in_flight_action_id = None
            return False
        self.stats["actions_sent"] += 1
        self._start_timeout(session.game, action_id, timeout)
        return True

    def _start_timeout(self, game: str, action_id: str, timeout_sec: float) -> None:
        self._cancel_timeout(action_id)

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(timeout_sec)
            except asyncio.CancelledError:
                return
            self._timeout_tasks.pop(action_id, None)
            session = self.sessions.get(game)
            if session is None:
                return
            expired = session.expire_in_flight(action_id)
            if expired is not None:
                self.stats["action_timeouts"] += 1

        self._timeout_tasks[action_id] = asyncio.create_task(_watchdog())

    def _cancel_timeout(self, action_id: str) -> None:
        task = self._timeout_tasks.pop(action_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def _proactive_loop(self) -> None:
        try:
            while self.is_running and self.proactive:
                await asyncio.sleep(max(0.5, float(self.proactive_interval_sec)))
                for game in list(self._game_conns):
                    session = self.sessions.get(game)
                    if session is None or not session.actions or session.pending_force is not None or session.in_flight:
                        continue
                    picked = await self._decide_and_validate(
                        session,
                        state=None,
                        query="Proactively choose a helpful registered action for the current game state.",
                        candidate_names=tuple(session.actions.keys()),
                        last_failure=session.last_failure,
                    )
                    if picked is not None and not session.pending_force and not session.in_flight:
                        spec, data_dict = picked
                        await self._send_action(session, spec, data_dict, from_force=False)
        except asyncio.CancelledError:
            return

    # -- Proposals (API/PROPOSALS.md) ---------------------------------------

    async def request_reregister_all(self, game: str | None = None) -> int:
        """Send ``actions/reregister_all`` to one game or all connected games."""
        targets = [self._game_conns[game]] if (game and game in self._game_conns) else list(self._connections)
        sent = 0
        payload = build_reregister_all_message()
        for ws in targets:
            if await self._send_json(ws, payload):
                sent += 1
        return sent

    async def request_graceful_shutdown(self, game: str | None = None, *, wants_shutdown: bool = True) -> int:
        """Send ``shutdown/graceful`` to one game or all connected games."""
        if game:
            session = self.sessions.get(game)
            if session is not None:
                session.wants_shutdown = bool(wants_shutdown)
            targets = [self._game_conns[game]] if game in self._game_conns else []
        else:
            for session in self.sessions.all_sessions():
                session.wants_shutdown = bool(wants_shutdown)
            targets = list(self._connections)
        sent = 0
        payload = build_shutdown_graceful_message(wants_shutdown=wants_shutdown)
        for ws in targets:
            if await self._send_json(ws, payload):
                sent += 1
        return sent

    async def request_immediate_shutdown(self, game: str | None = None) -> int:
        """Send ``shutdown/immediate`` to one game or all connected games."""
        targets = [self._game_conns[game]] if (game and game in self._game_conns) else list(self._connections)
        sent = 0
        payload = build_shutdown_immediate_message()
        for ws in targets:
            if await self._send_json(ws, payload):
                sent += 1
        return sent
