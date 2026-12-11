"""Pure Neuro SDK WebSocket protocol, session state, deterministic schema validation, and server.

Implements the server (AI) side of the official VedalAI Neuro SDK protocol
(``API/SPECIFICATION.md``) with no dependency on Hikari Studio internals so every
protocol rule and safety bound can be tested in isolation.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
import json
import math
import time
from typing import Any, Awaitable, Callable
import uuid

from websockets.asyncio.server import Request, Response, Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_ACTION_TIMEOUT_SEC = 20.0
DEFAULT_DECISION_TIMEOUT_SEC = 15.0
DEFAULT_PROACTIVE_INTERVAL_SEC = 15.0
DEFAULT_SPEECH_EXPIRY_SEC = 30.0
DEFAULT_MAX_FORCE_ATTEMPTS = 3
DEFAULT_CHARACTER_ID = "hikari"
DEFAULT_DISPLAY_NAME = "Hikari"

# Safety bounds
MAX_WS_MESSAGE_BYTES = 256 * 1024
MAX_JSON_DEPTH = 32
MAX_SCHEMA_DEPTH = 8
MAX_PATTERN_LENGTH = 256
MAX_ACTIONS_PER_GAME = 64
MAX_CONTEXT_LOG = 50
MAX_CONTEXT_MESSAGE_CHARS = 4000
MAX_ACTIVE_SPEECH_LINES = 16
MAX_RETAINED_SESSIONS = 16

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

# Supported constraint keywords (covering official Unity & Godot Neuro SDKs) strictly enforced on payloads.
# `pattern` and `format` are treated as non-enforced annotations (games validate on receipt) to avoid
# catastrophic regex backtracking on the event loop.
SUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset({
    "type",
    "properties",
    "required",
    "additionalProperties",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "items",
    "minItems",
    "maxItems",
    "uniqueItems",
})

# Non-constraining metadata annotations (kept in the schema text for the model, never enforced locally).
ANNOTATION_SCHEMA_KEYWORDS: frozenset[str] = frozenset({
    "description",
    "title",
    "format",
    "pattern",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$schema",
    "$id",
    "$anchor",
})

# Reference keywords that make standalone local enforcement impossible.
UNSAFE_SCHEMA_KEYWORDS: frozenset[str] = frozenset({
    "$ref",
    "$dynamicRef",
})

_VALID_JSON_TYPES: frozenset[str] = frozenset({
    "object", "string", "integer", "number", "boolean", "array", "null",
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
    schema_warnings: tuple[str, ...] = ()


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
    """The single outstanding ``action`` awaiting its matching ``action/result``."""
    action_id: str
    game: str
    name: str
    data: dict[str, Any]
    from_force: bool
    priority: str = "low"
    silent: bool = False
    ephemeral_context: bool = False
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
# Deterministic JSON Schema validator (single built-in implementation)
# ---------------------------------------------------------------------------

def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _is_non_neg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _prepare_schema_node(
    node: Any,
    *,
    depth: int,
    node_path: tuple[str, ...],
    warnings: list[str],
) -> tuple[bool, str | None, dict[str, Any] | None]:
    if depth > MAX_SCHEMA_DEPTH:
        return False, f"Action schema exceeds max depth {MAX_SCHEMA_DEPTH}", None
    if not isinstance(node, dict):
        return False, "Schema node must be a JSON object", None

    out: dict[str, Any] = dict(node)
    for key in node:
        if key in UNSAFE_SCHEMA_KEYWORDS:
            return False, f"Unsafe JSON schema keyword rejected: '{key}'", None
        if key not in SUPPORTED_SCHEMA_KEYWORDS and key not in ANNOTATION_SCHEMA_KEYWORDS:
            warnings.append(f"Skipping unsupported JSON schema keyword '{key}' at {'.'.join(node_path) or '$'}")

    if "type" in node:
        t = node["type"]
        if isinstance(t, str):
            if t not in _VALID_JSON_TYPES:
                return False, f"Unknown JSON schema type '{t}'", None
        elif isinstance(t, list) and t and all(isinstance(x, str) and x in _VALID_JSON_TYPES for x in t):
            pass
        else:
            return False, "Schema 'type' must be a valid JSON type name or non-empty list of type names", None

    if "properties" in node:
        props = node["properties"]
        if not isinstance(props, dict):
            return False, "Schema 'properties' must be an object", None
        prepared_props: dict[str, Any] = {}
        for prop_name, prop_schema in props.items():
            ok, err, prep_child = _prepare_schema_node(
                prop_schema,
                depth=depth + 1,
                node_path=(*node_path, "properties", str(prop_name)),
                warnings=warnings,
            )
            if not ok:
                return False, err, None
            prepared_props[str(prop_name)] = prep_child
        out["properties"] = prepared_props

    if "required" in node:
        req = node["required"]
        if not isinstance(req, list) or not all(isinstance(item, str) for item in req):
            return False, "Schema 'required' must be a list of strings", None

    if "additionalProperties" in node and not isinstance(node["additionalProperties"], bool):
        warnings.append(
            f"Skipping non-boolean 'additionalProperties' constraint at {'.'.join(node_path) or '$'}"
        )

    if "enum" in node:
        if not isinstance(node["enum"], list) or not node["enum"]:
            return False, "Schema 'enum' must be a non-empty list", None

    for num_key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if num_key in node and not _is_finite_number(node[num_key]):
            return False, f"Schema '{num_key}' must be a finite number", None

    for int_key in ("minLength", "maxLength", "minItems", "maxItems"):
        if int_key in node and not _is_non_neg_int(node[int_key]):
            return False, f"Schema '{int_key}' must be a non-negative integer", None

    if "uniqueItems" in node and not isinstance(node["uniqueItems"], bool):
        return False, "Schema 'uniqueItems' must be a boolean", None

    if "pattern" in node and isinstance(node["pattern"], str) and len(node["pattern"]) > MAX_PATTERN_LENGTH:
        out["pattern"] = node["pattern"][:MAX_PATTERN_LENGTH]

    if "items" in node:
        ok, err, prep_items = _prepare_schema_node(
            node["items"],
            depth=depth + 1,
            node_path=(*node_path, "items"),
            warnings=warnings,
        )
        if not ok:
            return False, err, None
        out["items"] = prep_items

    return True, None, out


def prepare_action_schema(
    schema: Any,
) -> tuple[bool, str | None, dict[str, Any] | None, list[str]]:
    """Validate and prepare an action schema (truncating ``pattern`` hints to 256 chars).

    Returns ``(ok, error, prepared_schema, warnings)``. ``pattern`` and ``format`` are kept
    as non-enforced annotations for the model; unsupported non-ref keywords (including unused
    ``$defs``/``$vocabulary``/``$dynamicAnchor``) are skipped with warnings rather than
    dropping the action. Only ``$ref``/``$dynamicRef`` and structural errors reject registration.
    """
    warnings: list[str] = []
    if schema is None or schema == {}:
        return True, None, None, warnings
    if not isinstance(schema, dict):
        return False, "Action schema must be a JSON object", None, warnings
    if schema.get("type") != "object":
        return False, "Action schema root type must be 'object'", None, warnings
    ok, err, prepared = _prepare_schema_node(
        schema,
        depth=0,
        node_path=(),
        warnings=warnings,
    )
    return ok, err, prepared, warnings


def validate_action_schema(schema: Any) -> tuple[bool, str | None]:
    """Validate an action's registration schema (empty/omitted or ``type: "object"``)."""
    ok, err, _prepared, _warnings = prepare_action_schema(schema)
    return ok, err


def _is_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return _is_finite_number(value)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON-typed equality where ``True != 1`` and ints compare with exact precision."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _validate_value(
    schema: dict[str, Any],
    value: Any,
    path: str = "$",
) -> tuple[bool, str | None]:
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _is_json_type(value, expected_type):
            return False, f"{path}: expected type '{expected_type}', got {type(value).__name__}"
    elif isinstance(expected_type, list):
        if not any(_is_json_type(value, t) for t in expected_type):
            return False, f"{path}: expected one of types {expected_type}, got {type(value).__name__}"

    if "const" in schema and not _json_equal(value, schema["const"]):
        return False, f"{path}: value must equal {schema['const']!r}"

    if "enum" in schema:
        if not any(_json_equal(value, candidate) for candidate in schema["enum"]):
            return False, f"{path}: value {value!r} is not in enum {schema['enum']!r}"

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False, f"{path}: string shorter than minLength {schema['minLength']}"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False, f"{path}: string longer than maxLength {schema['maxLength']}"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return False, f"{path}: number must be finite"
        if "minimum" in schema and value < schema["minimum"]:
            return False, f"{path}: {value} < minimum {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return False, f"{path}: {value} > maximum {schema['maximum']}"
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False, f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}"
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            return False, f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}"

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False, f"{path}: array shorter than minItems {schema['minItems']}"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False, f"{path}: array longer than maxItems {schema['maxItems']}"
        if schema.get("uniqueItems") is True:
            for idx, item in enumerate(value):
                for prev in value[:idx]:
                    if _json_equal(item, prev):
                        return False, f"{path}: array items must be unique"
        if "items" in schema:
            item_schema = schema["items"]
            for idx, item in enumerate(value):
                ok, err = _validate_value(item_schema, item, f"{path}[{idx}]")
                if not ok:
                    return False, err

    if isinstance(value, dict):
        required = schema.get("required") or ()
        for req_key in required:
            if req_key not in value:
                return False, f"{path}: missing required property '{req_key}'"
        properties = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = [k for k in value if k not in properties]
            if extra:
                return False, f"{path}: unexpected additional property '{extra[0]}'"
        for prop_name, prop_schema in properties.items():
            if prop_name in value:
                ok, err = _validate_value(prop_schema, value[prop_name], f"{path}.{prop_name}")
                if not ok:
                    return False, err

    return True, None


def validate_action_data(schema: dict[str, Any] | None, data: Any) -> tuple[bool, str | None]:
    """Validate action payload ``data`` deterministically against an accepted action schema."""
    if not isinstance(data, dict):
        return False, f"Action data must be a JSON object, got {type(data).__name__}"
    if not schema:
        if data:
            return False, "Action takes no parameters; expected an empty object {}"
        return True, None
    ok_schema, schema_err = validate_action_schema(schema)
    if not ok_schema:
        return False, schema_err
    return _validate_value(schema, data, "$")


# ---------------------------------------------------------------------------
# Protocol parsing & S2C message builders
# ---------------------------------------------------------------------------

def _json_depth_exceeded(raw: str, max_depth: int = MAX_JSON_DEPTH) -> bool:
    """Linear-time JSON nesting depth check that ignores brackets inside string literals."""
    depth = 0
    in_string = False
    escaped = False
    for ch in raw:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return True
        elif ch in "}]":
            depth -= 1
    return False


def parse_client_message(raw: str | bytes) -> ClientMessage | None:
    """Parse and validate a single plaintext C2S Neuro SDK JSON message.

    Per ``API/SPECIFICATION.md``, binary frames, malformed/deeply nested JSON, missing
    required fields, and unrecognized commands return ``None`` so the server silently
    ignores them without disconnecting.
    """
    if not isinstance(raw, str) or len(raw.encode("utf-8", errors="ignore")) > MAX_WS_MESSAGE_BYTES:
        return None
    if _json_depth_exceeded(raw, MAX_JSON_DEPTH):
        return None
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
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
        return ClientMessage(command, game, data, {
            "message": message[:MAX_CONTEXT_MESSAGE_CHARS],
            "silent": silent,
        })

    if command == "actions/register":
        actions_raw = data.get("actions")
        if not isinstance(actions_raw, list):
            return None
        specs: list[ActionSpec] = []
        rejected_count = 0
        for item in actions_raw:
            if not isinstance(item, dict):
                rejected_count += 1
                continue
            name = item.get("name")
            desc = item.get("description")
            if not isinstance(name, str) or not name.strip() or not isinstance(desc, str):
                rejected_count += 1
                continue
            raw_schema = item.get("schema")
            if raw_schema == {}:
                raw_schema = None
            ok_schema, _err, prepared_schema, warnings = prepare_action_schema(raw_schema)
            if not ok_schema:
                rejected_count += 1
                continue
            for warn in warnings:
                print(
                    f"[Hikari Studio] Neuro SDK schema warning ({game}/{name.strip()}): {warn}",
                    flush=True,
                )
            specs.append(ActionSpec(
                name=name.strip(),
                description=desc,
                schema=prepared_schema,
                schema_warnings=tuple(warnings),
            ))
        return ClientMessage(command, game, data, {"actions": specs, "rejected": rejected_count})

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
            if isinstance(expected_ms, bool) or not isinstance(expected_ms, (int, float)) or not math.isfinite(float(expected_ms)):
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


# ---------------------------------------------------------------------------
# Pure per-game session state
# ---------------------------------------------------------------------------

class GameSession:
    """Mutable per-game Neuro SDK session state (pure, bounded, no I/O)."""

    def __init__(
        self,
        game: str,
        *,
        context_limit: int = MAX_CONTEXT_LOG,
        max_actions: int = MAX_ACTIONS_PER_GAME,
        max_speech_lines: int = MAX_ACTIVE_SPEECH_LINES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.game: str = game
        self._clock = clock
        self._max_actions = max(1, int(max_actions))
        self._max_speech_lines = max(1, int(max_speech_lines))
        self.started: bool = False
        self.epoch: int = 0
        self.actions: dict[str, ActionSpec] = {}
        self.context_log: deque[ContextEntry] = deque(maxlen=max(1, int(context_limit)))
        self.pending_force: PendingForce | None = None
        self.in_flight: InFlightAction | None = None
        self.expired_action_ids: deque[str] = deque(maxlen=64)
        self.active_speech: dict[str, SpeechLine] = {}
        self.ended_speech_ids: deque[str] = deque(maxlen=128)
        self.last_failure: str | None = None

    def handle_startup(self) -> None:
        """Reset registered actions, bump session epoch, and clear active state per ``startup``."""
        self.started = True
        self.epoch += 1
        self.actions.clear()
        self.pending_force = None
        self.in_flight = None
        self.active_speech.clear()
        self.last_failure = None

    def register_actions(self, specs: list[ActionSpec]) -> tuple[list[str], int]:
        """Register or replace actions by name up to ``max_actions``.

        Returns ``(registered_names, dropped_over_limit)``.
        """
        added: list[str] = []
        dropped = 0
        for spec in specs:
            if spec.name not in self.actions and len(self.actions) >= self._max_actions:
                dropped += 1
                continue
            self.actions[spec.name] = spec
            added.append(spec.name)
        return added, dropped

    def unregister_actions(self, action_names: list[str]) -> list[str]:
        """Remove registered actions by name; unknown names are safely ignored."""
        removed: list[str] = []
        for name in action_names:
            if name in self.actions:
                del self.actions[name]
                removed.append(name)
        return removed

    def add_context(self, message: str, *, silent: bool) -> ContextEntry:
        """Append a bounded context message to the session history."""
        entry = ContextEntry(
            message=message[:MAX_CONTEXT_MESSAGE_CHARS],
            silent=silent,
            timestamp=self._clock(),
        )
        self.context_log.append(entry)
        return entry

    def begin_force(
        self,
        *,
        state: str | None,
        query: str,
        action_names: tuple[str, ...],
        ephemeral_context: bool = False,
        priority: str = "low",
        silent: bool = False,
    ) -> tuple[PendingForce | None, str | None]:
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

    def register_in_flight(
        self,
        action_id: str,
        name: str,
        data: dict[str, Any],
        *,
        from_force: bool,
        timeout_sec: float,
        priority: str = "low",
        silent: bool = False,
        ephemeral_context: bool = False,
    ) -> InFlightAction | None:
        """Claim the session's single outstanding-action slot; returns None if already occupied."""
        if self.in_flight is not None:
            return None
        item = InFlightAction(
            action_id=action_id,
            game=self.game,
            name=name,
            data=dict(data),
            from_force=from_force,
            priority=priority,
            silent=silent,
            ephemeral_context=ephemeral_context,
            sent_at=self._clock(),
            timeout_sec=timeout_sec,
        )
        self.in_flight = item
        if from_force and self.pending_force is not None:
            self.pending_force.in_flight_action_id = action_id
        return item

    def clear_in_flight(self, action_id: str) -> InFlightAction | None:
        """Release the in-flight slot if it matches ``action_id`` (e.g. send failure)."""
        if self.in_flight is None or self.in_flight.action_id != action_id:
            return None
        item = self.in_flight
        self.in_flight = None
        if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
            self.pending_force.in_flight_action_id = None
        return item

    def resolve_action_result(
        self,
        action_id: str,
        *,
        success: bool,
        message: str = "",
    ) -> tuple[InFlightAction | None, bool]:
        """Apply an incoming ``action/result`` against the single in-flight action.

        Returns ``(in_flight_action, should_retry_force)``. Unknown or already-expired ids
        return ``(None, False)`` and are discarded cleanly.
        """
        if self.in_flight is None or self.in_flight.action_id != action_id:
            return None, False
        item = self.in_flight
        self.in_flight = None

        should_retry = False
        if success:
            if not item.ephemeral_context:
                self.last_failure = None
            if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
                self.finish_force(persist_context=True)
        else:
            fail_msg = message.strip() if message else f"Action '{item.name}' failed."
            # Keep ephemeral failure hints scoped to the force, never on the persistent session.
            if not item.ephemeral_context:
                self.last_failure = fail_msg
            if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
                self.pending_force.in_flight_action_id = None
                self.pending_force.last_failure = fail_msg
                should_retry = True

        return item, should_retry

    def expire_in_flight(self, action_id: str, *, reason: str = "") -> InFlightAction | None:
        """Mark the single in-flight action timed out, releasing any waiting force cleanly."""
        if self.in_flight is None or self.in_flight.action_id != action_id:
            return None
        item = self.in_flight
        self.in_flight = None
        self.expired_action_ids.append(action_id)
        if not item.ephemeral_context:
            self.last_failure = reason or f"Action '{item.name}' timed out after {item.timeout_sec:.1f}s."
        if self.pending_force is not None and self.pending_force.in_flight_action_id == action_id:
            self.finish_force(persist_context=False)
        return item

    def start_speech(
        self,
        line_id: str,
        speaker: str,
        *,
        text: str = "",
        reply: str = "maybe",
        expected_duration_ms: int | None = None,
        responder: str | None = None,
    ) -> SpeechLine | None:
        """Record a ``speech/started`` line; enforces ``max_speech_lines`` and deduplicates ids."""
        if line_id in self.ended_speech_ids or line_id in self.active_speech:
            return None
        if len(self.active_speech) >= self._max_speech_lines:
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
        """Compact public summary of this game session (never includes ephemeral force context)."""
        return {
            "game": self.game,
            "actions": list(self.actions.keys()),
            "recent_context": [e.message for e in list(self.context_log)[-6:]],
            "has_pending_force": self.pending_force is not None,
            "has_in_flight_action": self.in_flight is not None,
        }


class NeuroSessionStore:
    """Bounded registry of per-game :class:`GameSession` objects."""

    def __init__(
        self,
        *,
        context_limit: int = MAX_CONTEXT_LOG,
        max_actions: int = MAX_ACTIONS_PER_GAME,
        max_speech_lines: int = MAX_ACTIVE_SPEECH_LINES,
        max_sessions: int = MAX_RETAINED_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._context_limit = context_limit
        self._max_actions = max_actions
        self._max_speech_lines = max_speech_lines
        self._max_sessions = max(1, int(max_sessions))
        self._clock = clock
        self._sessions: dict[str, GameSession] = {}

    def get(self, game: str) -> GameSession | None:
        return self._sessions.get(game)

    def get_or_create(self, game: str) -> GameSession | None:
        session = self._sessions.get(game)
        if session is not None:
            return session
        if len(self._sessions) >= self._max_sessions:
            return None
        session = GameSession(
            game,
            context_limit=self._context_limit,
            max_actions=self._max_actions,
            max_speech_lines=self._max_speech_lines,
            clock=self._clock,
        )
        self._sessions[game] = session
        return session

    def remove(self, game: str) -> GameSession | None:
        return self._sessions.pop(game, None)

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

    Uses ``websockets.asyncio.server.serve`` (websockets 15.x), rejects browser ``Origin``
    headers, binds each game to the connection that sent ``startup``, enforces a single
    outstanding action slot per session, and keeps protocol handling decoupled from Studio.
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
        decision_timeout_sec: float = DEFAULT_DECISION_TIMEOUT_SEC,
        proactive: bool = False,
        proactive_interval_sec: float = DEFAULT_PROACTIVE_INTERVAL_SEC,
        max_force_attempts: int = DEFAULT_MAX_FORCE_ATTEMPTS,
        max_actions_per_game: int = MAX_ACTIONS_PER_GAME,
        max_sessions: int = MAX_RETAINED_SESSIONS,
        character_id: str = DEFAULT_CHARACTER_ID,
        display_name: str = DEFAULT_DISPLAY_NAME,
    ) -> None:
        self._decide_cb = decide_cb
        self._on_context = on_context
        self._on_force = on_force
        self._on_action_result = on_action_result
        self._on_speech_ended = on_speech_ended
        self.action_timeout_sec = float(action_timeout_sec)
        self.decision_timeout_sec = float(decision_timeout_sec)
        self.proactive = bool(proactive)
        self.proactive_interval_sec = float(proactive_interval_sec)
        self.max_force_attempts = max(1, int(max_force_attempts))
        self.character_id = character_id
        self.display_name = display_name

        self.sessions = NeuroSessionStore(
            max_actions=max_actions_per_game,
            max_sessions=max_sessions,
        )
        self._server: Server | None = None
        self._closing_server: Server | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._bound_host: str | None = None
        self._bound_port: int | None = None
        self._connections: set[ServerConnection] = set()
        self._game_owners: dict[str, ServerConnection] = {}
        self._conn_games: dict[ServerConnection, set[str]] = {}
        self._timeout_tasks: dict[str, asyncio.Task[Any]] = {}
        self._force_tasks: dict[str, asyncio.Task[Any]] = {}
        self._speech_tasks: dict[tuple[str, str], asyncio.Task[Any]] = {}
        self._proactive_task: asyncio.Task[Any] | None = None
        self.stats: dict[str, int] = {
            "messages_received": 0,
            "messages_ignored": 0,
            "ownership_rejected": 0,
            "actions_rejected_schema": 0,
            "actions_dropped_limit": 0,
            "actions_dropped_unregistered": 0,
            "actions_dropped_stale_epoch": 0,
            "actions_sent": 0,
            "action_results_ok": 0,
            "action_results_failed": 0,
            "action_timeouts": 0,
            "decision_timeouts": 0,
            "validation_retries": 0,
            "decision_failures": 0,
            "forces_rejected_busy": 0,
            "speech_expired": 0,
            "origins_rejected": 0,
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
        return list(self._game_owners.keys())

    def _reject_browser_origins(self, connection: ServerConnection, request: Request) -> Response | None:
        """Reject WebSocket handshakes carrying a browser ``Origin`` header."""
        if "Origin" in request.headers:
            self.stats["origins_rejected"] += 1
            return connection.respond(HTTPStatus.FORBIDDEN, "Browser Origin headers are not allowed\n")
        return None

    async def start(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        """Start listening for Neuro SDK game clients on ``(host, port)``."""
        if self._close_task is not None and not self._close_task.done():
            await asyncio.shield(self._close_task)
        if self.is_running:
            return
        self._server = await serve(
            self._handle_connection,
            host,
            port,
            process_request=self._reject_browser_origins,
            max_size=MAX_WS_MESSAGE_BYTES,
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

    async def _finish_server_close(self, srv: Server) -> None:
        try:
            await srv.wait_closed()
        finally:
            if self._closing_server is srv:
                self._closing_server = None
            self._close_task = None
            self._connections.clear()
            self._game_owners.clear()
            self._conn_games.clear()
            self.sessions.clear()

    async def stop(self) -> None:
        """Stop the WebSocket server, close connections, cancel tasks, and await full teardown."""
        tasks: list[asyncio.Task[Any]] = []
        if self._proactive_task is not None:
            tasks.append(self._proactive_task)
            self._proactive_task = None
        tasks.extend(self._timeout_tasks.values())
        self._timeout_tasks.clear()
        tasks.extend(self._force_tasks.values())
        self._force_tasks.clear()
        tasks.extend(self._speech_tasks.values())
        self._speech_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        srv = self._server
        if srv is not None:
            self._server = None
            self._bound_host = None
            self._bound_port = None
            self._closing_server = srv
            srv.close(close_connections=True)
            self._close_task = asyncio.create_task(self._finish_server_close(srv))

        if self._close_task is not None:
            # Shield teardown so cancelling a caller (e.g. live-disable interrupted by studio stop)
            # never abandons wait_closed() before connections finish closing.
            await asyncio.shield(self._close_task)
        else:
            self._connections.clear()
            self._game_owners.clear()
            self._conn_games.clear()
            self.sessions.clear()

    def configure(
        self,
        *,
        action_timeout_sec: float | None = None,
        decision_timeout_sec: float | None = None,
        proactive: bool | None = None,
        proactive_interval_sec: float | None = None,
    ) -> None:
        """Update runtime tuning knobs without restarting the socket."""
        if action_timeout_sec is not None:
            self.action_timeout_sec = float(action_timeout_sec)
        if decision_timeout_sec is not None:
            self.decision_timeout_sec = float(decision_timeout_sec)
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

    def _cancel_game_tasks(self, game: str) -> None:
        ftask = self._force_tasks.pop(game, None)
        if ftask is not None and not ftask.done():
            ftask.cancel()
        session = self.sessions.get(game)
        if session is not None and session.in_flight is not None:
            self._cancel_timeout(session.in_flight.action_id)
        for key in [k for k in self._speech_tasks if k[0] == game]:
            stask = self._speech_tasks.pop(key, None)
            if stask is not None and not stask.done():
                stask.cancel()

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
                await self._dispatch(ws, session_id, msg)
        except ConnectionClosed:
            pass
        finally:
            self._connections.discard(ws)
            owned_games = self._conn_games.pop(ws, set())
            for game in owned_games:
                if self._game_owners.get(game) is ws:
                    del self._game_owners[game]
                    self._cancel_game_tasks(game)
                    session = self.sessions.remove(game)
                    if session is not None:
                        session.clear_active_speech_on_disconnect()
                        session.finish_force(persist_context=False)
                        session.in_flight = None

    async def _dispatch(self, ws: ServerConnection, session_id: str, msg: ClientMessage) -> None:
        owner = self._game_owners.get(msg.game)

        if msg.command == "startup":
            if owner is not None and owner is not ws:
                self.stats["ownership_rejected"] += 1
                self.stats["messages_ignored"] += 1
                return
            session = self.sessions.get_or_create(msg.game)
            if session is None:
                self.stats["messages_ignored"] += 1
                return
            self._game_owners[msg.game] = ws
            self._conn_games.setdefault(ws, set()).add(msg.game)
            self._cancel_game_tasks(msg.game)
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

        # Every non-startup message MUST come from the connection that owns `msg.game`.
        if owner is not ws:
            self.stats["ownership_rejected"] += 1
            self.stats["messages_ignored"] += 1
            return

        session = self.sessions.get(msg.game)
        if session is None:
            self.stats["messages_ignored"] += 1
            return

        if msg.command == "context":
            message = msg.parsed["message"]
            silent = msg.parsed["silent"]
            session.add_context(message, silent=silent)
            if self._on_context is not None:
                self._on_context(msg.game, message, silent)
            return

        if msg.command == "actions/register":
            self.stats["actions_rejected_schema"] += int(msg.parsed.get("rejected", 0))
            _added, dropped = session.register_actions(msg.parsed["actions"])
            self.stats["actions_dropped_limit"] += dropped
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
            # Respect the single outstanding-action slot: if a proactive action is still awaiting
            # its result, defer dispatch until that result (or its timeout) clears `in_flight`.
            if session.in_flight is None:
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
            elif session.pending_force is not None and session.in_flight is None:
                # A force queued while a proactive action held the slot can dispatch now.
                self._schedule_force_decision(msg.game, session.pending_force)
            return

        if msg.command == "speech/started":
            line = session.start_speech(
                msg.parsed["id"],
                msg.parsed["speaker"],
                text=msg.parsed["text"],
                reply=msg.parsed["reply"],
                expected_duration_ms=msg.parsed["expected_duration_ms"],
                responder=msg.parsed["responder"],
            )
            if line is not None:
                self._arm_speech_expiry(msg.game, line)
            return

        if msg.command == "speech/ended":
            line_id = msg.parsed["id"]
            self._cancel_speech_expiry(msg.game, line_id)
            line = session.end_speech(line_id)
            if line is not None and self._on_speech_ended is not None:
                self._on_speech_ended(msg.game, line)
            return

    def _schedule_force_decision(self, game: str, force: PendingForce) -> None:
        prev = self._force_tasks.get(game)
        if prev is not None and not prev.done():
            prev.cancel()
        task = asyncio.create_task(self._execute_force_step(game, force))
        self._force_tasks[game] = task
        task.add_done_callback(
            lambda t, g=game: self._force_tasks.pop(g, None) if self._force_tasks.get(g) is t else None
        )

    async def _decide_and_validate(
        self,
        session: GameSession,
        *,
        state: str | None,
        query: str,
        candidate_names: tuple[str, ...],
        last_failure: str | None,
        expected_epoch: int,
        persist_failure: bool = True,
    ) -> tuple[ActionSpec, dict[str, Any]] | None:
        """Run decision within a total deadline, validate, and retry ONCE with validation error.

        Retries and ``session.last_failure`` writes are guarded by ``expected_epoch`` so a
        pre-reset decision cannot retry or pollute a freshly reset session.
        """
        allowed = [session.actions[n] for n in candidate_names if n in session.actions]
        if not allowed:
            return None
        allowed_map = {a.name: a for a in allowed}
        context_tail = session.context_tail()
        deadline_sec = max(0.05, float(self.decision_timeout_sec))

        def _record_failure(reason: str) -> None:
            if persist_failure and session.epoch == expected_epoch:
                session.last_failure = reason

        async def _attempt_loop() -> tuple[ActionSpec, dict[str, Any]] | None:
            failure_hint = last_failure
            for attempt in range(2):
                if session.epoch != expected_epoch:
                    return None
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
                    if session.epoch != expected_epoch:
                        self.stats["actions_dropped_stale_epoch"] += 1
                        return None
                    self.stats["decision_failures"] += 1
                    _record_failure(f"Decision error: {exc}")
                    return None

                if session.epoch != expected_epoch:
                    self.stats["actions_dropped_stale_epoch"] += 1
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
                _record_failure(f"Invalid action output after retry: {err}")
                return None
            return None

        try:
            async with asyncio.timeout(deadline_sec):
                return await _attempt_loop()
        except TimeoutError:
            if session.epoch == expected_epoch:
                self.stats["decision_timeouts"] += 1
                self.stats["decision_failures"] += 1
                _record_failure(f"Decision timed out after {deadline_sec:.1f}s.")
            return None

    async def _execute_force_step(self, game: str, force: PendingForce) -> None:
        session = self.sessions.get(game)
        if session is None or session.pending_force is not force or session.in_flight is not None:
            return
        epoch = session.epoch
        force.attempts += 1
        failure_hint = force.last_failure if force.last_failure is not None else session.last_failure
        picked = await self._decide_and_validate(
            session,
            state=force.state,
            query=force.query,
            candidate_names=force.action_names,
            last_failure=failure_hint,
            expected_epoch=epoch,
            persist_failure=not force.ephemeral_context,
        )
        if session.epoch != epoch or session.pending_force is not force:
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
            expected_epoch=epoch,
            priority=force.priority,
            silent=force.silent,
            ephemeral_context=force.ephemeral_context,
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
        expected_epoch: int,
        priority: str = "low",
        silent: bool = False,
        ephemeral_context: bool = False,
    ) -> bool:
        """Send an ``action`` if owner/epoch match, the single slot is free, and the action is still registered."""
        ws = self._game_owners.get(session.game)
        if ws is None or self.sessions.get(session.game) is not session or session.in_flight is not None:
            return False
        if session.epoch != expected_epoch:
            self.stats["actions_dropped_stale_epoch"] += 1
            return False

        # Re-check at send time that the action was not unregistered or changed incompatibly during inference.
        current_spec = session.actions.get(spec.name)
        if current_spec is None:
            self.stats["actions_dropped_unregistered"] += 1
            return False
        ok_still, _ = validate_action_data(current_spec.schema, data_dict)
        if not ok_still:
            self.stats["actions_dropped_unregistered"] += 1
            return False

        action_id = uuid.uuid4().hex
        timeout = max(0.05, float(self.action_timeout_sec))
        item = session.register_in_flight(
            action_id,
            current_spec.name,
            data_dict,
            from_force=from_force,
            timeout_sec=timeout,
            priority=priority,
            silent=silent,
            ephemeral_context=ephemeral_context,
        )
        if item is None:
            return False

        # Arm watchdog BEFORE awaiting send so a fast action/result never races ahead of it.
        self._start_timeout(session.game, action_id, timeout)
        ok = await self._send_json(ws, build_action_message(action_id, current_spec.name, data_dict))
        if not ok:
            self._cancel_timeout(action_id)
            session.clear_in_flight(action_id)
            return False
        self.stats["actions_sent"] += 1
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
                # If a force was waiting behind a timed-out proactive action, dispatch it now.
                if session.pending_force is not None and session.in_flight is None:
                    self._schedule_force_decision(game, session.pending_force)

        self._timeout_tasks[action_id] = asyncio.create_task(_watchdog())

    def _cancel_timeout(self, action_id: str) -> None:
        task = self._timeout_tasks.pop(action_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _arm_speech_expiry(self, game: str, line: SpeechLine) -> None:
        key = (game, line.id)
        self._cancel_speech_expiry(game, line.id)
        delay = (
            max(0.02, line.expected_duration_ms / 1000.0)
            if line.expected_duration_ms is not None
            else DEFAULT_SPEECH_EXPIRY_SEC
        )

        async def _expire() -> None:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            self._speech_tasks.pop(key, None)
            session = self.sessions.get(game)
            if session is None:
                return
            ended = session.end_speech(line.id)
            if ended is not None:
                self.stats["speech_expired"] += 1
                if self._on_speech_ended is not None:
                    self._on_speech_ended(game, ended)

        self._speech_tasks[key] = asyncio.create_task(_expire())

    def _cancel_speech_expiry(self, game: str, line_id: str) -> None:
        task = self._speech_tasks.pop((game, line_id), None)
        if task is not None and not task.done():
            task.cancel()

    async def _proactive_loop(self) -> None:
        try:
            while self.is_running and self.proactive:
                await asyncio.sleep(max(0.05, float(self.proactive_interval_sec)))
                for game in list(self._game_owners):
                    session = self.sessions.get(game)
                    if (
                        session is None
                        or not session.actions
                        or session.pending_force is not None
                        or session.in_flight is not None
                    ):
                        continue
                    epoch = session.epoch
                    picked = await self._decide_and_validate(
                        session,
                        state=None,
                        query="Proactively choose a helpful registered action for the current game state.",
                        candidate_names=tuple(session.actions.keys()),
                        last_failure=session.last_failure,
                        expected_epoch=epoch,
                        persist_failure=True,
                    )
                    if session.epoch != epoch:
                        if picked is not None:
                            self.stats["actions_dropped_stale_epoch"] += 1
                        continue
                    if (
                        picked is not None
                        and session.pending_force is None
                        and session.in_flight is None
                    ):
                        spec, data_dict = picked
                        await self._send_action(
                            session,
                            spec,
                            data_dict,
                            from_force=False,
                            expected_epoch=epoch,
                        )
        except asyncio.CancelledError:
            return
