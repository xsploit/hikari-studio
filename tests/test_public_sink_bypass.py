"""Nothing publishes around PublicSink: an AST check of server.py, modules/, core/ and plugins/.

* The on-air ledger's write points (``record_line`` / ``record_result``) are touched only by the two ledger
  writers (``StudioRuntime.onair_record`` / ``onair_record_fact``), and those writers are called only by the
  ``PublicSink(...)`` composition (the lambdas it is built with) - never directly.
* An OBS voice lane (``obs_voice``) is read only by the viewer lane itself, ``attach_viewer`` and
  ``broadcast_json``; ``broadcast_json`` decides public voice only through ``_public_voice``, which asks
  ``sink.voice``; a single-socket send (``send_json``) refuses voice events for stage-only (OBS) lanes; and only
  those two methods offer anything to a lane.
* A public prompt is assembled only by the sink: a ``PromptContext`` is built only by the memory store (private
  memory), ``StudioRuntime.prompt_context`` (the private turn) and ``PublicPrompt.context`` (what
  ``PublicSink.public_prompt`` returns); the fields that make a prompt public (``history_override``, which keeps
  private memory out, and ``aux_user_message``) are set nowhere else; every reply generation in server.py comes after
  a sink gate in its function, and a turn's ``ctx`` is only the private context or ``PublicPrompt.context()``.
  (The game plugins' own model calls decide game actions from game state - public by kind, no private source.)

    py -3.13 -B tests/test_public_sink_bypass.py
"""
from __future__ import annotations

import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [ROOT / "server.py", *sorted((ROOT / "modules").glob("*.py")), *sorted((ROOT / "core").glob("*.py")),
           *sorted((ROOT / "plugins").glob("*.py"))]
LEDGER_MODULE = ROOT / "modules" / "onair_ledger.py"


def parse(path: Path) -> ast.Module:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    return tree


def owner(node: ast.AST) -> str:
    """'Class.func' / 'func' of the innermost def around `node` ('' at module level)."""
    names: list[str] = []
    cur = getattr(node, "parent", None)
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(cur.name)
        cur = getattr(cur, "parent", None)
    names.reverse()
    if len(names) >= 2 and names[-2][:1].isupper():
        return ".".join(names[-2:])
    return names[-1] if names else ""


def attrs(tree: ast.Module, *names: str) -> list[ast.Attribute]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in names]


def calls(fn: ast.AST, attr: str) -> list[ast.Call]:
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr]


def function(tree: ast.Module, cls: str, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found")


def in_sink_composition(node: ast.AST) -> bool:
    """`node` sits in a lambda passed as write= / write_fact= to a PublicSink(...) call."""
    cur = getattr(node, "parent", None)
    while cur is not None and not isinstance(cur, ast.Lambda):
        cur = getattr(cur, "parent", None)
    kw = getattr(cur, "parent", None)
    call = getattr(kw, "parent", None)
    return (isinstance(kw, ast.keyword) and kw.arg in ("write", "write_fact") and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name) and call.func.id == "PublicSink")


class LedgerBypassTests(unittest.TestCase):
    def test_only_the_two_writers_touch_the_ledger_write_points(self):
        bad = []
        for path in SOURCES:
            if path == LEDGER_MODULE:
                continue
            for node in attrs(parse(path), "record_line", "record_result"):
                where = owner(node)
                if where not in ("StudioRuntime.onair_record", "StudioRuntime.onair_record_fact"):
                    bad.append(f"{path.name}:{node.lineno} {where}")
        self.assertEqual(bad, [])

    def test_the_writers_are_called_only_by_the_sink_composition(self):
        bad, composed = [], 0
        for path in SOURCES:
            for node in attrs(parse(path), "onair_record", "onair_record_fact"):
                parent = getattr(node, "parent", None)
                if isinstance(parent, ast.Call) and parent.func is node:
                    if in_sink_composition(node):
                        composed += 1
                    else:
                        bad.append(f"{path.name}:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])
        self.assertEqual(composed, 2)


class ObsBypassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = parse(ROOT / "server.py")

    def test_obs_voice_is_read_only_by_the_lane_and_the_two_senders(self):
        bad = []
        for path in SOURCES:
            for node in attrs(self.server if path.name == "server.py" else parse(path), "obs_voice"):
                if owner(node) not in ("ViewerChannel.__init__", "StudioRuntime.attach_viewer",
                                       "StudioRuntime.broadcast_json"):
                    bad.append(f"{path.name}:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])

    def test_public_voice_is_decided_by_the_sink_alone(self):
        broadcast = function(self.server, "StudioRuntime", "broadcast_json")
        decide = function(self.server, "StudioRuntime", "_public_voice")
        self.assertTrue(calls(broadcast, "_public_voice"))
        sink_calls = calls(decide, "voice")
        self.assertTrue(sink_calls and all(isinstance(c.func.value, ast.Name) and c.func.value.id == "sink"
                                           for c in sink_calls))
        # the OBS lane list in broadcast_json lets voice through only on `public_voice`
        uses = [n for n in ast.walk(broadcast) if isinstance(n, ast.Name) and n.id == "public_voice"
                and isinstance(n.ctx, ast.Load)]
        self.assertTrue(uses)

    def test_a_single_socket_send_never_carries_voice_to_obs(self):
        send = function(self.server, "StudioRuntime", "send_json")
        refusals = [n for n in ast.walk(send) if isinstance(n, ast.Compare)
                    and any(isinstance(c, ast.Name) and c.id == "VOICE_EVENTS" for c in n.comparators)]
        self.assertTrue(refusals)
        self.assertTrue(attrs(send, "stage_only"))

    def test_only_the_two_senders_offer_to_a_lane(self):
        bad = []
        for path in SOURCES:
            for node in attrs(self.server if path.name == "server.py" else parse(path), "offer_reliable",
                              "offer_telemetry"):
                parent = getattr(node, "parent", None)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    continue
                if owner(node) not in ("StudioRuntime.broadcast_json", "StudioRuntime.send_json") \
                        and not owner(node).startswith("ViewerChannel."):
                    bad.append(f"{path.name}:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])


MODEL_CALLS = ("generate_reply", "generate_reply_with_voice", "_complete_commentary")
SINK_GATES = ("public_prompt", "_public_gate")
PUBLIC_FIELDS = ("history_override", "aux_user_message")


def name_of(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def enclosing_def(node: ast.AST) -> ast.AST | None:
    cur = getattr(node, "parent", None)
    while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
        cur = getattr(cur, "parent", None)
    return cur


def named_def(tree: ast.AST, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


class PromptBypassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = parse(ROOT / "server.py")

    def test_a_prompt_context_is_built_only_by_the_memory_store_and_the_sink(self):
        allowed = {("public_sink.py", "PublicPrompt.context"), ("server.py", "StudioRuntime.prompt_context")}
        bad = []
        for path in SOURCES:
            for node in ast.walk(self.server if path.name == "server.py" else parse(path)):
                if isinstance(node, ast.Call) and name_of(node) == "PromptContext":
                    if path.name != "memory_store.py" and (path.name, owner(node)) not in allowed:
                        bad.append(f"{path.name}:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])

    def test_the_public_prompt_fields_are_set_only_by_the_sink(self):
        bad = []
        for path in SOURCES:
            for node in ast.walk(self.server if path.name == "server.py" else parse(path)):
                targets = (node.targets if isinstance(node, ast.Assign)
                           else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
                for t in targets:
                    if isinstance(t, ast.Attribute) and t.attr in PUBLIC_FIELDS:
                        bad.append(f"{path.name}:{node.lineno} {owner(node)} sets .{t.attr}")
                if (isinstance(node, ast.Call) and name_of(node) == "PromptContext" and path.name != "public_sink.py"
                        and any(k.arg in PUBLIC_FIELDS for k in node.keywords)):
                    bad.append(f"{path.name}:{node.lineno} {owner(node)} builds a public PromptContext")
                if isinstance(node, ast.Call) and name_of(node) == "setattr" and len(node.args) > 1 \
                        and isinstance(node.args[1], ast.Constant) and node.args[1].value in PUBLIC_FIELDS:
                    bad.append(f"{path.name}:{node.lineno} {owner(node)} setattr")
        self.assertEqual(bad, [])

    def test_every_reply_generation_comes_after_a_sink_gate(self):
        bad, seen = [], 0
        for node in ast.walk(self.server):
            if not (isinstance(node, ast.Call) and name_of(node) in MODEL_CALLS):
                continue
            seen += 1
            fn = enclosing_def(node)
            gates = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and name_of(c) in SINK_GATES
                     and c.lineno < node.lineno]
            if not gates:
                bad.append(f"server.py:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])
        self.assertGreaterEqual(seen, 6)
        gate = named_def(self.server, "_public_gate")
        self.assertTrue([c for c in calls(gate, "public_prompt")
                         if isinstance(c.func.value, ast.Name) and c.func.value.id == "sink"])

    def test_a_turn_context_is_the_private_one_or_the_sinks(self):
        turn = named_def(self.server, "_chat_turn")
        bad = []
        for node in ast.walk(turn):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ctx" for t in node.targets):
                v = node.value
                ok = ((isinstance(v, ast.Constant) and v.value is None)
                      or (isinstance(v, ast.Call) and name_of(v) == "context" and owner(node) == "_public_gate")
                      or (isinstance(v, ast.Await) and isinstance(v.value, ast.Call)
                          and name_of(v.value) == "prompt_context"))
                if not ok:
                    bad.append(f"server.py:{node.lineno} {owner(node)}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
