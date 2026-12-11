"""Hikari's one shared mood -> Omni-Bot playstyle. Offline: fake game transport, no ET server, no AI calls."""
from __future__ import annotations

import asyncio
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import etlegacy_game as game_mod
from modules.decision_engine import DecisionEngine
from plugins import etlegacy_game as plugin_mod
from plugins.etlegacy_game import STYLE_HOLD_SEC, playstyle_for_mood

GM = ROOT / "scripts" / "streaming" / "omnibot" / "adapters" / "et" / "scripts" / "hikari_game_plugin.gm"


class PlaystyleTests(unittest.TestCase):
    def test_mood_regions(self):
        self.assertEqual(playstyle_for_mood(0.0, 0.0), "normal")
        self.assertEqual(playstyle_for_mood(-0.3, 0.4), "careful")      # upset and wound up
        self.assertEqual(playstyle_for_mood(-0.5, -0.3), "careful")     # very down
        self.assertEqual(playstyle_for_mood(-0.3, 0.0), "normal")       # a bit down but calm
        self.assertEqual(playstyle_for_mood(0.4, 0.5), "aggressive")    # happy and hyped
        self.assertEqual(playstyle_for_mood(0.5, 0.1), "normal")        # happy but relaxed

    def test_game_events_through_the_real_shared_mood(self):
        def run(*nudges):
            engine = DecisionEngine(clock=lambda: 0.0)
            for emotion, weight in nudges:
                engine.nudge_mood(emotion, weight)
            st = engine.get_mood_state()
            return playstyle_for_mood(st["valence"], st["arousal"])
        self.assertEqual(run(("pout", 1.0)), "normal")                       # one death is not tilt
        self.assertEqual(run(("pout", 1.0), ("angry", 2.0)), "careful")      # second death in the same spot
        self.assertEqual(run(("excited", 1.0), ("excited", 1.0)), "normal")
        self.assertEqual(run(*[("excited", 1.0)] * 3), "aggressive")         # a three-kill streak


class _Transport(game_mod.EtLegacyGame):
    """EtLegacyGame with the UDP/log transport replaced by an in-memory bot that answers hikari_state."""

    def __init__(self, style_line: str) -> None:
        super().__init__(Path(tempfile.gettempdir()) / "unused-hikari.log", 1)
        self.sent: list[str] = []
        self.style_line = style_line
        self.nonce = ""

    def roster_info(self):
        return 12, {"Hikari"}, "goldrush"

    def rcon(self, command: str) -> None:
        self.sent.append(command)
        if command.startswith("bot hikari_state "):
            self.nonce = command.split()[-1]

    def tail(self) -> str:
        return f"HIKARI_GAME_BEGIN {self.nonce}\n{self.style_line}\nHIKARI_GAME_END {self.nonce}\n"


class TransportTests(unittest.TestCase):
    def test_snapshot_reads_the_bot_playstyle(self):
        with patch.object(game_mod, "match_state", side_effect=lambda *_a, **_k: {"alive": True}):
            snap = _Transport("HIKARI_GAME_STYLE careful").snapshot()
            self.assertTrue(snap["options_complete"])
            self.assertEqual(snap["playstyle"], "careful")
            bogus = _Transport("HIKARI_GAME_STYLE kamikaze").snapshot()
            self.assertTrue(bogus["options_complete"])
            self.assertNotIn("playstyle", bogus)

    def test_set_style_only_sends_known_styles(self):
        game = _Transport("")
        self.assertTrue(game.set_style("careful"))
        self.assertFalse(game.set_style("kamikaze; quit"))
        self.assertEqual(game.sent, ["bot hikari_style careful"])

    def test_gm_style_table_matches_studio(self):
        text = GM.read_text(encoding="utf-8")
        table = re.search(r"HikariStyleMinHealth = \{([^}]*)\}", text)
        self.assertIsNotNone(table)
        floors = dict(re.findall(r"(\w+) = ([0-9.]+)", table.group(1)))
        self.assertEqual(set(floors), set(game_mod.PLAYSTYLES))
        self.assertEqual(float(floors["aggressive"]), 0.0)
        self.assertLess(float(floors["normal"]), float(floors["careful"]))
        self.assertIn('global HikariPlay = { style = "normal" }', text)
        self.assertEqual(text.count("{"), text.count("}"))


class _FakeGame:
    def __init__(self) -> None:
        self.styles: list[str] = []

    def set_style(self, style: str) -> bool:
        self.styles.append(style)
        return True


class _Decisions:
    def __init__(self, valence=0.0, arousal=0.0, label="calm, at baseline"):
        self.state = {"valence": valence, "arousal": arousal, "label": label}
        self.nudges: list[tuple[str, float]] = []

    def get_mood_state(self):
        return dict(self.state)

    def nudge_mood(self, emotion, weight):
        self.nudges.append((emotion, weight))


def _plugin(decisions=None):
    plugin = plugin_mod.EtLegacyGamePlugin()
    studio = SimpleNamespace(ai=SimpleNamespace(cfg={}), config=SimpleNamespace(data={"ai": {}}),
                             decisions=decisions or _Decisions())
    plugin.register(SimpleNamespace(register=lambda *a: None), studio)
    plugin.game = _FakeGame()
    plugin.updated = 1000.0
    plugin.events = []
    plugin._emit_entertain_event = lambda kind, status, match, **kw: plugin.events.append((kind, status, kw))
    return plugin


class PluginMoodTests(unittest.TestCase):
    def test_upset_mood_switches_to_careful_and_speaks_once(self):
        plugin = _plugin(_Decisions(-0.4, 0.5, "a bit down and energetic"))
        plugin._mood_why = "died 2 times in the same spot"
        asyncio.run(plugin._update_mood({"playstyle": "normal"}))
        self.assertEqual(plugin.game.styles, ["careful"])
        self.assertEqual(len(plugin.events), 1)
        kind, status, kw = plugin.events[0]
        self.assertEqual((kind, status), ("mood_changed", "confirmed"))
        self.assertEqual(kw["detail"]["mood"], {"feeling": "a bit down and energetic", "playstyle": "careful",
                                                "why": "died 2 times in the same spot"})
        plugin.updated += 30
        asyncio.run(plugin._update_mood({"playstyle": "careful"}))       # bot confirmed: nothing new
        self.assertEqual((plugin.game.styles, len(plugin.events)), (["careful"], 1))

    def test_playstyle_holds_before_changing_again(self):
        decisions = _Decisions(0.5, 0.6)
        plugin = _plugin(decisions)
        asyncio.run(plugin._update_mood({"playstyle": "normal"}))
        self.assertEqual(plugin._mood_style, "aggressive")
        decisions.state.update(valence=-0.5, arousal=0.5)
        plugin.updated += STYLE_HOLD_SEC - 1
        asyncio.run(plugin._update_mood({"playstyle": "aggressive"}))
        self.assertEqual(plugin._mood_style, "aggressive")
        plugin.updated += 1
        asyncio.run(plugin._update_mood({"playstyle": "aggressive"}))
        self.assertEqual(plugin._mood_style, "careful")
        self.assertEqual(len(plugin.events), 2)

    def test_resync_after_server_restart_is_throttled(self):
        plugin = _plugin()
        asyncio.run(plugin._update_mood({}))              # old GM / fresh server: no style reported
        plugin.updated += 5
        asyncio.run(plugin._update_mood({}))
        plugin.updated += 5
        asyncio.run(plugin._update_mood({"playstyle": "aggressive"}))
        self.assertEqual(plugin.game.styles, ["normal", "normal"])
        self.assertEqual(plugin.events, [])

    def test_fixed_playstyle_pins_the_bot_and_skips_mood(self):
        plugin = _plugin(_Decisions(-0.6, 0.6))
        plugin.on_settings_changed({"playstyle": "aggressive"})
        asyncio.run(plugin._update_mood({"playstyle": "normal"}))
        self.assertEqual(plugin.game.styles, ["aggressive"])
        self.assertEqual(plugin.events, [])

    def test_playstyle_setting_is_validated(self):
        plugin = _plugin()
        self.assertEqual(plugin.settings["playstyle"], "auto")
        plugin.on_settings_changed({"playstyle": "careful"})
        self.assertEqual(plugin.settings["playstyle"], "careful")
        plugin.on_settings_changed({"playstyle": "kamikaze"})
        self.assertEqual(plugin.settings["playstyle"], "careful")

    def test_deaths_and_kills_nudge_the_shared_mood(self):
        decisions = _Decisions()
        plugin = _plugin(decisions)
        prev = {"map_id": "goldrush", "alive": True, "recent_combat": []}
        tac = {"repeated_death_sector": {"sector": "2:2", "deaths": 2}}
        with patch.object(plugin, "_build_tactical_context", return_value=tac):
            plugin._detect_match_events(prev, {**prev, "alive": False,
                                               "recent_combat": [{"match_time_ms": 1, "event": "died"}]})
        with patch.object(plugin, "_build_tactical_context", return_value={}):
            plugin._detect_match_events(prev, {**prev, "alive": False,
                                               "recent_combat": [{"match_time_ms": 2, "event": "died"}]})
            plugin._detect_match_events(prev, {**prev, "recent_combat": [{"match_time_ms": 3, "event": "killed"}]})
        self.assertEqual(decisions.nudges, [("angry", 2.0), ("pout", 1.0), ("excited", 1.0)])
        self.assertEqual(plugin._mood_why, "got a kill")

    def test_reviewed_chat_request_counts_as_a_vote(self):
        plugin = _plugin()
        plugin.match = {"map_id": "goldrush"}
        plugin.viewer_options = lambda channel: {"BUILD_Tank": "repair tank"}
        self.assertTrue(plugin.record_viewer_intent("chan", "alice", "a1", "BUILD_Tank"))
        self.assertFalse(plugin.record_viewer_intent("chan", "bob", "b1", "PLANT_Bank"))     # not legal now
        self.assertFalse(plugin.record_viewer_intent("chan", "alice", "a2", "BUILD_Tank"))   # one vote per viewer
        self.assertEqual(plugin._active_viewer_hint({"BUILD_Tank": "repair tank"})["votes"], 1)

    def test_decider_and_persona_see_the_mood(self):
        plugin = _plugin(_Decisions(-0.4, 0.5, "a bit down and energetic"))
        plugin._mood_style = "careful"
        plugin.live = None
        seen = {}

        async def fake_decision(cfg, provider, state, questions):
            seen["state"], seen["instructions"] = state, questions[0].instructions
            return {"objective": "stock"}

        with patch.object(plugin_mod, "run_typed_decision", fake_decision):
            asyncio.run(plugin.choose({"map": "Gold Rush"}, {"stock": "x"}, "decider"))
        self.assertEqual(seen["state"]["mood"], {"feeling": "a bit down and energetic", "playstyle": "careful"})
        self.assertIn("state.mood", seen["instructions"])
        plugin.match = {"map": "Gold Rush", "class": "Engineer"}
        with patch.object(plugin_mod.time, "monotonic", return_value=plugin.updated + 1):
            self.assertIn('"your_playstyle": "careful"', plugin.context(None, None))
        plugin.on_settings_changed({"playstyle": "normal"})
        with patch.object(plugin_mod, "run_typed_decision", fake_decision):
            asyncio.run(plugin.choose({"map": "Gold Rush"}, {"stock": "x"}, "decider"))
        self.assertNotIn("mood", seen["state"])


if __name__ == "__main__":
    unittest.main()
