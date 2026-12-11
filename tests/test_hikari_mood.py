"""Hikari's mood -> Omni-Bot playstyle. Offline: fake game transport, no ET server, no AI calls."""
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
from modules.game_mood import HOLD_SEC, GameMood, read_mood
from plugins import etlegacy_game as plugin_mod

GM = ROOT / "scripts" / "streaming" / "omnibot" / "adapters" / "et" / "scripts" / "hikari_game_plugin.gm"


class ReadMoodTests(unittest.TestCase):
    def test_repeated_deaths_in_one_spot_are_frustrating(self):
        native = {"recent_deaths_90s": 2, "repeated_death_sector": {"sector": "3:4", "deaths": 2}}
        self.assertEqual(read_mood(native), ("frustrated", "died 2 times in the same spot"))
        approx = {"recent_deaths_90s": 3, "approximate_death_sector": {"sector": "1:1", "deaths": 3}}
        self.assertEqual(read_mood(approx)[0], "frustrated")
        objective = {"repeated_death_objectives": [{"objective": "BUILD_Tank", "label": "repair tank", "deaths": 2}]}
        self.assertEqual(read_mood(objective), ("frustrated", "died 2 times going for repair tank"))

    def test_scattered_deaths_rattle_and_a_clean_streak_is_confident(self):
        self.assertEqual(read_mood({"recent_deaths_90s": 3})[0], "rattled")
        self.assertEqual(read_mood({"recent_eliminations_90s": 3})[0], "confident")
        # a streak that includes a death is not confidence
        self.assertEqual(read_mood({"recent_eliminations_90s": 4, "recent_deaths_90s": 1})[0], "focused")

    def test_quiet_or_missing_data_is_focused(self):
        self.assertEqual(read_mood({})[0], "focused")
        self.assertEqual(read_mood(None)[0], "focused")
        self.assertEqual(read_mood({"recent_deaths_90s": 2})[0], "focused")
        self.assertEqual(read_mood({"repeated_death_sector": {"deaths": 1}})[0], "focused")


class GameMoodTests(unittest.TestCase):
    def test_stronger_mood_takes_over_at_once_and_weaker_waits(self):
        mood = GameMood()
        self.assertTrue(mood.update({"recent_eliminations_90s": 3}, now=100.0))
        self.assertEqual((mood.mood, mood.style), ("confident", "aggressive"))
        # frustration outranks confidence: immediate
        self.assertTrue(mood.update({"repeated_death_sector": {"deaths": 2}}, now=101.0))
        self.assertEqual((mood.mood, mood.style), ("frustrated", "careful"))
        # calming down has to wait out the hold
        self.assertFalse(mood.update({}, now=101.0 + HOLD_SEC - 1))
        self.assertEqual(mood.mood, "frustrated")
        self.assertTrue(mood.update({}, now=101.0 + HOLD_SEC))
        self.assertEqual((mood.mood, mood.style), ("focused", "normal"))

    def test_same_mood_refreshes_reason_only(self):
        mood = GameMood()
        mood.update({"repeated_death_sector": {"deaths": 2}}, now=0.0)
        self.assertFalse(mood.update({"repeated_death_sector": {"deaths": 3}}, now=1.0))
        self.assertEqual(mood.public(), {"mood": "frustrated", "playstyle": "careful",
                                         "why": "died 3 times in the same spot"})
        mood.reset()
        self.assertEqual(mood.public()["mood"], "focused")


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


def _bare_plugin():
    plugin = plugin_mod.EtLegacyGamePlugin()
    plugin.studio = SimpleNamespace(ai=SimpleNamespace(cfg={}), config=SimpleNamespace(data={"ai": {}}))
    plugin.live = None
    plugin.results = None
    plugin.match = {}
    plugin._test_override_until = None
    plugin._viewer_votes = plugin_mod.ViewerVotes()
    return plugin


def _plugin(tactical: dict):
    plugin = _bare_plugin()
    plugin.mood = GameMood()
    plugin._style_sent_at = float("-inf")
    plugin.game = _FakeGame()
    plugin.updated = 1000.0
    plugin.events = []
    plugin._emit_entertain_event = lambda kind, status, match, **kw: plugin.events.append((kind, status, kw))
    plugin._build_tactical_context = lambda snap, pool, now: tactical
    return plugin


class PluginMoodTests(unittest.TestCase):
    def test_frustration_switches_to_careful_and_speaks_once(self):
        plugin = _plugin({"repeated_death_sector": {"sector": "2:2", "deaths": 2}})
        asyncio.run(plugin._update_mood({"playstyle": "normal"}))
        self.assertEqual(plugin.game.styles, ["careful"])
        self.assertEqual(len(plugin.events), 1)
        kind, status, kw = plugin.events[0]
        self.assertEqual((kind, status), ("mood_changed", "confirmed"))
        self.assertEqual(kw["detail"]["mood"]["mood"], "frustrated")
        # the bot confirmed careful: nothing new to send or say
        plugin.updated += 30
        asyncio.run(plugin._update_mood({"playstyle": "careful"}))
        self.assertEqual(plugin.game.styles, ["careful"])
        self.assertEqual(len(plugin.events), 1)

    def test_resync_after_server_restart_is_throttled(self):
        plugin = _plugin({})
        asyncio.run(plugin._update_mood({}))              # old GM / fresh server: no style reported
        plugin.updated += 5
        asyncio.run(plugin._update_mood({}))
        plugin.updated += 5
        asyncio.run(plugin._update_mood({"playstyle": "aggressive"}))
        self.assertEqual(plugin.game.styles, ["normal", "normal"])
        self.assertEqual(plugin.events, [])

    def test_fixed_playstyle_pins_the_bot_and_skips_mood(self):
        plugin = _plugin({"repeated_death_sector": {"deaths": 3}})
        plugin.on_settings_changed({"playstyle": "aggressive"})
        asyncio.run(plugin._update_mood({"playstyle": "normal"}))
        self.assertEqual(plugin.game.styles, ["aggressive"])
        self.assertEqual(plugin.events, [])
        self.assertEqual(plugin.mood.mood, "focused")

    def test_playstyle_setting_is_validated(self):
        plugin = _bare_plugin()
        self.assertEqual(plugin.settings["playstyle"], "auto")
        plugin.on_settings_changed({"playstyle": "careful"})
        self.assertEqual(plugin.settings["playstyle"], "careful")
        plugin.on_settings_changed({"playstyle": "kamikaze"})
        self.assertEqual(plugin.settings["playstyle"], "careful")

    def test_decider_and_persona_see_the_mood_only_in_auto(self):
        plugin = _plugin({})
        plugin.mood.update({"recent_deaths_90s": 3}, now=0.0)
        seen = {}

        async def fake_decision(cfg, provider, state, questions):
            seen["state"], seen["instructions"] = state, questions[0].instructions
            return {"objective": "stock"}

        with patch.object(plugin_mod, "run_typed_decision", fake_decision):
            asyncio.run(plugin.choose({"map": "Gold Rush"}, {"stock": "x"}, "decider"))
        self.assertEqual(seen["state"]["mood"]["mood"], "rattled")
        self.assertIn("state.mood", seen["instructions"])

        plugin.match = {"map": "Gold Rush", "class": "Engineer"}
        with patch.object(plugin_mod.time, "monotonic", return_value=plugin.updated + 1):
            self.assertIn('"your_mood": {"mood": "rattled"', plugin.context(None, None))
            plugin.on_settings_changed({"playstyle": "normal"})
            self.assertNotIn("your_mood", plugin.context(None, None))
        with patch.object(plugin_mod, "run_typed_decision", fake_decision):
            asyncio.run(plugin.choose({"map": "Gold Rush"}, {"stock": "x"}, "decider"))
        self.assertNotIn("mood", seen["state"])


if __name__ == "__main__":
    unittest.main()
