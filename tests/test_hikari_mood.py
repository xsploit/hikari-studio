"""Hikari's one shared mood -> Omni-Bot playstyle. Offline: fake game transport, no ET server, no AI calls."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.game_events import effective_speak, effective_urgency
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


_BASE = {"map_id": "goldrush", "map": "Gold Rush", "game_state": "Playing", "alive": True, "health": 90,
         "class": "Engineer", "team": "Allies", "recent_combat": []}
_RAW_KEYS = {"cause_code", "means", "slot", "victim_slot", "killer_slot", "position", "x", "y", "z", "recent_combat"}


def _obit(ms, means, *, died=True, killer="[BOT]Morgan", victim="Hikari", killer_team="Axis", victim_team="Allies"):
    if not died:
        killer, victim = "Hikari", (victim if victim != "Hikari" else "[BOT]Morgan")
        killer_team, victim_team = "Allies", "Axis"
    return {"match_time_ms": ms, "event": "died" if died else "eliminated an opponent", "cause_code": means,
            "killer": killer, "victim": victim, "killer_team": killer_team, "victim_team": victim_team,
            "self_inflicted": killer == victim, "by_world": killer is None}


def _walk_keys(value):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from _walk_keys(inner)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from _walk_keys(inner)


class CombatFactsPluginTests(unittest.TestCase):
    def setUp(self):
        self.decisions = _Decisions()
        self.plugin = _plugin(self.decisions)
        self.prev = dict(_BASE)

    def feed(self, *items, **curr):
        snap = {**_BASE, "match_time_ms": max([i["match_time_ms"] for i in items] or [0]), **curr,
                "recent_combat": list(items)}
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(self.prev, snap)
        return self.plugin.events[-1] if self.plugin.events else None

    def test_roasted_by_a_flamethrower(self):
        kind, status, kw = self.feed(_obit(1000, 17), alive=False)
        self.assertEqual((kind, status), ("died", "confirmed"))
        detail = kw["detail"]
        self.assertEqual((detail["cause"], detail["killer"], detail["victim"], detail["trigger"]),
                         ("flamethrower", "[BOT]Morgan", "Hikari", "notable_cause"))
        self.assertEqual(detail["bits"]["deaths_by_cause"], {"flamethrower": 1})
        self.assertEqual(kw["urgency"], "high")
        self.assertEqual(kw.get("speak", "maybe"), "maybe")
        self.assertEqual(self.decisions.nudges[-1], ("angry", 3.0))
        self.assertFalse(_RAW_KEYS & set(_walk_keys(kw["detail"])))

    def test_backstab_is_notable_but_not_a_fire_rage(self):
        _, _, kw = self.feed(_obit(1000, 65), alive=False)
        self.assertEqual((kw["detail"]["trigger"], kw["urgency"]), ("notable_cause", "high"))
        self.assertEqual(self.decisions.nudges[-1], ("pout", 1.0))

    def test_artillery_again_is_medium(self):
        _, _, first = self.feed(_obit(1000, 26, killer="[BOT]A"), alive=False)
        self.assertNotIn("trigger", first["detail"])
        self.assertEqual(first["urgency"], "low")
        _, _, again = self.feed(_obit(9000, 26, killer="[BOT]B"), alive=False)
        self.assertEqual((again["detail"]["cause"], again["detail"]["trigger"], again["urgency"]),
                         ("artillery", "repeat_cause", "medium"))

    def test_nemesis_then_revenge(self):
        for i in range(3):
            _, _, kw = self.feed(_obit(1000 + i * 9000, 8), alive=False)
        self.assertEqual((kw["detail"]["trigger"], kw["urgency"]), ("nemesis", "high"))
        self.assertEqual(kw["detail"]["bits"]["nemesis"], "[BOT]Morgan")
        self.assertEqual(self.decisions.nudges[-1], ("angry", 3.0))
        kind, _, kw = self.feed(_obit(40000, 9, died=False, victim="[BOT]Morgan"))
        self.assertEqual((kind, kw["detail"]["trigger"], kw["urgency"]), ("elimination", "revenge_kill", "high"))
        self.assertEqual(self.decisions.nudges[-1], ("smug", 3.0))
        self.assertEqual(self.plugin._mood_why, "got revenge on her nemesis")

    def test_self_kill_and_teamkill(self):
        _, _, kw = self.feed(_obit(1000, 4, killer="Hikari", killer_team="Allies"), alive=False)
        self.assertEqual((kw["detail"]["trigger"], kw["urgency"]), ("self_kill", "high"))
        self.assertEqual(self.decisions.nudges[-1], ("nervous", 2.0))
        _, _, kw = self.feed(_obit(9000, 8, killer="[BOT]Pal", killer_team="Allies"), alive=False)
        self.assertEqual((kw["detail"]["trigger"], kw["urgency"]), ("teamkilled", "high"))

    def test_two_kills_in_one_server_frame_are_a_multi_kill(self):
        kind, _, kw = self.feed(_obit(5000, 4, died=False, victim="[BOT]A"), _obit(5000, 4, died=False, victim="[BOT]B"))
        self.assertEqual(kind, "elimination")
        self.assertEqual((kw["detail"]["trigger"], kw["urgency"]), ("multi_kill", "high"))
        self.assertEqual(kw["detail"]["bits"]["kills"], 2)
        self.assertEqual(len(self.plugin.events), 1)

    def test_most_notable_obituary_of_the_newest_kind_is_narrated(self):
        kind, _, kw = self.feed(_obit(1000, 17, died=False, victim="[BOT]A"), _obit(9000, 8, died=False, victim="[BOT]B"))
        self.assertEqual(kind, "elimination")
        self.assertEqual((kw["detail"]["victim"], kw["detail"]["cause"], kw["detail"]["trigger"]),
                         ("[BOT]A", "flamethrower", "notable_cause"))

    def test_team_switch_is_not_a_combat_death(self):
        self.assertIsNone(self.feed(_obit(1000, 59, killer="Hikari", killer_team="Allies"), alive=False))
        self.assertEqual(self.plugin._tracker().bits()["deaths"], 0)
        self.assertEqual(self.decisions.nudges, [])

    def test_friendly_fire_kill_emits_no_elimination_or_excited_mood(self):
        named_tk = _obit(1000, 4, died=False, victim="[BOT]Pal")
        named_tk["victim_team"] = "Allies"
        unnamed_tk = {**named_tk, "match_time_ms": 2000, "victim": None}
        self.assertIsNone(self.feed(named_tk))
        self.assertIsNone(self.feed(unnamed_tk))
        self.assertEqual(self.plugin._tracker().bits()["kills"], 0)
        self.assertEqual(self.decisions.nudges, [])

    def test_same_frame_kills_with_identical_or_missing_names_both_count(self):
        # Distinct round-scoped seq separates events even when timestamp, slot, and name collide
        k1 = {**_obit(5000, 4, died=False, victim="Clone"), "seq": 10, "victim_slot": 7, "killer_slot": 3}
        k2 = {**_obit(5000, 4, died=False, victim="Clone"), "seq": 11, "victim_slot": 7, "killer_slot": 3}
        kind, _, kw = self.feed(k1, k2)
        self.assertEqual((kind, kw["detail"]["trigger"], kw["detail"]["bits"]["kills"]), ("elimination", "multi_kill", 2))
        # Legacy fallback without seq still separates kills by victim_slot even with missing names
        self.plugin._reset_tactical_state()
        l1 = {"match_time_ms": 6000, "event": "eliminated an opponent", "cause_code": 4, "victim_slot": 9, "killer_slot": 3}
        l2 = {"match_time_ms": 6000, "event": "eliminated an opponent", "cause_code": 4, "victim_slot": 10, "killer_slot": 3}
        kind, _, kw = self.feed(l1, l2)
        self.assertEqual((kind, kw["detail"]["trigger"], kw["detail"]["bits"]["kills"]), ("elimination", "multi_kill", 2))

    def test_class_change_does_not_defer_flamethrower_death_and_multi_kill_beats_ordinary_death(self):
        self.prev = {**_BASE, "class": "Engineer"}
        snap = {**_BASE, "class": "Medic", "alive": False, "match_time_ms": 2000,
                "recent_combat": [_obit(2000, 17)]}
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(self.prev, snap)
        kinds = [k for k, _, _ in self.plugin.events]
        self.assertEqual(kinds, ["class_changed", "died"])
        self.assertEqual(self.plugin.events[-1][2]["urgency"], "high")

        # Two grenade kills (multi_kill, high) followed by an ordinary death (low) keeps the multi_kill cue
        # AND applies mood nudges for every combat event in order (two kills + death).
        self.plugin.events.clear()
        self.decisions.nudges.clear()
        self.plugin._reset_tactical_state()
        self.prev = dict(_BASE)
        k1 = {**_obit(5000, 4, died=False, victim="[BOT]A"), "boot": 100, "seq": 1}
        k2 = {**_obit(5000, 4, died=False, victim="[BOT]B"), "boot": 100, "seq": 2}
        d1 = {**_obit(5200, 8, died=True, killer="[BOT]C"), "boot": 100, "seq": 3}
        kind, _, kw = self.feed(k1, k2, d1, alive=False)
        self.assertEqual((kind, kw["detail"]["trigger"], kw["urgency"]), ("elimination", "multi_kill", "high"))
        self.assertEqual(self.decisions.nudges, [("excited", 1.0), ("excited", 1.0), ("pout", 1.0)])

        # Mid-round Lua reload resets seq to 1 with a new boot id: both seq=1 kills count
        self.plugin.events.clear()
        self.plugin._reset_tactical_state()
        r1 = {**_obit(7000, 8, died=False, victim="[BOT]X"), "boot": 1000, "seq": 1}
        r2 = {**_obit(8000, 8, died=False, victim="[BOT]Y"), "boot": 2000, "seq": 1}
        self.feed(r1)
        _, _, kw2 = self.feed(r1, r2)
        self.assertEqual(kw2["detail"]["bits"]["kills"], 2)

        # Interleaved health samples and kill inside one poll: 15 HP -> kill -> distinct 15 HP (>2s later) = clutch
        self.plugin.events.clear()
        self.plugin._reset_tactical_state()
        self.prev = dict(_BASE)
        kill_mid = {**_obit(11000, 8, died=False, victim="[BOT]Z"), "boot": 3000, "seq": 1}
        snap_interleaved = {
            **_BASE,
            "health": 15, "health_time_ms": 13500, "match_time_ms": 13500,
            "health_samples": [
                {"match_time_ms": 10000, "health": 15, "alive": True},
                {"match_time_ms": 13500, "health": 15, "alive": True},
            ],
            "recent_combat": [kill_mid],
        }
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(self.prev, snap_interleaved)
        kind_c, _, kw_c = self.plugin.events[-1]
        self.assertEqual((kind_c, kw_c["detail"]["trigger"], kw_c["urgency"]),
                         ("elimination", "clutch_survival", "medium"))

        # 7 kills in one frame via combat_events are all tallied
        self.plugin.events.clear()
        self.plugin._reset_tactical_state()
        seven = [{**_obit(9000, 4, died=False, victim=f"[BOT]{i}"), "seq": 10 + i, "victim_slot": 10 + i} for i in range(7)]
        snap7 = {**_BASE, "match_time_ms": 9000, "recent_combat": seven[-6:], "combat_events": seven}
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(self.prev, snap7)
        self.assertEqual(self.plugin.events[-1][2]["detail"]["bits"]["kills"], 7)

    def test_round_seed_and_map_resets_sync_tally_dedupe_and_pending_role(self):
        self.plugin._note_role_request("Medic", viewer=True, controller="decider")
        self.prev = {**_BASE, "round_seed": 111, "round_seconds_left": 200}
        self.feed({**_obit(1000, 8), "seq": 1}, round_seed=111, round_seconds_left=195, alive=False)
        self.assertEqual(self.plugin._tracker().bits()["deaths"], 1)
        # Same-map seed change (no countdown jump) resets tally, dedupe (seq=1 works again!), and _role_note
        prev_r1 = {**_BASE, "round_seed": 111, "round_seconds_left": 195}
        curr_r2 = {**_BASE, "round_seed": 222, "round_seconds_left": 190, "alive": False, "match_time_ms": 1000,
                   "recent_combat": [{**_obit(1000, 8), "seq": 1}]}
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(prev_r1, curr_r2)
        self.assertEqual(self.plugin._tracker().bits()["deaths"], 1)
        self.assertIsNone(self.plugin._role_reason("Medic"))

        # Map change also clears pending viewer role request and marks reset_bits
        self.plugin._note_role_request("Medic", viewer=True, controller="decider")
        self.plugin._detect_match_events(curr_r2, {**_BASE, "map_id": "oasis", "map": "Siwa Oasis", "round_seed": 333})
        self.assertIsNone(self.plugin._role_reason("Medic"))
        self.assertTrue(self.plugin.events[-1][2]["detail"].get("reset_bits"))

    def test_mod_shove_with_named_enemy_killer_is_not_world_death(self):
        _, _, kw = self.feed(_obit(1000, 60, killer="[BOT]Otto", killer_team="Axis"), alive=False)
        self.assertEqual(kw["detail"]["cause"], "shoved off a ledge")
        self.assertNotIn("trigger", kw["detail"])
        self.assertEqual(kw["detail"]["bits"]["killed_by"], {"[BOT]Otto": 1})

    def test_quiet_beat_sets_cadence_sec_to_configured_interval(self):
        queued = []
        plugin = _plugin()
        plugin.studio.enqueue_commentary = lambda evt: queued.append(evt) or True
        plugin.studio.commentary_status = lambda: {"phase": "idle", "pending": False, "lastAt": 0.0}
        plugin.enabled = True
        plugin.live = True
        plugin._operator_narrator = "on"
        plugin.settings.update(entertainEnabled=True, entertainQuietBeatSec=95, entertainMinIntervalSec=38)
        plugin.match = dict(_BASE)
        plugin.updated = 500.0
        plugin._last_entertain_emit = 0.0
        plugin._quiet_anchor = 0.0
        self.assertTrue(plugin._maybe_quiet_beat(now=500.0))
        self.assertEqual(queued[0]["kind"], "quiet_beat")
        self.assertEqual(queued[0]["cadence_sec"], 95)

    def test_legacy_entries_without_names_still_narrate_plainly(self):
        kind, _, kw = self.feed({"match_time_ms": 1000, "event": "died", "cause_code": 8}, alive=False)
        self.assertEqual(kind, "died")
        self.assertEqual(kw["detail"]["cause"], "MP40")
        self.assertNotIn("killer", kw["detail"])
        self.assertEqual(kw["urgency"], "low")

    def test_map_change_resets_the_tally(self):
        for i in range(2):
            self.feed(_obit(1000 + i * 9000, 8), alive=False)
        self.plugin._detect_match_events(self.prev, {**_BASE, "map_id": "oasis"})
        self.prev = {**_BASE, "map_id": "oasis"}
        _, _, kw = self.feed(_obit(500, 8), map_id="oasis", alive=False)
        self.assertEqual(kw["detail"]["bits"]["deaths"], 1)
        self.assertNotIn("trigger", kw["detail"])

    def test_round_reset_resets_the_tally(self):
        self.plugin._tracker().record(plugin_mod.Obituary(victim_is_player=True))
        self.plugin._reset_tactical_state()
        self.assertEqual(self.plugin._tracker().bits()["deaths"], 0)

    def test_clutch_survival_from_real_health_samples(self):
        self.assertIsNone(self.feed(health=12, match_time_ms=10000))
        kind, _, kw = self.feed(health=75, match_time_ms=15000)
        self.assertEqual((kind, kw["detail"]["trigger"], kw["urgency"]), ("survived", "clutch_survival", "medium"))
        self.assertEqual(len(self.plugin.events), 1)

    def test_role_bookkeeping_is_silent_unless_notable(self):
        self.prev = {**_BASE, "class": "Engineer"}
        self.feed(**{"class": "Medic"})
        kind, _, kw = self.plugin.events[-1]
        self.assertEqual((kind, kw["speak"]), ("class_changed", "silent"))
        self.plugin._note_role_request("Medic", viewer=True, controller="decider")
        self.feed(latched_role="Medic")
        kind, _, kw = self.plugin.events[-1]
        self.assertEqual((kind, kw["speak"], kw["detail"]["reason"]), ("role_latched", "maybe", "viewers asked for it"))
        self.feed(**{"class": "Medic"})
        kind, _, kw = self.plugin.events[-1]
        self.assertEqual((kind, kw["speak"]), ("class_changed", "maybe"))
        self.feed(**{"class": "Medic"})                  # the request was used up by that switch
        self.prev = {**_BASE, "class": "Medic"}
        self.feed(**{"class": "Engineer"})
        self.assertEqual(self.plugin.events[-1][2]["speak"], "silent")

    def test_mood_driven_role_switch_is_notable(self):
        self.plugin._mood_style = "careful"
        self.assertEqual(self.plugin._note_role_request("FieldOps", viewer=False, controller="decider"),
                         "her mood has her playing careful")
        self.prev = {**_BASE, "class": "Engineer"}
        self.feed(**{"class": "Field Ops"})
        self.assertEqual(self.plugin.events[-1][2]["speak"], "maybe")
        self.plugin.on_settings_changed({"playstyle": "careful"})       # pinned style: not her mood any more
        self.assertIsNone(self.plugin._note_role_request("Medic", viewer=False, controller="decider"))
        self.plugin.on_settings_changed({"playstyle": "auto"})
        self.plugin._mood_style = "normal"
        self.assertIsNone(self.plugin._note_role_request("Medic", viewer=False, controller="decider"))

    def test_decider_role_queue_lanes(self):
        plugin = self.plugin

        class _Game(_FakeGame):
            def snapshot(self):
                return {**_BASE, "steering_ready": True, "options": {"ROLE_Medic": "Medic"}}

            def apply_with_ack(self, goal, map_id):
                return game_mod.GameActionResult(goal=goal, accepted=True, nonce="n")

        plugin.game = _Game()
        plugin.enabled = True
        plugin.settings["controller"] = "decider"

        async def pick(*_a, **_k):
            return "ROLE_Medic"

        with patch.object(plugin, "choose", pick):
            asyncio.run(plugin._run_decision(dict(_BASE), {"ROLE_Medic": "Medic"}, "decider", ("k",), None))
            kind, _, kw = plugin.events[-1]
            self.assertEqual((kind, kw["speak"]), ("role_queued", "silent"))
            hint = {"suggested_objective": "ROLE_Medic", "label": "Medic", "votes": 2}
            asyncio.run(plugin._run_decision(dict(_BASE), {"ROLE_Medic": "Medic"}, "decider", ("k",), hint))
            kind, _, kw = plugin.events[-1]
            self.assertEqual((kind, kw["speak"], kw["detail"]["reason"]), ("role_queued", "maybe", "viewers asked for it"))


class CombatEventContractTests(unittest.TestCase):
    """The real _emit_entertain_event: events are built with core.game_events and stay public-safe."""

    def setUp(self):
        self.queued = []
        self.plugin = _plugin()
        del self.plugin._emit_entertain_event                     # use the real method
        self.plugin.studio.enqueue_commentary = lambda event: self.queued.append(event) or True
        self.plugin.enabled = True
        self.plugin.live = True
        self.plugin.settings.update(entertainEnabled=True, commentaryFishModel="s1")
        self.plugin._operator_narrator = "on"

    def test_died_event_uses_the_contract_and_hides_engine_data(self):
        snap = {**_BASE, "alive": False, "health": 0, "position": [1.0, 2.0, 3.0], "match_time_ms": 1000,
                "recent_combat": [_obit(1000, 17)]}
        self.plugin.match = snap
        with patch.object(self.plugin, "_build_tactical_context", return_value={}):
            self.plugin._detect_match_events(dict(_BASE), snap)
        (event,) = self.queued
        self.assertEqual((event["kind"], event["source"], event["speak"], event["urgency"]),
                         ("died", "etlegacy", "maybe", "high"))
        self.assertEqual(event["priority"], plugin_mod._EVENT_PRIORITY["died"])
        self.assertEqual(effective_urgency(event), "high")
        facts = event["facts"]
        self.assertEqual((facts["cause"], facts["killer"], facts["trigger"]), ("flamethrower", "[BOT]Morgan", "notable_cause"))
        self.assertFalse(_RAW_KEYS & set(_walk_keys(facts)), facts)
        self.assertNotIn("17", json.dumps(facts))                  # no MOD number anywhere in the facts
        self.assertNotIn('"position"', event["public_context"])
        for key in ("status", "expires_at", "audience_check", "state_check", "time_sensitive"):
            self.assertIn(key, event)

    def test_silent_role_record_is_queued_but_is_not_a_spoken_cue(self):
        self.plugin._last_entertain_emit = 5.0
        self.plugin._detect_match_events({**_BASE, "class": "Engineer"}, {**_BASE, "class": "Medic"})
        (event,) = self.queued
        self.assertEqual((event["kind"], effective_speak(event)), ("class_changed", "silent"))
        self.assertEqual(self.plugin._last_entertain_emit, 5.0)

    def test_sanitized_public_facts_still_drop_raw_state(self):
        facts = plugin_mod._sanitized_public_facts({**_BASE, "position": [1, 2, 3], "recent_combat": [_obit(1, 17)]},
                                                   True, "chan")
        self.assertFalse(_RAW_KEYS & set(facts))


if __name__ == "__main__":
    unittest.main()
