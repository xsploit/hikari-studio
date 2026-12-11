"""Tests for ET: Legacy voice chats, announcer lines, Medic/Ammo callouts, and refusal facts.

Offline: fake transports, fake decider, and a loopback stub for the production server.build_app
commentary queue. No ET server, no OBS, no Twitch, no paid model calls.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

import server  # noqa: E402
from core.config import ConfigStore  # noqa: E402
from core.game_events import effective_speak, effective_urgency  # noqa: E402
from modules import etlegacy_game as game_mod  # noqa: E402
from modules.ai_companion import AICompanion  # noqa: E402
from modules.decision_engine import Decision  # noqa: E402
from modules.et_voice import (  # noqa: E402
    CALLOUT_AMMO, CALLOUT_COOLDOWN_SEC, CALLOUT_MEDIC, VoiceGate,
    classify_announce, classify_voice, describe_voice, eligible_callouts, refusal_reason,
)
from modules.lipsync import LiveLipSyncEngine  # noqa: E402
from modules.match_context import match_state  # noqa: E402
from plugins import etlegacy_game as plugin_mod  # noqa: E402

LUA = ROOT / "scripts" / "streaming" / "match_telemetry.lua"
GM = ROOT / "scripts" / "streaming" / "omnibot" / "adapters" / "et" / "scripts" / "hikari_game_plugin.gm"
POSITION = (
    "player_position time={t} slot=3 x=1.0 y=2.0 z=3.0 health=45 class=2 latch=2 "
    "round_left=300 team=2 map=fueldump weapon=8 reserve=12 clip=15"
)
_BASE = {
    "map_id": "fueldump", "map": "Fuel Dump", "game_state": "Playing",
    "alive": True, "health": 80, "class": "Engineer", "team": "Allies",
    "recent_combat": [], "options": {"BUILD_Bridge": "build tank bridge"},
    "steering_ready": True,
}
_RAW_TOKENS = (
    "already_built", "already_destroyed", "goal_unavailable", "dead_or_limbo",
    "detour_episode_used", "role_cooldown", "callout_cooldown", "needs_engineer",
    "BUILD_Bridge", "CALLOUT_Medic", "CALLOUT_Ammo", "ROLE_Medic", "DETOUR_",
)


def _state(*lines: tuple[int, str], map_name: str = "fueldump") -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "etconsole.log"
        log.write_text("".join(f"{t} HIKARI_EVENT {body}\n" for t, body in lines), encoding="ascii")
        return match_state(log, map_name=map_name)


def _plugin_with_queue():
    queued: list[dict] = []
    plugin = plugin_mod.EtLegacyGamePlugin()
    studio = SimpleNamespace(
        ai=SimpleNamespace(cfg={}),
        config=SimpleNamespace(data={"ai": {}}),
        decisions=SimpleNamespace(
            get_mood_state=lambda: {"valence": 0.0, "arousal": 0.0, "label": "calm, at baseline"},
            nudge_mood=lambda *_a: None,
        ),
        enqueue_commentary=lambda event: queued.append(event) or True,
    )
    plugin.register(SimpleNamespace(register=lambda *a: None), studio)
    plugin.enabled = True
    plugin.live = True
    plugin.updated = time.monotonic()
    plugin.settings.update(entertainEnabled=True, commentaryFishModel="s1", controller="decider")
    plugin._operator_narrator = "on"
    return plugin, queued


class VoiceAndAnnounceParsingTests(unittest.TestCase):
    def test_parses_voice_and_announce_with_hostile_names_and_encoding(self):
        st = _state(
            (1000, POSITION.format(t=1000)),
            (1200, "voice slot=5 team=2 self=0 scope=team macro=Medic "
                   "speaker=%5EBOT%5D%20Bad%3D1%25^1X text=help%20at%20tank%3D1%07"),
            (1300, "voice slot=6 team=1 self=0 scope=global macro=GreatShot "
                   "speaker=^1Red^7Baron text="),
            (1400, "announce kind=objective text=Axis%20have%20stolen%20the%20^3gold%3D1%25!"),
            (1500, "announce kind=exit text=Timelimit%20hit."),
        )
        self.assertEqual(len(st["recent_voice"]), 2)
        v1, v2 = st["recent_voice"]
        self.assertEqual(v1["scope"], "team")
        self.assertEqual(v1["macro"], "Medic")
        self.assertEqual(v1["team"], "Allies")
        self.assertFalse(v1["self"])
        # "^B" is stripped as an ET color code after decoding %5EBOT -> ^BOT -> OT, spaces/=/% decoded cleanly.
        self.assertNotIn("%20", v1["speaker"])
        self.assertNotIn("^1", v1["speaker"])
        self.assertIn("Bad=1%X", v1["speaker"])
        self.assertEqual(v1["text"], "help at tank=1")
        self.assertEqual((v2["speaker"], v2["team"], v2["scope"]), ("RedBaron", "Axis", "global"))
        self.assertNotIn("text", v2)

        self.assertEqual(len(st["recent_announces"]), 2)
        a1, a2 = st["recent_announces"]
        self.assertEqual(a1, {"kind": "objective", "text": "Axis have stolen the gold=1%!", "match_time_ms": 1400})
        self.assertEqual(a2, {"kind": "exit", "text": "Timelimit hit.", "match_time_ms": 1500})

    def test_malformed_lines_are_ignored_and_legacy_logs_stay_unchanged(self):
        legacy = _state((1000, POSITION.format(t=1000)))
        self.assertNotIn("recent_voice", legacy)
        self.assertNotIn("recent_announces", legacy)

        bad = _state(
            (1000, POSITION.format(t=1000)),
            (1100, "voice slot=5 team=2 self=0 scope=bogus macro=Medic speaker=Bot text="),
            (1200, "voice slot=5 team=2 self=0 scope=team macro= speaker=Bot text="),
            (1300, "voice slot=5 team=2 self=0 scope=team macro=Medic speaker=%20%20 text="),
            (1400, "announce kind=chat text=spoofed"),
            (1500, "announce kind=objective text=%20"),
        )
        self.assertNotIn("recent_voice", bad)
        self.assertNotIn("recent_announces", bad)
        self.assertEqual(bad["health"], 45)

    def test_match_init_clears_previous_voice_and_announces(self):
        st = _state(
            (500, "announce kind=objective text=Old%20map%20line"),
            (600, "voice slot=5 team=2 self=0 scope=global macro=Hi speaker=OldBot text="),
            (900, "match_init time=900 map=fueldump"),
            (1000, POSITION.format(t=1000)),
        )
        self.assertNotIn("recent_voice", st)
        self.assertNotIn("recent_announces", st)


class SpeechMappingTests(unittest.TestCase):
    def test_announcer_maybe_vs_always_for_hikari_or_her_objective(self):
        # General objective announcement -> maybe
        general = classify_announce(
            {"kind": "objective", "text": "Axis have stolen the gold!"},
            current_objective="repair the tank",
        )
        self.assertIsNotNone(general)
        self.assertEqual((general.speaker, general.reply, general.urgency), ("Announcer", "maybe", "medium"))

        # Directly hits her active objective -> always
        bridge = classify_announce(
            {"kind": "objective", "text": "The bridge has been constructed!"},
            current_objective="build tank bridge",
        )
        self.assertEqual((bridge.speaker, bridge.reply, bridge.urgency), ("Announcer", "always", "high"))

        # Directly names Hikari -> always
        named = classify_announce(
            {"kind": "objective", "text": "Hikari has planted the dynamite!"},
            current_objective="escort the tank",
        )
        self.assertEqual((named.reply, named.urgency), ("always", "high"))

        # Compound objective guard: 'clear first tank barrier' should NOT falsely match generic tank news
        not_barrier = classify_announce(
            {"kind": "objective", "text": "The Tank has been damaged!"},
            current_objective="clear the first tank barrier",
        )
        self.assertEqual(not_barrier.reply, "maybe")
        is_barrier = classify_announce(
            {"kind": "objective", "text": "Tank Barrier #1 has been destroyed!"},
            current_objective="clear the first tank barrier",
        )
        self.assertEqual(is_barrier.reply, "always")

        # Map exit announcement -> maybe, allowed in Intermission
        ended = classify_announce({"kind": "exit", "text": "Timelimit hit."})
        self.assertEqual(ended.reply, "maybe")
        self.assertTrue(ended.allow_intermission)

    def test_voice_mapping_chatter_vs_fillable_need_vs_enemy_team(self):
        # Generic bot chatter -> reply "never"
        for macro in ("Affirmative", "Thanks", "Hi"):
            intent = classify_voice(
                {"scope": "team", "macro": macro, "speaker": "[BOT]Al", "team": "Allies", "self": False},
                player_team="Allies", player_class="Medic",
            )
            self.assertIsNotNone(intent, macro)
            self.assertEqual(intent.reply, "never", macro)
            self.assertEqual(intent.text, describe_voice(macro).text)

        # Teammate needs medic while Hikari plays Medic -> "maybe"
        need_med = classify_voice(
            {"scope": "team", "macro": "Medic", "speaker": "[BOT]Pat", "team": "Allies", "self": False},
            player_team="Allies", player_class="Medic",
        )
        self.assertEqual((need_med.speaker, need_med.text, need_med.reply), ("[BOT]Pat", "Need a Medic!", "maybe"))

        # Same call while Hikari plays Engineer -> context only ("never")
        wrong_class = classify_voice(
            {"scope": "team", "macro": "Medic", "speaker": "[BOT]Pat", "team": "Allies", "self": False},
            player_team="Allies", player_class="Engineer",
        )
        self.assertEqual(wrong_class.reply, "never")

        # Teammate needs ammo while Hikari plays Field Ops -> "maybe"
        need_ammo = classify_voice(
            {"scope": "team", "macro": "NeedAmmo", "speaker": "[BOT]Pat", "team": "Allies", "self": False},
            player_team="Allies", player_class="Field Ops",
        )
        self.assertEqual((need_ammo.text, need_ammo.reply), ("I need ammo!", "maybe"))

        # Enemy team voice -> ignored completely
        enemy_team = classify_voice(
            {"scope": "team", "macro": "Medic", "speaker": "[BOT]Otto", "team": "Axis", "self": False},
            player_team="Allies", player_class="Medic",
        )
        self.assertIsNone(enemy_team)

        # Hikari's own voice -> ignored by incoming listener
        own = classify_voice(
            {"scope": "team", "macro": "Medic", "speaker": "Hikari", "team": "Allies", "self": True},
            player_team="Allies", player_class="Engineer",
        )
        self.assertIsNone(own)

    def test_plugin_emits_contract_speech_events_with_expires_at(self):
        plugin, queued = _plugin_with_queue()
        plugin._last_entertain_emit = 10.0
        prev = {**_BASE, "class": "Medic", "current_goal": "BUILD_Bridge"}
        plugin._detect_match_events({}, prev)  # seed initial snapshot

        curr = {
            **prev,
            "recent_announces": [
                {"kind": "objective", "text": "The bridge has been constructed!", "match_time_ms": 2000},
            ],
            "recent_voice": [
                {"scope": "team", "macro": "Thanks", "speaker": "[BOT]Al", "team": "Allies", "self": False, "match_time_ms": 2100},
                {"scope": "team", "macro": "Medic", "speaker": "[BOT]Pat", "team": "Allies", "self": False, "match_time_ms": 2200},
            ],
        }
        plugin.match = curr
        plugin._detect_match_events(prev, curr)

        self.assertEqual(len(queued), 3)
        ann, chat, med = queued
        self.assertEqual((ann["kind"], ann["source"]), ("speech", "etlegacy"))
        self.assertEqual(ann["facts"], {"speaker": "Announcer", "text": "The bridge has been constructed!", "reply": "always"})
        self.assertEqual(effective_speak(ann), "always")
        self.assertEqual(effective_urgency(ann), "high")
        self.assertGreater(ann["expires_at"], time.monotonic())

        self.assertEqual(chat["facts"], {"speaker": "[BOT]Al", "text": "Thanks!", "reply": "never"})
        self.assertEqual(effective_speak(chat), "silent")
        self.assertEqual(chat["priority"], 0)
        self.assertGreater(chat["expires_at"], time.monotonic())

        self.assertEqual(med["facts"], {"speaker": "[BOT]Pat", "text": "Need a Medic!", "reply": "maybe"})
        self.assertEqual(effective_speak(med), "maybe")
        self.assertGreater(med["expires_at"], time.monotonic())


class VoiceGateRateLimitTests(unittest.TestCase):
    def test_dedupe_cross_speaker_spam_and_announcer_isolation(self):
        gate = VoiceGate(
            dedupe_window_sec=12.0,
            cross_speaker_dedupe_sec=6.0,
            per_speaker_sec=5.0,
            voice_window_sec=30.0,
            voice_max_per_window=3,
            voice_reply_cooldown_sec=15.0,
        )
        m1 = classify_voice({"scope": "team", "macro": "Medic", "speaker": "Bot1", "team": "Allies", "self": False},
                            player_team="Allies", player_class="Medic")
        m2 = classify_voice({"scope": "team", "macro": "Medic", "speaker": "Bot2", "team": "Allies", "self": False},
                            player_team="Allies", player_class="Medic")
        self.assertTrue(gate.allow(m1, 100.0))
        self.assertFalse(gate.allow(m1, 102.0))   # exact duplicate
        self.assertFalse(gate.allow(m2, 103.0))   # cross-speaker duplicate burst

        # Same speaker spamming different lines is stopped by per-speaker cooldown
        hi1 = classify_voice({"scope": "global", "macro": "Hi", "speaker": "Bot1", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        self.assertFalse(gate.allow(hi1, 104.0))

        # Different speakers filling the global voice window
        hi2 = classify_voice({"scope": "global", "macro": "Hi", "speaker": "Bot2", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        thx = classify_voice({"scope": "global", "macro": "Thanks", "speaker": "Bot3", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        bye = classify_voice({"scope": "global", "macro": "Bye", "speaker": "Bot4", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        self.assertTrue(gate.allow(hi2, 106.0))
        self.assertTrue(gate.allow(thx, 107.0))
        self.assertFalse(gate.allow(bye, 108.0))  # global window of 3 is full

        # Announcer objective line MUST still get through during a voice spam storm
        ann = classify_announce({"kind": "objective", "text": "Axis have stolen the gold!"})
        self.assertTrue(gate.allow(ann, 108.5))
        self.assertFalse(gate.allow(ann, 110.0))  # duplicate announce still deduped

        # After window expires, voice flows again
        self.assertTrue(gate.allow(bye, 131.0))

        # Reply-eligible voice cooldown blocks rapid consecutive teammate needs, then allows after cooldown
        need_eng = classify_voice({"scope": "team", "macro": "NeedEngineer", "speaker": "Bot5", "team": "Allies", "self": False},
                                  player_team="Allies", player_class="Engineer")
        self.assertFalse(gate.allow(need_eng, 110.0))  # window full + reply cooldown
        gate.reset()
        self.assertTrue(gate.allow(m1, 200.0))
        self.assertFalse(gate.allow(need_eng, 210.0))  # within 15s voice_reply_cooldown_sec
        self.assertTrue(gate.allow(need_eng, 216.0))   # past cooldown


class CalloutEligibilityAndChannelTests(unittest.TestCase):
    def test_callouts_offered_only_when_sensible_and_respect_cooldown(self):
        low_hp = {"alive": True, "game_state": "Playing", "class": "Engineer", "health": 40, "ammo_reserve": 90}
        self.assertEqual(eligible_callouts(low_hp, 100.0, {}), {CALLOUT_MEDIC: "call for medic"})

        # Suppressed when healthy, dead, Medic, nearby medic, or no allied medic
        self.assertEqual(eligible_callouts({**low_hp, "health": 80}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_hp, "alive": False}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_hp, "class": "Medic"}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_hp, "nearby_medic": True}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_hp, "allied_medics": 0}, 100.0, {}), {})
        # Cooldown blocks repeat until CALLOUT_COOLDOWN_SEC passes
        self.assertEqual(eligible_callouts(low_hp, 100.0 + CALLOUT_COOLDOWN_SEC - 1, {CALLOUT_MEDIC: 100.0}), {})
        self.assertEqual(eligible_callouts(low_hp, 100.0 + CALLOUT_COOLDOWN_SEC, {CALLOUT_MEDIC: 100.0}),
                         {CALLOUT_MEDIC: "call for medic"})

        # Low reserve ammo (normal firearm & heavy weapon)
        low_ammo = {"alive": True, "game_state": "Playing", "class": "Soldier", "health": 100,
                    "held_item": "MP40", "ammo_reserve": 10}
        self.assertEqual(eligible_callouts(low_ammo, 100.0, {}), {CALLOUT_AMMO: "call for ammo"})
        self.assertEqual(eligible_callouts({**low_ammo, "ammo_reserve": 60}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_ammo, "class": "Field Ops"}, 100.0, {}), {})
        self.assertEqual(eligible_callouts({**low_ammo, "allied_fieldops": 0}, 100.0, {}), {})
        # Heavy weapon uses tighter threshold (<= 1)
        panzer_ok = {**low_ammo, "held_item": "Panzerfaust", "ammo_reserve": 3}
        panzer_low = {**low_ammo, "held_item": "Panzerfaust", "ammo_reserve": 1}
        self.assertEqual(eligible_callouts(panzer_ok, 100.0, {}), {})
        self.assertEqual(eligible_callouts(panzer_low, 100.0, {}), {CALLOUT_AMMO: "call for ammo"})

    def test_callout_reaches_adapter_channel_sets_cooldown_and_emits_low_urgency_event(self):
        class _AdapterTransport(game_mod.EtLegacyGame):
            def __init__(self, snap_data: dict) -> None:
                super().__init__(Path(tempfile.gettempdir()) / "unused-hikari-voice.log", 1)
                self.sent: list[str] = []
                self.snap_data = snap_data
                self._tail = ""

            def roster_info(self):
                return 12, {"Hikari"}, "fueldump"

            def rcon(self, command: str) -> None:
                self.sent.append(command)
                parts = command.split()
                if len(parts) >= 4 and parts[0] == "bot" and parts[1] == "hikari_choose":
                    goal, nonce = parts[2], parts[3]
                    self._tail = f"HIKARI_GAME_ACCEPTED {nonce} {goal}\n"

            def tail(self) -> str:
                return self._tail

            def snapshot(self) -> dict:
                return dict(self.snap_data)

        snap = {
            **_BASE, "health": 35, "ammo_reserve": 90,
            "allied_medics": 2, "nearby_medic": False, "allied_fieldops": 1,
        }
        plugin, queued = _plugin_with_queue()
        transport = _AdapterTransport(snap)
        plugin.game = transport
        plugin.selected = "BUILD_Bridge"

        # 1) Decision eligibility offers CALLOUT_Medic alongside objectives
        ok, key, candidates, _tac = plugin._should_evaluate_decision(snap, snap["options"], "decider", None, 1000.0)
        self.assertTrue(ok)
        self.assertIn(CALLOUT_MEDIC, candidates)
        self.assertNotIn(CALLOUT_AMMO, candidates)

        # 2) Choosing CALLOUT_Medic sends `bot hikari_choose CALLOUT_Medic <nonce> fueldump`
        async def pick_medic(*_a, **_k):
            return CALLOUT_MEDIC

        with patch.object(plugin, "choose", pick_medic):
            asyncio.run(plugin._run_decision(snap, candidates, "decider", key, None))

        self.assertTrue(any(cmd.startswith("bot hikari_choose CALLOUT_Medic req") and cmd.endswith(" fueldump")
                            for cmd in transport.sent), transport.sent)
        self.assertEqual(plugin.selected, "BUILD_Bridge")  # one-shot callout does not clobber selected objective

        # 3) Low-urgency callout event emitted with expires_at and no raw internal codes
        (evt,) = queued
        self.assertEqual((evt["kind"], evt["source"], evt["speak"], evt["urgency"]),
                         ("callout", "etlegacy", "maybe", "low"))
        self.assertEqual(evt["facts"]["callout"], "medic")
        self.assertEqual(evt["facts"]["action"], "call for medic")
        self.assertGreater(evt["expires_at"], time.monotonic())
        blob = json.dumps(evt["facts"])
        for raw in _RAW_TOKENS:
            self.assertNotIn(raw, blob)

        # 4) Cooldown immediately withholds CALLOUT_Medic on next evaluation
        _, _, next_candidates, _ = plugin._should_evaluate_decision(
            snap, snap["options"], "decider", None, time.monotonic() + 1.0,
        )
        self.assertNotIn(CALLOUT_MEDIC, next_candidates)

    def test_callout_makes_shortlist_and_choose_instruction_mentions_it(self):
        many_opts = {
            "BUILD_Tank": "repair tank", "ESCORT_tank": "escort tank",
            "PLANT_Tank_Barrier_1": "clear barrier 1", "PLANT_Tank_Barrier_2": "clear barrier 2",
            "BUILD_Command_Post": "build command post", "ROLE_Medic": "switch to medic",
            "ROLE_Soldier": "switch to soldier", CALLOUT_AMMO: "call for ammo",
        }
        shortlist = plugin_mod.select_decision_candidates(many_opts, _BASE, max_candidates=6)
        self.assertIn(CALLOUT_AMMO, shortlist)

        plugin, _ = _plugin_with_queue()
        seen = {}

        async def fake_decision(_cfg, _provider, _state, questions):
            seen["instructions"] = questions[0].instructions
            return {"objective": CALLOUT_AMMO}

        with patch.object(plugin_mod, "run_typed_decision", fake_decision):
            picked = asyncio.run(plugin.choose(_BASE, {CALLOUT_AMMO: "call for ammo", "stock": "default"}, "decider"))
        self.assertEqual(picked, CALLOUT_AMMO)
        self.assertIn("CALLOUT_*", seen["instructions"])

    def test_snapshot_parses_support_marker_and_callout_option(self):
        class _SupportTransport(game_mod.EtLegacyGame):
            def __init__(self) -> None:
                super().__init__(Path(tempfile.gettempdir()) / "unused-hikari-sup.log", 1)
                self.nonce = ""

            def roster_info(self):
                return 12, {"Hikari"}, "fueldump"

            def rcon(self, command: str) -> None:
                if command.startswith("bot hikari_state "):
                    self.nonce = command.split()[-1]

            def tail(self) -> str:
                return (
                    f"HIKARI_GAME_BEGIN {self.nonce}\n"
                    "HIKARI_GAME_SUPPORT 2 1 3\n"
                    "HIKARI_GAME_OPTION CALLOUT_Medic call_for_medic\n"
                    f"HIKARI_GAME_END {self.nonce}\n"
                )

        with patch.object(game_mod, "match_state", return_value={"alive": True}):
            snap = _SupportTransport().snapshot()
        self.assertEqual((snap["allied_medics"], snap["nearby_medic"], snap["allied_fieldops"]), (2, True, 3))
        self.assertEqual(snap["options"]["CALLOUT_Medic"], "call for medic")


class RefusalFactsTests(unittest.TestCase):
    def test_refusal_reasons_are_plain_language_and_never_leak_raw_codes(self):
        self.assertEqual(refusal_reason("already_built", objective="build tank bridge"),
                         "the tank bridge is already built")
        self.assertEqual(refusal_reason("already_destroyed", objective="clear first tank barrier"),
                         "the first tank barrier is already destroyed")
        self.assertIn("Engineer", refusal_reason("needs_engineer", objective="repair the tank"))
        self.assertIn("Medic", refusal_reason("medic_nearby", objective="call for medic"))
        # Unknown / hostile internal code must never be echoed verbatim
        weird = refusal_reason("err_internal_xyz_99", objective="BUILD_Bridge")
        self.assertNotIn("err_internal_xyz_99", weird)
        self.assertNotIn("BUILD_Bridge", weird)
        self.assertNotIn("_", weird)

    def test_decision_refusal_and_goal_events_carry_plain_refusal_facts(self):
        class _RefusingGame:
            def snapshot(self):
                return dict(_BASE)

            def apply_with_ack(self, goal, map_id):
                return game_mod.GameActionResult(goal=goal, accepted=False, nonce="n1",
                                                 reason="already_built", map_id=str(map_id or ""))

        plugin, queued = _plugin_with_queue()
        plugin.game = _RefusingGame()

        async def pick_bridge(*_a, **_k):
            return "BUILD_Bridge"

        with patch.object(plugin, "choose", pick_bridge):
            asyncio.run(plugin._run_decision(dict(_BASE), {"BUILD_Bridge": "build tank bridge"}, "decider", ("k",), None))

        (evt,) = queued
        self.assertEqual((evt["kind"], evt["source"], evt["urgency"]), ("action_refused", "etlegacy", "low"))
        self.assertEqual(evt["facts"]["refusal"], "the tank bridge is already built")
        self.assertGreater(evt["expires_at"], time.monotonic())
        blob = json.dumps(evt["facts"])
        for raw in _RAW_TOKENS:
            self.assertNotIn(raw, blob)

        # goal_unavailable and goal_blocked carry plain-language facts.refusal too
        queued.clear()
        prev = {**_BASE, "current_goal": "BUILD_Bridge", "preferred_goal": "BUILD_Bridge"}
        curr_unavail = {**_BASE, "current_goal": None, "options": {}}
        plugin._detect_match_events(prev, curr_unavail)
        self.assertEqual(queued[-1]["kind"], "goal_unavailable")
        self.assertEqual(queued[-1]["facts"]["refusal"], "the tank bridge is already built")

        queued.clear()
        plugin._last_action_ack = {"goal": "ESCORT_tank", "accepted": False, "reason": "vehicle_disabled"}
        prev_b = {**_BASE, "current_goal": None, "preferred_goal": "ESCORT_tank",
                  "options": {"ESCORT_tank": "escort tank"}}
        curr_b = {**_BASE, "current_goal": None, "preferred_goal": None,
                  "options": {"ESCORT_tank": "escort tank"}}
        plugin._detect_match_events(prev_b, curr_b)
        self.assertEqual(queued[-1]["kind"], "goal_blocked")
        self.assertIn("repairs", queued[-1]["facts"]["refusal"])
        self.assertNotIn("vehicle_disabled", json.dumps(queued[-1]["facts"]))

    def test_operator_request_refusal_emits_refusal_event(self):
        class _RefusingGame:
            def snapshot(self):
                return dict(_BASE)

            def apply_with_ack(self, goal, map_id):
                return game_mod.GameActionResult(goal=goal, accepted=False, nonce="n2",
                                                 reason="needs_engineer", map_id=str(map_id or ""))

        plugin, queued = _plugin_with_queue()
        plugin.game = _RefusingGame()
        body, status = asyncio.run(plugin.operator_request("objective", "BUILD_Bridge"))
        self.assertEqual(status, 409)
        self.assertFalse(body["accepted"])
        (evt,) = queued
        self.assertEqual(evt["kind"], "action_refused")
        self.assertIn("Engineer", evt["facts"]["refusal"])
        self.assertNotIn("needs_engineer", json.dumps(evt["facts"]))


class ProductionCommentaryQueueTests(unittest.TestCase):
    """Drive a plugin speech event through the REAL server.build_app enqueue_commentary & drain_commentary."""

    def test_speech_event_is_not_dropped_by_production_commentary_drain(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp_str:
                tmp = Path(tmp_str)
                (tmp / "cfg").mkdir(exist_ok=True)
                ai = AICompanion(tmp / "audio")
                ai.update_config({"brainMode": "vercel_fish", "ttsEnabled": False, "vercelModel": "test/model"})
                ai.gateway.api_key = "test-key"  # marks gateway.configured True without any real network call

                rt = object.__new__(server.StudioRuntime)
                rt.config = ConfigStore(tmp / "cfg" / "settings.json")
                rt.config.data["ai"].update({"twitchChatEnabled": False, "twitchOutputReview": False,
                                             "segmentedPlayback": False})
                rt.ai = ai
                rt.lipsync = LiveLipSyncEngine()
                rt.rig = SimpleNamespace(
                    trigger_temp_action=lambda *_a, **_k: None,
                    trigger_barge_in=lambda: None,
                    trigger_emote=lambda *_a, **_k: None,
                    get_interaction_state=lambda: "idle",
                )
                rt.hooks = server.HookRegistry()
                rt.receipts = server.Receipts()
                rt.decisions = SimpleNamespace(
                    resolve_decider=lambda: "heuristic", cfg={},
                    decide=AsyncMock(return_value=Decision(source="reply")),
                    get_mood_state=lambda: {"valence": 0.0, "arousal": 0.0, "label": "calm, at baseline"},
                )
                rt.decide_and_apply = AsyncMock(return_value=Decision(source="user"))
                rt.ensure_memory = AsyncMock()
                rt.memory = SimpleNamespace(close=AsyncMock(), last_recall=[], last_recall_ms=0.0)
                rt.onair = None
                rt._shutdown_task = None
                rt._fish_ended_on_shutdown = True
                rt._chat_turn = None
                rt._segment_player = None
                rt._active_speech = None
                rt._subtitle = ""
                rt._interaction_state = "idle"
                rt._turn_tasks = set()
                rt._write_tasks = set()
                rt._wave_task = None
                rt._pending_reply_emote = None
                rt._pending_reply_at = 0.0
                rt._bg = set()
                rt.start_loop = lambda _loop: None
                rt.stop_loop = lambda: None
                rt._viewer_lanes = lambda exclude=None: []
                rt.broadcast_json = AsyncMock()
                rt.onair_block = lambda *_a, **_k: ""
                delivered_lines: list[tuple[str, str]] = []

                async def _onair_record(lane: str, text: str, **_k):
                    delivered_lines.append((lane, text))
                    return True

                async def _speak_text(text: str, **_k):
                    return {"text": text, "cancelled": False, "audioUrl": ""}

                rt.onair_record = _onair_record
                rt.speak_text = _speak_text

                seen_prompts: list[list[dict]] = []

                async def _fake_complete(_endpoint, _headers, payload, **_k):
                    seen_prompts.append(payload.get("messages") or [])
                    return "Whoa, the bridge is finally up!"

                class _DummyTwitch:
                    def __init__(self, *_a, **_k):
                        self.set_channel = AsyncMock()
                        self.send_chat = AsyncMock()
                        self.close = AsyncMock()

                    def status(self):
                        return {"state": "disconnected"}

                with (
                    patch.object(server, "TwitchChat", side_effect=_DummyTwitch),
                    patch.object(server, "complete_openai_compat", side_effect=_fake_complete),
                    patch.object(server, "_prune_audio_cache", lambda keep=20: None),
                ):
                    app = server.build_app(rt)
                    async with TestClient(TestServer(app, host="127.0.0.1")):
                        plugin = plugin_mod.EtLegacyGamePlugin()
                        plugin.register(SimpleNamespace(register=lambda *a: None), rt)
                        plugin.enabled = True
                        plugin.live = True
                        plugin.updated = time.monotonic()
                        plugin.settings.update(entertainEnabled=True, commentaryFishModel="s1")
                        plugin._operator_narrator = "on"

                        prev = {**_BASE, "current_goal": "BUILD_Bridge"}
                        curr = {
                            **prev,
                            "recent_announces": [
                                {"kind": "objective", "text": "The bridge has been constructed!", "match_time_ms": 5000},
                            ],
                        }
                        plugin.match = curr
                        plugin._detect_match_events({}, prev)
                        plugin._detect_match_events(prev, curr)

                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline and not delivered_lines:
                            await asyncio.sleep(0.05)

                        self.assertTrue(delivered_lines, "production drain_commentary dropped the speech event")
                        self.assertEqual(delivered_lines[0], ("commentary", "Whoa, the bridge is finally up!"))
                        prompt_blob = json.dumps(seen_prompts[0])
                        self.assertIn("The bridge has been constructed!", prompt_blob)
                        self.assertIn("Announcer", prompt_blob)

        asyncio.run(_run())


class StaticScriptContractTests(unittest.TestCase):
    """Static checks for unexecuted Lua and GameMonkey adapter changes."""

    def test_lua_captures_voice_and_announce_safely(self):
        text = LUA.read_text(encoding="utf-8")
        self.assertIn("function et_ClientCommand(clientNum, command)", text)
        for cmd in ('"vsay"', '"vsay_team"', '"vsay_buddy"'):
            self.assertIn(cmd, text)
        self.assertIn("return 0", text)
        self.assertIn('fact("voice"', text)
        self.assertIn("function et_Print(text)", text)
        self.assertIn('text:find("HIKARI_EVENT ", 1, true)', text)
        self.assertIn('fact("announce"', text)

    def test_gm_exposes_callouts_support_and_refusal_reasons(self):
        text = GM.read_text(encoding="utf-8")
        self.assertEqual(text.count("{"), text.count("}"))
        self.assertIn("VOICE.NEED_MEDIC", text)
        self.assertIn("VOICE.NEED_AMMO", text)
        self.assertIn("bot.SayVoice(", text)
        self.assertIn('print("HIKARI_GAME_SUPPORT"', text)
        for reason in ("already_built", "already_destroyed", "needs_engineer", "vehicle_disabled", "seat_taken",
                       "callout_cooldown", "medic_nearby"):
            self.assertIn(f'"{reason}"', text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
