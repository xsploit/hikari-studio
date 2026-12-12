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
DETOUR_GM = ROOT / "scripts" / "streaming" / "omnibot" / "adapters" / "et" / "scripts" / "goals" / "goal_hikari_detour.gm"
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
            (1200, "voice seq=1 slot=5 team=2 self=0 scope=team macro=Medic "
                   "speaker=%5EAce%20Bad%3D1%25 text=help%20at%20tank%3D1%07"),
            (1300, "voice seq=2 slot=6 team=1 self=0 scope=global macro=GreatShot "
                   "speaker=RedBaron text="),
            (1400, "announce seq=3 kind=objective text=Axis%20have%20stolen%20the%20gold%3D1%25!"),
            (1500, "announce seq=4 kind=exit text=Timelimit%20hit."),
        )
        self.assertEqual(len(st["recent_voice"]), 2)
        v1, v2 = st["recent_voice"]
        self.assertEqual((v1["seq"], v1["slot"], v1["scope"], v1["macro"], v1["team"]),
                         (1, 5, "team", "Medic", "Allies"))
        self.assertFalse(v1["self"])
        # Single-pass cleaning: Lua already stripped colors so "^Ace" survives intact without double-stripping.
        self.assertEqual(v1["speaker"], "^Ace Bad=1%")
        self.assertEqual(v1["text"], "help at tank=1")
        self.assertEqual((v2["seq"], v2["speaker"], v2["team"], v2["scope"]), (2, "RedBaron", "Axis", "global"))
        self.assertNotIn("text", v2)

        self.assertEqual(len(st["recent_announces"]), 2)
        a1, a2 = st["recent_announces"]
        self.assertEqual(a1, {"kind": "objective", "text": "Axis have stolen the gold=1%!", "seq": 3, "match_time_ms": 1400})
        self.assertEqual(a2, {"kind": "exit", "text": "Timelimit hit.", "seq": 4, "match_time_ms": 1500})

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

        # Directly names Hikari -> always
        named = classify_announce(
            {"kind": "objective", "text": "Hikari has planted the dynamite!"},
            current_objective="escort the tank",
        )
        self.assertEqual((named.reply, named.urgency), ("always", "high"))

        # Real stock radar.script announcements
        radar_main = "Allies have breached the Main Entrance and secured the Forward Bunker!"
        self.assertEqual(
            classify_announce({"kind": "objective", "text": radar_main}, current_objective="breach main entrance").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": radar_main}, current_objective="capture forward bunker").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": radar_main}, current_objective="breach side entrance").reply,
            "maybe",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have breached the Side Entrance!"},
                              current_objective="breach side entrance").reply,
            "always",
        )
        # Shared single noun ("bunker") MUST stay maybe
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "The Bunker MG Nest has been destroyed."},
                              current_objective="capture forward bunker").reply,
            "maybe",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have secured the West Radar Parts!"},
                              current_objective="steal west radar parts").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have secured the West Radar Parts!"},
                              current_objective="steal east radar parts").reply,
            "maybe",
        )

        # Real stock oasis.script announcements (sides & compound names)
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have destroyed the North Anti-Tank Gun!"},
                              current_objective="destroy north anti tank gun").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have destroyed the North Anti-Tank Gun!"},
                              current_objective="destroy south anti tank gun").reply,
            "maybe",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have built the Old City Water Pump!"},
                              current_objective="repair old city water pump").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allies have built the Old City Water Pump!"},
                              current_objective="repair oasis water pump").reply,
            "maybe",
        )

        # Real stock fueldump.script & goldrush.script announcements (ordinals & bridge variants)
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allied team has constructed the Foot Bridge!"},
                              current_objective="build foot bridge").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Allied team has constructed the bridge!"},
                              current_objective="build foot bridge").reply,
            "maybe",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "The bridge has been constructed!"},
                              current_objective="build the bridge").reply,
            "always",
        )
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "Tank Barrier #1 has been destroyed."},
                              current_objective="clear the first tank barrier").reply,
            "always",
        )
        wrong_barrier = classify_announce(
            {"kind": "objective", "text": "Tank Barrier #2 has been destroyed."},
            current_objective="clear the first tank barrier",
        )
        self.assertEqual((wrong_barrier.reply, wrong_barrier.urgency), ("maybe", "medium"))
        self.assertEqual(
            classify_announce({"kind": "objective", "text": "The Tank has been damaged!"},
                              current_objective="clear the first tank barrier").reply,
            "maybe",
        )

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

        # Unverified-recipient buddy voice stays out of the reply lane ("never")
        for macro in ("FTCoverMe", "FTAttack", "FTHealMe"):
            buddy = classify_voice(
                {"scope": "buddy", "macro": macro, "speaker": "[BOT]Pat", "team": "Allies", "self": False},
                player_team="Allies", player_class="Medic",
            )
            self.assertIsNotNone(buddy, macro)
            self.assertEqual(buddy.reply, "never", macro)

    def test_plugin_emits_contract_speech_events_with_expires_at(self):
        plugin, queued = _plugin_with_queue()
        plugin._last_entertain_emit = 10.0
        prev = {**_BASE, "class": "Medic", "current_goal": "BUILD_Foot_Bridge",
                "options": {"BUILD_Foot_Bridge": "build foot bridge"}}
        plugin._detect_match_events({}, prev)  # seed initial snapshot

        curr = {
            **prev,
            "recent_announces": [
                {"boot": 100, "seq": 1, "kind": "objective",
                 "text": "Allied team has constructed the Foot Bridge!", "match_time_ms": 2000},
            ],
            "recent_voice": [
                {"boot": 100, "seq": 2, "scope": "team", "macro": "Thanks", "speaker": "[BOT]Al",
                 "team": "Allies", "self": False, "match_time_ms": 2100},
                {"boot": 100, "seq": 3, "scope": "team", "macro": "Medic", "speaker": "[BOT]Pat",
                 "team": "Allies", "self": False, "match_time_ms": 2200},
            ],
        }
        plugin.match = curr
        plugin._detect_match_events(prev, curr)

        self.assertEqual(len(queued), 3)
        ann, chat, med = queued
        self.assertEqual((ann["kind"], ann["source"]), ("speech", "etlegacy"))
        self.assertEqual(ann["facts"], {"speaker": "Announcer",
                                        "text": "Allied team has constructed the Foot Bridge!", "reply": "always"})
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

        # Different speakers filling the chatter window (max 3)
        hi2 = classify_voice({"scope": "global", "macro": "Hi", "speaker": "Bot2", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        thx = classify_voice({"scope": "global", "macro": "Thanks", "speaker": "Bot3", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        ok_msg = classify_voice({"scope": "global", "macro": "Affirmative", "speaker": "Bot6", "team": "Allies", "self": False},
                                player_team="Allies", player_class="Medic")
        bye = classify_voice({"scope": "global", "macro": "Bye", "speaker": "Bot4", "team": "Allies", "self": False},
                             player_team="Allies", player_class="Medic")
        self.assertTrue(gate.allow(hi2, 106.0))
        self.assertTrue(gate.allow(thx, 107.0))
        self.assertTrue(gate.allow(ok_msg, 107.5))
        self.assertFalse(gate.allow(bye, 108.0))  # chatter window of 3 is full

        # Actionable teammate request MUST NOT be starved by a chatter burst
        gate2 = VoiceGate(voice_max_per_window=4, voice_window_sec=30.0)
        for i, macro in enumerate(("Hi", "Thanks", "Affirmative", "Welcome")):
            c = classify_voice({"scope": "team", "macro": macro, "speaker": f"Chatter{i}", "team": "Allies", "self": False},
                               player_team="Allies", player_class="Medic")
            self.assertTrue(gate2.allow(c, 50.0 + i))
        med_req = classify_voice({"scope": "team", "macro": "Medic", "speaker": "WoundedBot", "team": "Allies", "self": False},
                                 player_team="Allies", player_class="Medic")
        self.assertEqual(med_req.reply, "maybe")
        self.assertTrue(gate2.allow(med_req, 55.0))

        # Announcer objective line MUST still get through during a voice spam storm
        ann = classify_announce({"kind": "objective", "text": "Axis have stolen the gold!"})
        self.assertTrue(gate.allow(ann, 108.5))
        self.assertFalse(gate.allow(ann, 110.0))  # duplicate announce still deduped

        # After chatter window expires, chatter flows again
        self.assertTrue(gate.allow(bye, 137.0))

        # Reply-eligible voice cooldown blocks rapid consecutive teammate needs, then allows after cooldown
        need_eng = classify_voice({"scope": "team", "macro": "NeedEngineer", "speaker": "Bot5", "team": "Allies", "self": False},
                                  player_team="Allies", player_class="Engineer")
        gate.reset()
        self.assertTrue(gate.allow(m1, 200.0))
        self.assertFalse(gate.allow(need_eng, 210.0))  # within 15s voice_reply_cooldown_sec
        self.assertTrue(gate.allow(need_eng, 216.0))   # past cooldown

    def test_buddy_medic_chatter_dedupe_does_not_swallow_team_medic_reply(self):
        gate = VoiceGate()
        buddy_med = classify_voice(
            {"scope": "buddy", "macro": "Medic", "speaker": "[BOT]Pat", "team": "Allies", "self": False},
            player_team="Allies", player_class="Medic",
        )
        team_med = classify_voice(
            {"scope": "team", "macro": "Medic", "speaker": "[BOT]Pat", "team": "Allies", "self": False},
            player_team="Allies", player_class="Medic",
        )
        self.assertEqual((buddy_med.reply, team_med.reply), ("never", "maybe"))
        self.assertTrue(gate.allow(buddy_med, 100.0))
        self.assertTrue(gate.allow(team_med, 101.0))

    def test_lua_reload_with_new_boot_id_does_not_drop_seq_1_speech(self):
        plugin, queued = _plugin_with_queue()
        prev = {**_BASE, "round_seed": 100, "match_time_ms": 4000}
        a1 = {"boot": 1000, "seq": 1, "kind": "objective", "text": "Axis have stolen the gold!", "match_time_ms": 5000}
        a2 = {"boot": 2000, "seq": 1, "kind": "objective", "text": "The Tank has been damaged!", "match_time_ms": 6000}
        plugin._detect_match_events({}, prev)
        curr1 = {**prev, "match_time_ms": 5000, "recent_announces": [a1]}
        plugin._detect_match_events(prev, curr1)
        curr2 = {**prev, "match_time_ms": 6000, "recent_announces": [a1, a2]}
        plugin._detect_match_events(curr1, curr2)
        self.assertEqual([e["facts"]["text"] for e in queued],
                         ["Axis have stolen the gold!", "The Tank has been damaged!"])

    def test_mid_round_timer_increase_does_not_replay_speech_while_seed_change_resets(self):
        plugin, queued = _plugin_with_queue()
        ann = {"seq": 7, "kind": "objective", "text": "Axis have stolen the gold!", "match_time_ms": 5000}
        prev = {**_BASE, "round_seed": 100, "round_seconds_left": 200, "match_time_ms": 4000}
        curr1 = {**_BASE, "round_seed": 100, "round_seconds_left": 195, "match_time_ms": 5000, "recent_announces": [ann]}
        plugin._detect_match_events({}, prev)
        plugin._record_tactical_telemetry(prev, curr1, 100.0)
        plugin._detect_match_events(prev, curr1)
        self.assertEqual(len(queued), 1)

        # Mid-round timer jump (+60s, same round_seed or even legacy without seed) must NOT replay old speech
        curr2 = {**_BASE, "round_seed": 100, "round_seconds_left": 260, "match_time_ms": 6000, "recent_announces": [ann]}
        plugin._record_tactical_telemetry(curr1, curr2, 105.0)
        plugin._detect_match_events(curr1, curr2)
        self.assertEqual(len(queued), 1)

        curr_legacy_prev = {**_BASE, "round_seconds_left": 100, "match_time_ms": 7000, "recent_announces": [ann]}
        curr_legacy_jump = {**_BASE, "round_seconds_left": 220, "match_time_ms": 8000, "recent_announces": [ann]}
        plugin._record_tactical_telemetry(curr_legacy_prev, curr_legacy_jump, 110.0)
        plugin._detect_match_events(curr_legacy_prev, curr_legacy_jump)
        self.assertEqual(len(queued), 1)

        # Confirmed round_seed change resets speech identity so seq=7 in the new round IS heard
        curr3 = {**_BASE, "round_seed": 200, "round_seconds_left": 300, "match_time_ms": 1000,
                 "recent_announces": [{**ann, "match_time_ms": 1000}]}
        plugin._record_tactical_telemetry(curr2, curr3, 120.0)
        plugin._detect_match_events(curr2, curr3)
        self.assertEqual(len(queued), 2)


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
            "options": {**_BASE["options"], CALLOUT_MEDIC: "call for medic"},
        }
        plugin, queued = _plugin_with_queue()
        transport = _AdapterTransport(snap)
        plugin.game = transport
        plugin.selected = "BUILD_Bridge"

        # 0) Unadvertised callout id is NEVER offered or dispatched even if health/ammo are low
        unadvertised = {**snap, "ammo_reserve": 5, "options": dict(_BASE["options"])}
        ok0, _k0, cand0, _t0 = plugin._should_evaluate_decision(unadvertised, unadvertised["options"], "decider", None, 900.0)
        self.assertTrue(ok0)
        self.assertNotIn(CALLOUT_MEDIC, cand0)
        self.assertNotIn(CALLOUT_AMMO, cand0)

        # 1) Decision eligibility offers CALLOUT_Medic when advertised by the adapter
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

        # 5) Dispatch validation refuses to send CALLOUT_Medic if adapter stopped advertising it
        transport.sent.clear()
        transport.snap_data = {**snap, "options": dict(_BASE["options"])}
        plugin._callouts_map().clear()
        with patch.object(plugin, "choose", pick_medic):
            asyncio.run(plugin._run_decision(snap, candidates, "decider", key, None))
        self.assertEqual(transport.sent, [])

    def test_self_callout_voice_telemetry_syncs_python_cooldown(self):
        plugin, queued = _plugin_with_queue()
        snap = {
            **_BASE, "health": 30, "allied_medics": 1, "nearby_medic": False,
            "options": {**_BASE["options"], CALLOUT_MEDIC: "call for medic"},
        }
        plugin._detect_match_events({}, snap)
        # Stock goal_askforhealth emits self=1 Medic voice line -> syncs Python cooldown without speech event
        curr = {
            **snap,
            "recent_voice": [
                {"seq": 9, "scope": "team", "macro": "Medic", "speaker": "Hikari", "team": "Allies",
                 "self": True, "match_time_ms": 3000},
            ],
        }
        plugin._detect_match_events(snap, curr)
        self.assertEqual(queued, [])
        _, _, candidates, _ = plugin._should_evaluate_decision(curr, curr["options"], "decider", None, time.monotonic() + 1.0)
        self.assertNotIn(CALLOUT_MEDIC, candidates)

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
        self.assertIn("round", refusal_reason("not_playing"))
        self.assertIn("callout", refusal_reason("unknown_callout"))
        # Unknown / hostile internal code must never be echoed verbatim
        weird = refusal_reason("err_internal_xyz_99", objective="BUILD_Bridge")
        self.assertNotIn("err_internal_xyz_99", weird)
        self.assertNotIn("BUILD_Bridge", weird)
        self.assertNotIn("_", weird)

    def test_every_adapter_refusal_code_has_explicit_translation(self):
        from modules.et_voice import _STATIC_REFUSALS

        gm_text = GM.read_text(encoding="utf-8")
        # Extract literal refusal codes printed directly or returned by HikariCalloutReason / HikariGameUnavailableReason.
        codes = set(re.findall(r'print\("HIKARI_GAME_REFUSED",\s*nonce,\s*name,\s*"([a-z0-9_]+)"\)', gm_text))
        for fn in ("HikariCalloutReason", "HikariGameUnavailableReason"):
            body = re.search(rf"global {fn} = function\(.*?\n\}};", gm_text, re.S)
            self.assertIsNotNone(body, fn)
            codes.update(c for c in re.findall(r'return "([a-z0-9_]+)"', body.group(0)) if c != "ok")
        self.assertTrue(codes)
        explicit = set(_STATIC_REFUSALS) | {"already_built", "already_destroyed", "objective_inactive", "goal_unavailable"}
        missing = codes - explicit
        self.assertEqual(missing, set(), f"untranslated adapter refusal codes: {missing}")
        for code in codes:
            plain = refusal_reason(code, objective="build tank bridge")
            self.assertNotIn(code, plain, code)
            self.assertNotIn("_", plain, code)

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
    """Drive ET plugin events through the REAL server.build_app enqueue_commentary, drain_commentary, and reactor."""

    def _run_with_app(self, scenario):
        async def _inner():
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
                rt.config.data["studio"] = {"mode": "stream"}        # live: the narrator speaks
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
                    # like the real one: a WAV starts playing and its speech event passes PublicSink (it aired)
                    evt = {"type": "speech", "text": text, "cancelled": False, "audioUrl": "/uploads/audio/fake.wav"}
                    rt.sink.voice(_k.get("prov"), evt)
                    return evt

                rt.onair_record = _onair_record
                rt.speak_text = _speak_text

                seen_prompts: list[list[dict]] = []
                replies = iter([
                    "Whoa, the bridge is finally up!",
                    "Seriously, that flamethrower got me again?!",
                    "Look at that flank route holding up.",
                ])

                async def _fake_complete(_endpoint, _headers, payload, **_k):
                    seen_prompts.append(payload.get("messages") or [])
                    return next(replies, "Another lively moment in this match.")

                class _DummyTwitch:
                    def __init__(self, *_a, **_k):
                        self.set_channel = AsyncMock()
                        self.send_chat = AsyncMock()
                        self.close = AsyncMock()

                    def status(self):
                        return {"state": "disconnected"}

                uploads_dir = tmp / "uploads"
                uploads_dir.mkdir(exist_ok=True)
                with (
                    patch.object(server, "UPLOADS_DIR", uploads_dir),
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
                        plugin.settings.update(entertainEnabled=True, commentaryFishModel="s1",
                                               entertainMinIntervalSec=60)
                        plugin._operator_narrator = "on"
                        await scenario(rt, plugin, delivered_lines, seen_prompts)

        asyncio.run(_inner())

    def test_speech_event_is_not_dropped_by_production_commentary_drain(self):
        async def _scenario(_rt, plugin, delivered_lines, seen_prompts):
            prev = {**_BASE, "current_goal": "BUILD_Bridge"}
            curr = {
                **prev,
                "recent_announces": [
                    {"seq": 1, "kind": "objective", "text": "The bridge has been constructed!", "match_time_ms": 5000},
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

        self._run_with_app(_scenario)

    def test_reply_never_speech_makes_zero_completion_calls(self):
        async def _scenario(_rt, plugin, delivered_lines, seen_prompts):
            prev = dict(_BASE)
            curr = {
                **prev,
                "recent_voice": [
                    {"seq": 1, "scope": "team", "macro": "Thanks", "speaker": "[BOT]Al",
                     "team": "Allies", "self": False, "match_time_ms": 5000},
                ],
            }
            plugin.match = curr
            plugin._detect_match_events({}, prev)
            plugin._detect_match_events(prev, curr)
            await asyncio.sleep(0.35)
            self.assertEqual(seen_prompts, [])
            self.assertEqual(delivered_lines, [])

        self._run_with_app(_scenario)

    def test_silent_class_change_makes_zero_completion_calls(self):
        async def _scenario(_rt, plugin, delivered_lines, seen_prompts):
            prev = {**_BASE, "class": "Engineer"}
            curr = {**_BASE, "class": "Medic"}
            plugin.match = curr
            plugin._detect_match_events({}, prev)
            plugin._detect_match_events(prev, curr)
            await asyncio.sleep(0.35)
            self.assertEqual(seen_prompts, [])
            self.assertEqual(delivered_lines, [])

        self._run_with_app(_scenario)

    def test_high_urgency_death_right_after_line_skips_cooldown_and_delivers(self):
        async def _scenario(_rt, plugin, delivered_lines, seen_prompts):
            # 1) Deliver an initial announcer line so the 60s commentary cooldown is now active.
            prev = {**_BASE, "current_goal": "BUILD_Bridge"}
            curr1 = {
                **prev,
                "recent_announces": [
                    {"seq": 1, "kind": "objective", "text": "The bridge has been constructed!", "match_time_ms": 5000},
                ],
            }
            plugin.match = curr1
            plugin._detect_match_events({}, prev)
            plugin._detect_match_events(prev, curr1)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(delivered_lines) < 1:
                await asyncio.sleep(0.05)
            self.assertEqual(len(delivered_lines), 1)

            # 2) Immediately queue a high-urgency flamethrower death; it must skip the 60s cooldown and deliver.
            curr2 = {
                **curr1,
                "alive": False, "health": 0, "match_time_ms": 6000, "health_time_ms": 6000,
                "recent_combat": [{
                    "seq": 2, "match_time_ms": 6000, "event": "died", "cause_code": 17,
                    "killer": "[BOT]Morgan", "victim": "Hikari", "killer_team": "Axis", "victim_team": "Allies",
                    "self_inflicted": False, "by_world": False, "victim_slot": 3, "killer_slot": 7,
                }],
            }
            plugin.match = curr2
            plugin._detect_match_events(curr1, curr2)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(delivered_lines) < 2:
                await asyncio.sleep(0.05)
            self.assertEqual(len(delivered_lines), 2, "high-urgency death did not skip commentary cooldown")
            self.assertEqual(len(seen_prompts), 2)
            self.assertIn("flamethrower", json.dumps(seen_prompts[1]).lower())

        self._run_with_app(_scenario)


class StaticScriptContractTests(unittest.TestCase):
    """Static checks for unexecuted Lua and GameMonkey adapter changes."""

    def test_lua_captures_voice_and_announce_safely(self):
        text = LUA.read_text(encoding="utf-8")
        self.assertIn("function et_ClientCommand(clientNum, command)", text)
        for cmd in ('"vsay"', '"vsay_team"', '"vsay_buddy"'):
            self.assertIn(cmd, text)
        self.assertIn("return 0", text)
        self.assertIn("et.trap_Argc()", text)
        self.assertIn('rawOffset:match("^%d+$")', text)
        self.assertIn("bootId", text)
        self.assertIn("et.trap_Milliseconds", text)
        self.assertIn("boot=%d seq=%d", text)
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
        for reason in ("needs_engineer", "vehicle_disabled", "seat_taken",
                       "callout_cooldown", "medic_nearby", "not_playing", "unknown_callout"):
            self.assertIn(f'"{reason}"', text)
        # Ambiguous non-positive constructable/destroyable state must NOT claim completion without confirmation.
        unavail = re.search(r"global HikariGameUnavailableReason = function\(.*?\n\};", text, re.S)
        self.assertIsNotNone(unavail)
        self.assertNotIn('"already_built"', unavail.group(0))
        self.assertNotIn('"already_destroyed"', unavail.group(0))

        # Stock callout cooldown is enforced via Python telemetry (dead EVENT.TEAM_VOICE removed from GM)
        detour_text = DETOUR_GM.read_text(encoding="utf-8")
        self.assertEqual(detour_text.count("{"), detour_text.count("}"))
        self.assertNotIn("this.Events[EVENT.TEAM_VOICE]", detour_text)
        doc_text = (ROOT / "docs" / "architecture" / "game-integrations.md").read_text(encoding="utf-8")
        self.assertIn("self=True", doc_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
