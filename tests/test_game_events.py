"""The shared game event contract: defaults keep legacy events unchanged, builders reject bad lanes."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.game_events import (  # noqa: E402
    DEFAULT_SPEAK, DEFAULT_URGENCY, GENERIC_TRIGGERS, SPEAK_LANES, URGENCY_LEVELS,
    effective_speak, effective_urgency, make_event, speech_event, urgency_rank,
)


class GameEventContractTests(unittest.TestCase):
    def test_legacy_event_without_new_keys_gets_legacy_behaviour(self):
        legacy = {"kind": "died", "priority": 2, "facts": {"event": "died"}}
        self.assertEqual(effective_speak(legacy), "maybe")
        self.assertEqual(effective_urgency(legacy), "low")
        self.assertEqual((DEFAULT_SPEAK, DEFAULT_URGENCY), ("maybe", "low"))

    def test_explicit_lanes_win_and_unknown_values_fall_back(self):
        for lane in SPEAK_LANES:
            self.assertEqual(effective_speak({"kind": "x", "speak": lane}), lane)
        for level in URGENCY_LEVELS:
            self.assertEqual(effective_urgency({"kind": "x", "urgency": level}), level)
        self.assertEqual(effective_speak({"kind": "x", "speak": "SHOUT"}), "maybe")
        self.assertEqual(effective_urgency({"kind": "x", "urgency": 9}), "low")

    def test_speech_reply_mode_maps_to_a_speak_lane_unless_speak_is_explicit(self):
        never = speech_event(source="etlegacy", speaker="Announcer", text="Axis have stolen the gold!",
                             reply="never")
        self.assertEqual(effective_speak(never), "silent")
        self.assertEqual(effective_speak(speech_event(source="g", speaker="a", text="b", reply="always")), "always")
        self.assertEqual(effective_speak({**never, "speak": "always"}), "always")
        self.assertEqual(never["facts"], {"speaker": "Announcer", "text": "Axis have stolen the gold!",
                                          "reply": "never"})

    def test_urgency_rank_orders_levels_and_treats_unknown_as_default(self):
        ranks = [urgency_rank(level) for level in URGENCY_LEVELS]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(len(set(ranks)), len(URGENCY_LEVELS))
        self.assertEqual(urgency_rank("bogus"), urgency_rank(DEFAULT_URGENCY))

    def test_make_event_builds_the_documented_shape_and_copies_facts(self):
        facts = {"trigger": "nemesis", "killer": "[BOT]Morgan"}
        event = make_event("died", source="etlegacy", facts=facts, speak="always", urgency="high",
                           priority=2, expires_at=12.5)
        self.assertEqual(event, {"kind": "died", "source": "etlegacy", "priority": 2, "facts": facts,
                                 "speak": "always", "urgency": "high", "expires_at": 12.5})
        facts["trigger"] = "changed"
        self.assertEqual(event["facts"]["trigger"], "nemesis")
        bare = make_event("map_changed", source="etlegacy")
        self.assertNotIn("speak", bare)
        self.assertNotIn("urgency", bare)

    def test_builders_reject_unknown_lanes_and_missing_fields(self):
        with self.assertRaises(ValueError):
            make_event("died", source="etlegacy", speak="loud")
        with self.assertRaises(ValueError):
            make_event("died", source="etlegacy", urgency="urgent")
        with self.assertRaises(ValueError):
            make_event("", source="etlegacy")
        with self.assertRaises(ValueError):
            make_event("died", source="")
        with self.assertRaises(ValueError):
            speech_event(source="g", speaker="a", text="b", reply="sometimes")
        with self.assertRaises(ValueError):
            speech_event(source="g", speaker=" ", text="b")

    def test_generic_triggers_name_no_specific_game(self):
        for trigger, meaning in GENERIC_TRIGGERS.items():
            for game_word in ("flamethrower", "artillery", "airstrike", "panzer", "omni", "axis", "allies"):
                self.assertNotIn(game_word, trigger)
                self.assertNotIn(game_word, meaning.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
