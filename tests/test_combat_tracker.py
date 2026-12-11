"""Game-agnostic combat tracker: normalized obituaries -> generic triggers and bits. Pure, offline."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.game_events import BITS_KEYS, GENERIC_TRIGGERS  # noqa: E402
from modules import combat_tracker as ct  # noqa: E402
from modules.combat_tracker import CombatTracker, Obituary  # noqa: E402

ME, MINE, THEIRS = "Star", "Red", "Blue"


def died(killer="Grim", cause="rifle", category="bullet", t=None, **kw):
    kw.setdefault("killer_team", THEIRS)
    return Obituary(cause=cause, cause_category=category, killer=killer, victim=ME, victim_team=MINE,
                    timestamp=t, victim_is_player=True, **kw)


def killed(victim="Grim", cause="rifle", category="bullet", t=None, **kw):
    kw.setdefault("victim_team", THEIRS)
    return Obituary(cause=cause, cause_category=category, killer=ME, victim=victim, killer_team=MINE,
                    timestamp=t, killer_is_player=True, **kw)


class TriggerTests(unittest.TestCase):
    def setUp(self):
        self.tr = CombatTracker()

    def test_ordinary_death_and_kill_fire_nothing(self):
        self.assertEqual(self.tr.record(died()).triggers, ())
        self.assertEqual(self.tr.record(killed()).triggers, ())
        self.assertIsNone(self.tr.record(killed(victim="Other")).trigger)

    def test_notable_cause_from_category_default_and_from_hint(self):
        r = self.tr.record(died(cause="fire hose", category="fire"))
        self.assertEqual(r.trigger, "notable_cause")
        self.assertEqual(self.tr.record(killed(cause="fire hose", category="fire")).trigger, "notable_cause")
        self.assertEqual(self.tr.record(killed(cause="sneaky stab", category="melee", notable=True)).trigger,
                         "notable_cause")
        self.assertEqual(self.tr.record(died(cause="fire hose", category="fire", notable=False)).triggers, ())

    def test_repeat_cause_only_for_repeat_worthy_causes(self):
        self.assertEqual(self.tr.record(died(cause="big guns", category="artillery")).triggers, ())
        self.assertEqual(self.tr.record(died(killer="Other", cause="big guns", category="artillery")).trigger,
                         "repeat_cause")
        self.assertIn("repeat_cause", self.tr.record(died(killer="Third", cause="big guns",
                                                          category="artillery")).triggers)
        tr = CombatTracker()
        tr.record(died(cause="rifle"))
        self.assertNotIn("repeat_cause", tr.record(died(killer="Other", cause="rifle")).triggers)
        tr.record(died(cause="mine", category="explosive", repeats=True))
        self.assertIn("repeat_cause", tr.record(died(killer="Z", cause="mine", category="explosive",
                                                     repeats=True)).triggers)

    def test_nemesis_after_three_unanswered_kills_then_revenge(self):
        self.assertNotIn("nemesis", self.tr.record(died()).triggers)
        self.assertNotIn("nemesis", self.tr.record(died()).triggers)
        third = self.tr.record(died())
        self.assertEqual(third.trigger, "nemesis")
        self.assertEqual(third.bits["nemesis"], "Grim")
        self.assertEqual(third.bits["killed_by"], {"Grim": 3})
        self.assertEqual(self.tr.record(died()).trigger, "nemesis")          # still her nemesis
        self.assertEqual(self.tr.record(killed(victim="Other")).triggers, ())  # someone else: no revenge
        revenge = self.tr.record(killed(victim="Grim"))
        self.assertEqual(revenge.trigger, "revenge_kill")
        self.assertNotIn("nemesis", revenge.bits)
        self.assertEqual(revenge.bits["killed_by"], {"Grim": 4})              # the tally is kept for callbacks
        self.assertNotIn("revenge_kill", self.tr.record(killed(victim="Grim")).triggers)  # revenge is once
        self.assertNotIn("nemesis", self.tr.record(died()).triggers)          # count starts over after revenge

    def test_killing_an_opponent_answers_their_kills(self):
        self.tr.record(died())
        self.tr.record(died())
        self.tr.record(killed(victim="Grim"))
        self.assertNotIn("nemesis", self.tr.record(died()).triggers)

    def test_self_kill(self):
        r = self.tr.record(Obituary(cause="grenade", cause_category="explosive", killer=ME, victim=ME,
                                    killer_team=MINE, victim_team=MINE, killer_is_player=True,
                                    victim_is_player=True))
        self.assertEqual(r.trigger, "self_kill")
        self.assertEqual((r.bits["deaths"], r.bits["kills"]), (1, 0))
        self.assertEqual(self.tr.record(died(killer=None, cause="gave up", category="self",
                                             killer_team=None)).trigger, "self_kill")

    def test_teamkilled_needs_known_equal_teams(self):
        r = self.tr.record(died(killer="Buddy", killer_team=MINE))
        self.assertEqual(r.trigger, "teamkilled")
        self.assertNotIn("killed_by", r.bits)                 # a teammate is not an opponent tally
        self.assertEqual(self.tr.record(died(killer="Who", killer_team=None)).triggers, ())

    def test_her_teamkill_counts_nothing(self):
        r = self.tr.record(killed(victim="Buddy", victim_team=MINE, cause="fire hose", category="fire"))
        self.assertEqual((r.triggers, r.bits["kills"]), ((), 0))
        unnamed = self.tr.record(killed(victim=None, victim_team=MINE, cause="grenade", category="explosive"))
        self.assertEqual((unnamed.triggers, unnamed.bits["kills"]), ((), 0))

    def test_environment_death_follows_world_attribution_not_blamed_player(self):
        self.assertEqual(self.tr.record(died(killer=None, cause="falling", category="environment",
                                             killer_team=None, by_world=True)).trigger, "environment_death")
        shoved = self.tr.record(died(killer="Pusher", cause="shoved off a ledge", category="environment",
                                     by_world=False))
        self.assertNotIn("environment_death", shoved.triggers)
        self.assertEqual(shoved.bits["killed_by"]["Pusher"], 1)

    def test_kill_and_death_streaks_fire_at_multiples_and_reset(self):
        fired = [self.tr.record(killed(victim=f"v{i}")).triggers for i in range(7)]
        self.assertEqual([("kill_streak" in f) for f in fired], [False, False, True, False, False, True, False])
        r = self.tr.record(died(killer="A"))
        self.assertEqual((r.bits["kill_streak"], r.bits["death_streak"]), (0, 1))
        self.assertNotIn("death_streak", self.tr.record(died(killer="B")).triggers)
        self.assertIn("death_streak", self.tr.record(died(killer="C")).triggers)
        r = self.tr.record(killed(victim="D"))
        self.assertEqual((r.bits["kill_streak"], r.bits["death_streak"]), (1, 0))
        self.assertNotIn("kill_streak", r.triggers)

    def test_multi_kill_timing(self):
        self.assertNotIn("multi_kill", self.tr.record(killed(t=100.0)).triggers)
        self.assertEqual(self.tr.record(killed(victim="B", t=100.0 + ct.MULTI_KILL_WINDOW_SEC)).trigger,
                         "multi_kill")
        tr = CombatTracker()
        tr.record(killed(t=100.0))
        self.assertNotIn("multi_kill", tr.record(killed(victim="B", t=100.1 + ct.MULTI_KILL_WINDOW_SEC)).triggers)
        tr = CombatTracker()
        tr.record(killed())                                     # no timestamps: never guess a multi-kill
        self.assertNotIn("multi_kill", tr.record(killed(victim="B")).triggers)

    def test_trigger_priority_most_specific_first(self):
        for _ in range(2):
            self.tr.record(died(cause="fire hose", category="fire"))
        r = self.tr.record(died(cause="fire hose", category="fire"))
        self.assertEqual(r.triggers[:2], ("nemesis", "notable_cause"))
        self.assertIn("death_streak", r.triggers)
        self.assertEqual(r.trigger, "nemesis")

    def test_obituary_without_the_player_is_ignored(self):
        r = self.tr.record(Obituary(cause="rifle", cause_category="bullet", killer="A", victim="B"))
        self.assertEqual(r.triggers, ())
        self.assertEqual((r.bits["kills"], r.bits["deaths"]), (0, 0))


class ClutchTests(unittest.TestCase):
    def setUp(self):
        self.tr = CombatTracker()

    def test_low_then_recovered_is_a_clutch_once(self):
        self.assertEqual(self.tr.sample_health(80, 10.0).triggers, ())
        self.assertEqual(self.tr.sample_health(ct.CLUTCH_LOW_HEALTH, 11.0).triggers, ())
        self.assertEqual(self.tr.sample_health(40, 12.0).triggers, ())
        self.assertEqual(self.tr.sample_health(ct.CLUTCH_RECOVERED_HEALTH, 15.0).trigger, "clutch_survival")
        self.assertEqual(self.tr.sample_health(100, 16.0).triggers, ())

    def test_winning_the_fight_while_low_counts_after_a_confirming_sample(self):
        self.tr.sample_health(9, 10.0)
        self.tr.record(killed(t=11.0))
        self.assertEqual(self.tr.sample_health(9, 11.5).triggers, ())                 # too soon to call it
        self.assertEqual(self.tr.sample_health(12, 11.0 + ct.CLUTCH_CONFIRM_SEC).trigger, "clutch_survival")

    def test_stale_low_health_after_partial_heal_before_kill_is_no_clutch(self):
        self.tr.sample_health(12, 10.0)
        self.tr.sample_health(45, 12.0)                                               # no longer critically low
        self.tr.record(killed(t=14.0))
        self.assertEqual(self.tr.sample_health(45, 18.0).triggers, ())
        # Reusing the pre-kill sample timestamp cannot confirm a kill-while-low either
        tr = CombatTracker()
        tr.sample_health(12, 10.0)
        tr.record(killed(t=11.0))
        self.assertEqual(tr.sample_health(12, 10.0).triggers, ())

    def test_death_between_samples_is_no_clutch(self):
        self.tr.sample_health(9, 10.0)
        self.tr.record(died(t=11.0))
        self.assertEqual(self.tr.sample_health(100, 14.0).triggers, ())               # that was a respawn
        self.tr.sample_health(9, 20.0)
        self.assertEqual(self.tr.sample_health(0, 21.0, alive=False).triggers, ())
        self.assertEqual(self.tr.sample_health(100, 25.0).triggers, ())

    def test_death_without_a_timestamp_still_ends_the_low_moment(self):
        self.tr.sample_health(9, 10.0)
        self.tr.record(died(t=None))
        self.assertEqual(self.tr.sample_health(100, 14.0).triggers, ())

    def test_a_late_low_sample_from_before_the_death_does_not_carry_over(self):
        self.tr.record(died(t=11.0))
        self.tr.sample_health(9, 10.5)        # sampled before the death, delivered after it
        self.assertEqual(self.tr.sample_health(100, 15.0).triggers, ())

    def test_recovery_after_the_window_is_no_clutch(self):
        self.tr.sample_health(9, 10.0)
        self.assertEqual(self.tr.sample_health(90, 10.1 + ct.CLUTCH_WINDOW_SEC).triggers, ())

    def test_kill_while_healthy_or_without_samples_is_no_clutch(self):
        self.tr.record(killed(t=5.0))
        self.assertEqual(self.tr.sample_health(15, 8.0).triggers, ())
        self.assertEqual(self.tr.sample_health(15, 12.0).triggers, ())
        tr = CombatTracker()
        tr.record(killed(t=5.0))
        self.assertEqual(tr.sample_health(None, 8.0).triggers, ())
        self.assertEqual(tr.sample_health(80, None).triggers, ())


class ResetAndFallbackTests(unittest.TestCase):
    def test_reset_forgets_everything(self):
        tr = CombatTracker()
        for _ in range(3):
            tr.record(died(cause="big guns", category="artillery", t=1.0))
        tr.record(killed(t=2.0))
        tr.sample_health(5, 3.0)
        tr.reset()
        self.assertEqual(tr.bits(), {"kills": 0, "deaths": 0, "kill_streak": 0, "death_streak": 0})
        self.assertEqual(tr.record(died(cause="big guns", category="artillery")).triggers, ())
        self.assertNotIn("multi_kill", tr.record(killed(t=2.5)).triggers)
        self.assertEqual(tr.sample_health(90, 4.0).triggers, ())

    def test_missing_data_counts_without_crashing_or_guessing(self):
        tr = CombatTracker()
        r = tr.record(Obituary(victim_is_player=True))
        self.assertEqual(r.triggers, ())
        self.assertEqual(r.bits["deaths"], 1)
        self.assertEqual(r.bits["deaths_by_cause"], {"unknown": 1})
        tr.record(Obituary(cause="", cause_category="", killer="  ", victim_is_player=True))
        r = tr.record(Obituary(cause=None, cause_category=None, killer=None, victim_is_player=True))  # type: ignore[arg-type]
        self.assertNotIn("killed_by", r.bits)
        self.assertNotIn("nemesis", r.triggers)
        self.assertEqual(r.trigger, "death_streak")
        self.assertEqual(tr.record(Obituary(killer_is_player=True, timestamp="soon")).bits["kills"], 1)  # type: ignore[arg-type]

    def test_bits_list_only_the_top_tallies(self):
        tr = CombatTracker()
        for name, n in (("A", 4), ("B", 1), ("C", 3), ("D", 2)):
            for _ in range(n):
                tr.record(died(killer=name))
        self.assertEqual(tr.bits()["killed_by"], {"A": 4, "C": 3, "D": 2})


class ContractTests(unittest.TestCase):
    def test_outputs_use_only_generic_contract_ids(self):
        self.assertLessEqual(set(ct.TRIGGER_ORDER), set(GENERIC_TRIGGERS))
        tr = CombatTracker()
        seen_triggers, seen_bits = set(), set()
        script = [died(cause="fire hose", category="fire", t=1.0) for _ in range(3)]
        script += [killed(victim="Grim", t=2.0), killed(victim="X", t=3.0), killed(victim="Y", t=4.0),
                   died(killer=ME, killer_is_player=True, t=5.0), died(killer="Buddy", killer_team=MINE, t=6.0),
                   died(killer=None, cause="falling", category="environment", t=7.0)]
        for obit in script:
            r = tr.record(obit)
            seen_triggers |= set(r.triggers)
            seen_bits |= set(r.bits)
        tr.sample_health(5, 8.0)
        r = tr.sample_health(90, 9.0)
        seen_triggers |= set(r.triggers)
        self.assertLessEqual(seen_triggers, set(GENERIC_TRIGGERS))
        self.assertLessEqual(seen_bits, set(BITS_KEYS))
        self.assertEqual(seen_triggers, set(GENERIC_TRIGGERS) - {"repeat_cause"})  # the script covers the rest

    def test_module_names_no_game(self):
        text = (ROOT / "modules" / "combat_tracker.py").read_text(encoding="utf-8")
        for word in ("ET", "Legacy", "Wolfenstein", "Omni", "MOD_", "Axis", "Allies", "Panzer", "flamethrower",
                     "slot", "etlegacy"):
            self.assertIsNone(re.search(rf"\b{re.escape(word)}", text), word)


if __name__ == "__main__":
    unittest.main()
