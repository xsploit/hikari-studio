"""ET: Legacy meansOfDeath_t -> plain causes and generic categories. Offline: no ET server."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.game_events import GENERIC_TRIGGERS  # noqa: E402
from modules import et_means_of_death as mod  # noqa: E402
from modules.combat_tracker import CombatTracker, Obituary  # noqa: E402

CATEGORIES = {"fire", "artillery", "airstrike", "explosive", "bullet", "melee", "environment", "self", "unknown"}


class EnumTests(unittest.TestCase):
    def test_cites_a_pinned_upstream_commit(self):
        self.assertIn("github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/", mod.SOURCE_URL)
        self.assertTrue(mod.SOURCE_URL.endswith("src/game/bg_public.h"))

    def test_spot_checks_against_the_cited_enum(self):
        # Positions counted in the cited bg_public.h (typedef enum { MOD_UNKNOWN = 0, ... } meansOfDeath_t).
        expected = {0: "MOD_UNKNOWN", 4: "MOD_GRENADE", 5: "MOD_KNIFE", 15: "MOD_PANZERFAUST",
                    17: "MOD_FLAMETHROWER", 19: "MOD_MAPMORTAR", 22: "MOD_DYNAMITE", 23: "MOD_AIRSTRIKE",
                    26: "MOD_ARTY", 27: "MOD_WATER", 32: "MOD_FALLING", 33: "MOD_SUICIDE", 41: "MOD_LANDMINE",
                    42: "MOD_SATCHEL", 47: "MOD_CRUSH_CONSTRUCTION", 52: "MOD_MORTAR", 59: "MOD_SWITCHTEAM",
                    60: "MOD_SHOVE", 63: "MOD_MORTAR2", 64: "MOD_BAZOOKA", 65: "MOD_BACKSTAB", 66: "MOD_MP34"}
        for number, name in expected.items():
            self.assertEqual(mod.MEANS_OF_DEATH[number], name, number)

    def test_enum_is_contiguous_and_complete(self):
        self.assertEqual(sorted(mod.MEANS_OF_DEATH), list(range(mod.MOD_NUM_MODS)))
        self.assertEqual(mod.MOD_NUM_MODS, 67)
        self.assertEqual(len(set(mod.MEANS_OF_DEATH.values())), mod.MOD_NUM_MODS)
        self.assertEqual(set(mod.CAUSES), set(mod.MEANS_OF_DEATH.values()))


class MappingTests(unittest.TestCase):
    def cause(self, name):
        number = {v: k for k, v in mod.MEANS_OF_DEATH.items()}[name]
        return mod.describe(number)

    def test_plain_causes_and_categories(self):
        expect = {
            "MOD_FLAMETHROWER": ("flamethrower", "fire"), "MOD_ARTY": ("artillery", "artillery"),
            "MOD_AIRSTRIKE": ("airstrike", "airstrike"), "MOD_MORTAR": ("mortar", "artillery"),
            "MOD_MORTAR2": ("mortar", "artillery"), "MOD_MAPMORTAR_SPLASH": ("mortar", "artillery"),
            "MOD_PANZERFAUST": ("Panzerfaust", "explosive"), "MOD_LANDMINE": ("landmine", "explosive"),
            "MOD_DYNAMITE": ("dynamite", "explosive"), "MOD_SATCHEL": ("satchel", "explosive"),
            "MOD_GRENADE_PINEAPPLE": ("grenade", "explosive"), "MOD_KNIFE": ("knife", "melee"),
            "MOD_FALLING": ("falling", "environment"), "MOD_WATER": ("drowning", "environment"),
            "MOD_CRUSH": ("crushed", "environment"),
            "MOD_CRUSH_CONSTRUCTIONDEATH": ("crushed by construction", "environment"),
            "MOD_SUICIDE": ("suicide", "self"), "MOD_THOMPSON": ("Thompson", "bullet"),
        }
        for name, pair in expect.items():
            got = self.cause(name)
            self.assertEqual((got.cause, got.category), pair, name)

    def test_every_cause_is_plain_language_in_a_known_category(self):
        for name, cause in mod.CAUSES.items():
            self.assertIn(cause.category, CATEGORIES, name)
            self.assertNotIn("MOD", cause.cause, name)
            self.assertFalse(cause.cause.isdigit(), name)                 # never a bare engine number
            self.assertTrue(cause.cause.strip(), name)

    def test_notable_repeat_and_bookkeeping_flags(self):
        self.assertEqual({n for n, c in mod.CAUSES.items() if c.notable}, {"MOD_FLAMETHROWER", "MOD_BACKSTAB"})
        self.assertEqual({n for n, c in mod.CAUSES.items() if c.repeats},
                         {"MOD_ARTY", "MOD_AIRSTRIKE", "MOD_MORTAR", "MOD_MORTAR2", "MOD_MAPMORTAR",
                          "MOD_MAPMORTAR_SPLASH", "MOD_LANDMINE"})
        self.assertEqual({n for n, c in mod.CAUSES.items() if not c.fight}, {"MOD_SWITCHTEAM", "MOD_SWAP_PLACES"})

    def test_unmapped_or_malformed_numbers_never_crash(self):
        for raw in (-1, 67, 999, None, "x", "", 3.5j, object()):
            got = mod.describe(raw)
            self.assertEqual((got.cause, got.category), ("unknown", "unknown"), repr(raw))
        self.assertEqual(mod.describe("17").cause, "flamethrower")

    def test_world_killer(self):
        self.assertTrue(mod.is_world(mod.WORLD_KILLER))
        self.assertTrue(mod.is_world(-1))
        self.assertTrue(mod.is_world(None))
        self.assertFalse(mod.is_world(0))
        self.assertFalse(mod.is_world(63))


class TrackerFeedTests(unittest.TestCase):
    """The ET table drives the generic tracker to the right generic triggers."""

    def obit(self, number, **kw):
        cause = mod.describe(number)
        return Obituary(cause=cause.cause, cause_category=cause.category, notable=cause.notable,
                        repeats=cause.repeats, victim="Hikari", victim_team="Allies", victim_is_player=True, **kw)

    def test_roasted_artillery_again_and_falling(self):
        tr = CombatTracker()
        self.assertEqual(tr.record(self.obit(17, killer="[BOT]Morgan", killer_team="Axis")).trigger, "notable_cause")
        self.assertEqual(tr.record(self.obit(26)).triggers, ())
        r = tr.record(self.obit(26))
        self.assertEqual(r.trigger, "repeat_cause")
        self.assertEqual(r.bits["deaths_by_cause"]["artillery"], 2)
        self.assertEqual(tr.record(self.obit(32)).trigger, "environment_death")
        tr.reset()
        tr.record(self.obit(19))                                  # map mortar and a player mortar
        self.assertIn("repeat_cause", tr.record(self.obit(63)).triggers)
        tr.reset()
        tr.record(self.obit(15))                                  # Panzerfaust does not "repeat"
        self.assertNotIn("repeat_cause", tr.record(self.obit(15)).triggers)
        for result in (tr.record(self.obit(n)) for n in mod.MEANS_OF_DEATH):
            self.assertLessEqual(set(result.triggers), set(GENERIC_TRIGGERS))


if __name__ == "__main__":
    unittest.main()
