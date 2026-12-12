"""ET telemetry log -> match_state combat entries (killer, victim, teams), and the Lua line that feeds it."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.match_context import clean_player_name, match_context, match_state  # noqa: E402

LUA = ROOT / "scripts" / "streaming" / "match_telemetry.lua"
POSITION = "player_position time={t} slot=3 x=1.0 y=2.0 z=3.0 health=55 class=2 latch=2 round_left=300 team=2 map=goldrush"


def _state(*lines: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "etconsole.log"
        log.write_text("".join(f"{t} HIKARI_EVENT {body}\n" for t, body in lines), encoding="ascii")
        return match_state(log, map_name="goldrush")


class CombatParsingTests(unittest.TestCase):
    def test_new_line_keeps_killer_victim_and_teams(self):
        st = _state((1000, POSITION.format(t=1000)),
                    (1500, "combat slot=3 victim=3 killer=7 means=17 seq=1 victim_team=2 killer_team=1 "
                           "victim_name=Hikari killer_name=[BOT]Morgan"),
                    (1800, "combat slot=3 victim=9 killer=3 means=26 seq=2 victim_team=1 killer_team=2 "
                           "victim_name=Big%20Boss%3D1 killer_name=Hikari"))
        died, elim = st["recent_combat"]
        self.assertEqual(died["event"], "died")
        self.assertEqual((died["killer"], died["victim"]), ("[BOT]Morgan", "Hikari"))
        self.assertEqual((died["killer_team"], died["victim_team"]), ("Axis", "Allies"))
        self.assertEqual((died["self_inflicted"], died["by_world"]), (False, False))
        self.assertEqual((died["seq"], died["victim_slot"], died["killer_slot"]), (1, 3, 7))
        self.assertEqual(died["cause_code"], 17)
        self.assertEqual(elim["event"], "eliminated an opponent")
        self.assertEqual((elim["killer"], elim["victim"], elim["victim_team"]), ("Hikari", "Big Boss=1", "Axis"))
        self.assertEqual(st["health"], 0)                   # the death is newer than the last sample
        self.assertEqual(st["health_time_ms"], 1000)        # real position sample timestamp, not combat time

    def test_world_and_self_kills(self):
        st = _state((1000, POSITION.format(t=1000)),
                    (1200, "combat slot=3 victim=3 killer=1022 means=32 victim_team=2 killer_team=-1 "
                           "victim_name=Hikari killer_name="),
                    (1300, "combat slot=3 victim=3 killer=3 means=4 victim_team=2 killer_team=2 "
                           "victim_name=Hikari killer_name=Hikari"))
        world, own = st["recent_combat"]
        self.assertTrue(world["by_world"])
        self.assertIsNone(world["killer"])
        self.assertIsNone(world["killer_team"])
        self.assertTrue(own["self_inflicted"])
        self.assertFalse(own["by_world"])

    def test_legacy_line_parses_exactly_as_before_plus_derived_flags(self):
        st = _state((1000, POSITION.format(t=1000)), (1100, "combat slot=3 victim=8 killer=3 means=8"))
        (item,) = st["recent_combat"]
        self.assertEqual({k: item[k] for k in ("event", "cause_code", "match_time_ms")},
                         {"event": "eliminated an opponent", "cause_code": 8, "match_time_ms": 1100})
        self.assertNotIn("victim", item)
        self.assertNotIn("killer_team", item)
        self.assertNotIn("killer", item)                     # unknown, not "nobody"

    def test_numeric_looking_names_do_not_disturb_the_numbers(self):
        st = _state((1000, POSITION.format(t=1000)),
                    (1100, "combat slot=3 victim=8 killer=3 means=8 victim_team=1 killer_team=2 "
                           "victim_name=1337 killer_name=Hikari"))
        (item,) = st["recent_combat"]
        self.assertEqual((item["victim"], item["cause_code"], item["event"]), ("1337", 8, "eliminated an opponent"))

    def test_unterminated_trailing_line_is_ignored_until_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "etconsole.log"
            base = f"1000 HIKARI_EVENT {POSITION.format(t=1000)}\n"
            partial = "1500 HIKARI_EVENT combat slot=3 victim=3 killer=7 means=17 seq=1 victim_team=2 killer_team=1 victim_name=Hikari killer_name=Mor"
            log.write_text(base + partial, encoding="ascii")
            st1 = match_state(log, map_name="goldrush")
            self.assertEqual(st1["recent_combat"], [])
            log.write_text(base + partial + "gan\n", encoding="ascii")
            st2 = match_state(log, map_name="goldrush")
            self.assertEqual(len(st2["recent_combat"]), 1)
            self.assertEqual(st2["recent_combat"][0]["killer"], "Morgan")

    def test_more_than_six_kills_in_one_frame_keeps_all_in_combat_events(self):
        lines = [(1000, POSITION.format(t=1000))]
        for i in range(7):
            lines.append((1200, f"combat slot=3 victim={10 + i} killer=3 means=4 boot=5000 seq={i + 1} "
                                f"victim_team=1 killer_team=2 victim_name=Bot killer_name=Hikari"))
        st = _state(*lines)
        self.assertEqual(len(st["recent_combat"]), 6)
        self.assertEqual(len(st["combat_events"]), 7)
        self.assertEqual([e["seq"] for e in st["combat_events"]], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([e["boot"] for e in st["combat_events"]], [5000] * 7)

    def test_64k_seek_keeps_complete_record_at_newline_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "etconsole.log"
            first = f"1000 HIKARI_EVENT {POSITION.format(t=1000)}\n"
            combat = "1200 HIKARI_EVENT combat slot=3 victim=8 killer=3 means=8 boot=99 seq=1 victim_team=1 killer_team=2 victim_name=A killer_name=Hikari\n"
            # Pad after `combat` so `combat` starts at exact offset (length - 65536), preceded by '\n'.
            pad_line = "x" * 99 + "\n"
            tail_body = combat + first + pad_line * 652
            rem = 65536 - len(tail_body.encode("ascii"))
            self.assertGreater(rem, 0)
            tail_body = combat + first + ("y" * (rem - 1) + "\n") + pad_line * 652
            self.assertEqual(len(tail_body.encode("ascii")), 65536)
            prefix = "earlier log line\n"
            log.write_bytes((prefix + tail_body).encode("ascii"))
            st = match_state(log, map_name="goldrush")
            self.assertEqual(len(st["recent_combat"]), 1)
            self.assertEqual(st["recent_combat"][0]["seq"], 1)

            # Without a preceding newline, the partial line at seek start IS discarded.
            log.write_bytes(("earlier log line without newline" + tail_body).encode("ascii"))
            st2 = match_state(log, map_name="goldrush")
            self.assertEqual(st2["recent_combat"], [])

    def test_mod_switchteam_does_not_mark_living_player_dead(self):
        st = _state(
            (1000, POSITION.format(t=1000)),
            (1200, "combat slot=3 victim=3 killer=3 means=59 boot=10 seq=1 victim_team=2 killer_team=2 "
                   "victim_name=Hikari killer_name=Hikari"),
        )
        self.assertEqual(st["health"], 55)
        self.assertTrue(st["alive"])

    def test_ordered_health_samples_and_standalone_match_context_allowlist(self):
        import json as _json
        import os as _os
        from unittest.mock import patch

        lines = [
            (1000, POSITION.format(t=1000).replace("health=55", "health=15")),
            (2000, POSITION.format(t=2000).replace("health=55", "health=45")),
            (3000, "combat slot=3 victim=8 killer=3 means=8 boot=77 seq=1 victim_team=1 killer_team=2 "
                   "victim_name=Bot killer_name=Hikari"),
            (3100, "voice boot=77 seq=2 slot=5 team=2 self=0 scope=team macro=Hi speaker=Bot text="),
            (3200, "announce boot=77 seq=3 kind=objective text=Gold%20stolen"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "etconsole.log"
            log.write_text("".join(f"{t} HIKARI_EVENT {body}\n" for t, body in lines), encoding="ascii")
            st = match_state(log, map_name="goldrush")
            self.assertEqual([(s["match_time_ms"], s["health"]) for s in st["health_samples"]], [(1000, 15), (2000, 45)])
            with patch.dict(_os.environ, {"HIKARI_GAME_LOG": str(log)}):
                rendered = match_context()
            payload = _json.loads(rendered.removeprefix("Live game observations (data): "))
            for private_key in ("combat_events", "recent_combat", "health_samples", "health_time_ms",
                                "position", "round_seed", "recent_voice", "recent_announces",
                                "seq", "boot", "victim_slot", "killer_slot", "cause_code"):
                self.assertNotIn(private_key, payload)
                self.assertNotIn(f'"{private_key}"', rendered)
            self.assertEqual(payload["health"], 45)
            self.assertEqual(payload["map"], "Gold Rush")


class NameCleaningTests(unittest.TestCase):
    def test_decoding_bounds_and_no_double_color_strip(self):
        # Lua strips ET color codes once ("^^1Ace" -> "^Ace"); Python decodes and preserves "^Ace".
        self.assertEqual(clean_player_name("^Ace"), "^Ace")
        self.assertEqual(clean_player_name("x^ y"), "x^ y")
        self.assertEqual(clean_player_name("Big%20Boss%25"), "Big Boss%")
        self.assertEqual(clean_player_name("tab%09bell%07"), "tabbell")
        self.assertEqual(clean_player_name("  "), "")
        self.assertEqual(len(clean_player_name("n" * 80)), 36)


class LuaContractTests(unittest.TestCase):
    """The Lua cannot run here (no ET server or Lua interpreter); check the line it prints statically."""

    def setUp(self):
        self.text = LUA.read_text(encoding="utf-8")
        body = re.search(r"function et_Obituary\(.*?\nend", self.text, re.S)
        self.assertIsNotNone(body)
        self.body = body.group(0)

    def test_obituary_keeps_legacy_fields_first_and_adds_people(self):
        fmt = re.search(r'fact\("combat", \("([^"]+)"\)', self.body).group(1)
        self.assertTrue(fmt.startswith("slot=%d victim=%d killer=%d means=%d "), fmt)
        self.assertTrue(fmt.endswith("victim_name=%s killer_name=%s"), fmt)
        self.assertIn("victim_team=%d killer_team=%d", fmt)
        self.assertIn("nameField(victim), nameField(killer)", self.body)

    def test_names_are_cleaned_and_encoded_in_lua(self):
        self.assertIn("local function cleanName(name)", self.text)
        self.assertIn('name:gsub("[%%%s=]"', self.text)               # space, "%" and "=" are percent-encoded
        self.assertIn("c == 94 and nxt ~= nil and nxt ~= 94", self.text)  # "^" + non-"^" char = color code


if __name__ == "__main__":
    unittest.main()
