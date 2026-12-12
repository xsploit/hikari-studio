"""Offline tests for scripts/streaming: game watchdog helpers, Omni-Bot adapter installer, config hygiene.

Synthetic pk3/nav/Omni-Bot stub files only; no game, OBS, Studio or network.

    python tests/test_streaming_tools.py
"""
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import zipfile

STREAMING = Path(__file__).resolve().parent.parent / "scripts" / "streaming"
sys.path.insert(0, str(STREAMING))
sys.path.insert(0, str(STREAMING / "omnibot"))

import game_watchdog  # noqa: E402
import install_omnibot_adapters as adapters  # noqa: E402


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.install = self.root / "ETLegacy"
        self.nav = self.root / "omni-bot" / "et" / "nav"
        (self.install / "etmain").mkdir(parents=True)
        (self.install / "legacy").mkdir()
        self.nav.mkdir(parents=True)

    def tearDown(self):
        self.temporary.cleanup()

    def maps(self, names, nav=None):
        with zipfile.ZipFile(self.install / "etmain" / "pak0.pk3", "w") as pak:
            for name in names:
                pak.writestr(f"maps/{name}.bsp", b"")
        for name in names if nav is None else nav:
            (self.nav / f"{name}.way").write_bytes(b"")
            (self.nav / f"{name}.gm").write_bytes(b"")

    def test_rotation_keeps_only_maps_with_bsp_and_nav(self):
        self.maps(["goldrush", "oasis", "radar"], nav=["goldrush", "radar", "battery"])
        self.assertEqual(game_watchdog.installed_rotation(self.install, self.nav), ("goldrush", "radar"))

    def test_rotation_requires_gold_rush(self):
        self.maps(["oasis"])
        with self.assertRaisesRegex(RuntimeError, "goldrush"):
            game_watchdog.installed_rotation(self.install, self.nav)

    def test_match_refuses_omnibot_without_hikari_adapters(self):
        self.maps(["goldrush"])
        with self.assertRaisesRegex(RuntimeError, "install_omnibot_adapters"):
            game_watchdog.Match(27999, self.root / "state", omnibot=self.root / "omni-bot", install=self.install)

    def make_match(self, *maps):
        self.maps(maps)
        scripts = self.root / "omni-bot" / "et" / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "hikari_game_plugin.gm").write_text("", encoding="ascii")
        return game_watchdog.Match(27999, self.root / "state", omnibot=self.root / "omni-bot",
                                   install=self.install)

    def test_match_writes_isolated_server_config_and_telemetry(self):
        match = self.make_match("goldrush", "oasis")
        config = match.config.read_text(encoding="ascii")
        self.assertIn('set match_goldrush "map goldrush ; set nextmap vstr match_oasis"', config)
        self.assertIn('set match_oasis "map oasis ; set nextmap vstr match_goldrush"', config)
        self.assertIn(match.secret, config)
        self.assertIn("HIKARI_EVENT", match.telemetry.read_text(encoding="utf-8"))

    @patch.object(game_watchdog, "status", return_value=None)
    def test_repeated_radar_failure_advances_even_before_startup_is_visible(self, _status):
        match = self.make_match("goldrush", "radar", "fueldump")
        with patch.object(match, "spawn", return_value=Mock(poll=Mock(return_value=11))) as spawn:
            match.launch_server("radar")
            self.assertEqual(match.tick()["phase"], "restarting")
            self.assertEqual(match.tick()["phase"], "restarting")
        self.assertEqual([call.args[1][-1] for call in spawn.call_args_list],
                         ["radar", "radar", "fueldump"])

    @patch.object(game_watchdog, "status", return_value=None)
    def test_intermission_crash_advances_without_repeating_the_completed_map(self, _status):
        match = self.make_match("goldrush", "radar", "fueldump")
        with patch.object(match, "spawn", return_value=Mock(poll=Mock(return_value=11))) as spawn:
            match.launch_server("radar")
            match.map = "radar"
            match.intermission_since = time.monotonic()
            self.assertEqual(match.tick()["phase"], "restarting")
        self.assertEqual([call.args[1][-1] for call in spawn.call_args_list], ["radar", "fueldump"])

    @patch.object(game_watchdog.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True)
    @patch.object(game_watchdog.subprocess, "Popen")
    def test_server_owns_hidden_console_and_observer_still_logs(self, popen):
        match = self.make_match("goldrush")
        match.spawn("etlded.exe", [], "game-server")
        popen.assert_called_once_with([str(self.install / "etlded.exe")], cwd=self.install,
                                      creationflags=game_watchdog.subprocess.CREATE_NO_WINDOW)
        match.spawn("etl.exe", [], "game-observer")
        self.assertEqual(popen.call_args.kwargs["stdout"].name, str(match.state_dir / "game-observer.log"))
        self.assertEqual(popen.call_args.kwargs["stderr"], game_watchdog.subprocess.STDOUT)

    def test_telemetry_needs_current_map_and_fresh_samples(self):
        match = object.__new__(game_watchdog.Match)
        match.server_log = self.root / "etconsole.log"
        match.use_observer, match.last_telemetry_sample, match.last_telemetry_at = True, None, 0.0
        self.assertEqual(match.game_telemetry("goldrush"), (False, None))
        match.server_log.write_bytes(
            b"100 HIKARI_EVENT map_state time=100 map=goldrush state=0\n"
            b"101 HIKARI_EVENT player_position time=101 slot=3\n"
            b"102 HIKARI_EVENT spectator_follow observer=4 target=3\n")
        self.assertEqual(match.game_telemetry("goldrush"), (True, 0))
        self.assertEqual(match.game_telemetry("oasis"), (True, None))
        match.last_telemetry_at = time.monotonic() - 13
        self.assertEqual(match.game_telemetry("goldrush"), (False, 0))


def stock_tree(root, crlf=True):
    """Minimal stand-ins for the stock Omni-Bot files: just the anchor lines the installer needs."""
    files = {
        "et/scripts/et_autoexec.gm": 'ExecScript("commands.gm");\nExecScript("et_commands.gm");\n'
                                     'ExecScript("server_manager.gm");\n',
        "et/scripts/def_bot.gm": "// Default ET Bot Profile\n\n// this.ProfileSkill = 3;\n\n"
                                 "// this.moveskill = 3;\n",
        "et/scripts/goals/goal_watchforprojectile.gm": "".join(old for old, _new in adapters.HOOKS[2][2]),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("ascii"))
    return {name: (root / name).read_bytes() for name in files}


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_install_is_idempotent_preserves_line_endings_and_uninstalls(self):
        original = stock_tree(self.root)
        written = adapters.install(self.root)
        self.assertTrue(written)
        self.assertEqual(adapters.plan(self.root), [])
        self.assertEqual(adapters.install(self.root), [])
        scripts = self.root / "et" / "scripts"
        autoexec = (scripts / "et_autoexec.gm").read_bytes()
        self.assertIn(b'ExecScript("et_commands.gm");\r\nExecScript("hikari_game_plugin.gm");\r\n', autoexec)
        self.assertEqual(autoexec.count(b"hikari_game_plugin"), 1)
        profile = (scripts / "hikari_bot.gm").read_text(encoding="ascii")
        self.assertIn("this.ProfileSkill = HikariSkill.aim;", profile)
        self.assertIn("HIKARI_PROFILE_LOADED", profile)
        self.assertIn(b"hikariArty", (scripts / "goals" / "goal_watchforprojectile.gm").read_bytes())
        self.assertIn('Commands["hikari_add"]', (scripts / "hikari_game_plugin.gm").read_text(encoding="ascii"))
        self.assertTrue((scripts / "goals" / "goal_hikari_detour.gm").is_file())
        self.assertTrue((scripts / "et_autoexec.gm.hikari-backup").is_file())
        self.assertEqual((scripts / "def_bot.gm").read_bytes(), original["et/scripts/def_bot.gm"])

        adapters.uninstall(self.root)
        for name, data in original.items():
            self.assertEqual((self.root / name).read_bytes(), data, name)
        leftovers = {path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(leftovers, set(original))

    def test_existing_hook_is_recognized_without_duplicate(self):
        stock_tree(self.root, crlf=False)
        autoexec = self.root / "et" / "scripts" / "et_autoexec.gm"
        autoexec.write_text(autoexec.read_text().replace(
            'ExecScript("et_commands.gm");\n', 'ExecScript("et_commands.gm");\nExecScript("hikari_game_plugin.gm");\n'))
        adapters.install(self.root)
        self.assertEqual(autoexec.read_text().count("hikari_game_plugin"), 1)
        self.assertFalse(autoexec.with_name("et_autoexec.gm.hikari-backup").exists())

    def test_unknown_omnibot_version_fails_closed_without_writes(self):
        original = stock_tree(self.root)
        goal = self.root / "et" / "scripts" / "goals" / "goal_watchforprojectile.gm"
        goal.write_bytes(b"// changed upstream\r\n")
        with self.assertRaisesRegex(adapters.InstallError, "anchor"):
            adapters.install(self.root)
        files = {path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(files, set(original))
        self.assertEqual((self.root / "et/scripts/et_autoexec.gm").read_bytes(), original["et/scripts/et_autoexec.gm"])

    def test_rejects_folder_that_is_not_omnibot(self):
        with self.assertRaisesRegex(adapters.InstallError, "not an Omni-Bot install"):
            adapters.plan(self.root)
        self.assertEqual(adapters.main(["--omnibot-path", str(self.root), "--check"]), 2)


class HygieneTests(unittest.TestCase):
    def test_no_personal_paths_credentials_or_vendor_binaries_ship(self):
        personal = re.compile(r"(?i)[a-z]:[\\/]+users[\\/]|\.gemini|antigravity|live_\d+_|oauth:")
        for path in STREAMING.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            self.assertIn(path.suffix, {".py", ".lua", ".gm", ".json", ".md", ""}, path)
            self.assertIsNone(personal.search(path.read_text(encoding="utf-8")), path)
        vendor = {"def_bot.gm", "et_autoexec.gm", "commands.gm", "goal_watchforprojectile.gm", "hikari_bot.gm"}
        self.assertFalse(vendor & {path.name for path in (STREAMING / "omnibot").rglob("*")})

    def test_examples_carry_no_real_channel_id(self):
        for path in (STREAMING / "examples").glob("*.json"):
            self.assertIsNone(re.search(r'"\d{5,}"', path.read_text(encoding="utf-8")), path)


if __name__ == "__main__":
    unittest.main()
