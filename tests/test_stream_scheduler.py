"""Offline tests for scripts/streaming/stream_scheduler.py: mock OBS, no sockets, no processes.

    python -m pytest tests/test_stream_scheduler.py
"""
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

STREAMING = Path(__file__).resolve().parent.parent / "scripts" / "streaming"
sys.path.insert(0, str(STREAMING))

import stream_scheduler  # noqa: E402
from stream_scheduler import (  # noqa: E402
    ObsError, SchedulerError, build_task_xml, expand, main, ready, reconcile, utc_now, validate,
)


class MockObs:
    def __init__(self):
        self.active = False
        self.reconnecting = False
        self.duration = 0
        self.delay = False
        self.calls = []
        self.scene = "Gold Rush Live"
        self.sources = ["ET Legacy - Game"]
        self.service = {"service": "Twitch", "key": "fake"}

    def call(self, request, **data):
        self.calls.append(request)
        if request in {"GetStreamStatus", "GetRecordStatus"}:
            return dict(outputActive=self.active, outputReconnecting=self.reconnecting,
                        outputDuration=self.duration)
        if request in {"StartStream", "StartRecord"}:
            self.active = not self.delay
            return {}
        if request in {"StopStream", "StopRecord"}:
            self.active = self.reconnecting = False
            return {}
        if request == "GetProfileList":
            return {"currentProfileName": "Untitled"}
        if request == "GetSceneCollectionList":
            return {"currentSceneCollectionName": "Hikari Gold Rush"}
        if request == "GetCurrentProgramScene":
            return {"sceneName": self.scene}
        if request == "GetSceneList":
            return {"scenes": [{"sceneName": "Gold Rush Live"}, {"sceneName": "Hikari Reconnecting"}]}
        if request == "SetCurrentProgramScene":
            self.scene = data["sceneName"]
            return {}
        if request == "GetSceneItemList":
            return {"sceneItems": [
                dict(sourceName=source, sceneItemEnabled=True) for source in self.sources
            ]}
        if request == "GetStreamServiceSettings":
            return {"streamServiceSettings": self.service}
        raise AssertionError(request)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.now = utc_now()
        self.end = self.now + timedelta(minutes=6)
        self.config = dict(profile="Untitled", collection="Hikari Gold Rush", scene="Gold Rush Live",
                           required_sources=["ET Legacy - Game"], ready_file="game-ready.json",
                           expected_service="Twitch")
        self.obs = MockObs()
        self.state = {}

    def tick(self, offset=0, game_ready=True, mode="stream"):
        now = self.now + timedelta(seconds=offset)
        with patch("stream_scheduler.utc_now", return_value=now):
            return reconcile(self.obs, self.config, self.state, lambda: None, mode=mode, now=now,
                             start=self.now, end=self.end, game_ready=game_ready)

    def test_starts_and_stops_only_inside_window(self):
        self.assertEqual(self.tick(-1), "waiting")
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 2000
        self.assertEqual(self.tick(2), "owned")
        self.obs.duration = 360000
        self.assertEqual(self.tick(360), "stopping")
        self.assertEqual(self.tick(362), "ended")
        self.assertEqual(self.obs.calls.count("StartStream"), 1)
        self.assertEqual(self.obs.calls.count("StopStream"), 1)

    def test_does_not_adopt_or_stop_manual_stream(self):
        self.obs.active = True
        self.assertEqual(self.tick(), "manual")
        self.assertEqual(self.tick(360), "unowned_at_end")
        self.assertNotIn("StopStream", self.obs.calls)
        self.assertNotIn("StartStream", self.obs.calls)

    def test_does_not_stop_replacement_manual_stream(self):
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 2000
        self.assertEqual(self.tick(2), "owned")
        self.obs.duration = 10000
        self.assertEqual(self.tick(360), "unowned_at_end")
        self.assertNotIn("StopStream", self.obs.calls)

    def test_waits_for_game_and_skips_missed_start(self):
        self.assertEqual(self.tick(game_ready=False), "game_wait")
        self.assertEqual(self.tick(121), "missed")
        self.assertNotIn("StartStream", self.obs.calls)

    def test_retries_without_restarting_obs_native_reconnect(self):
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 2000
        self.assertEqual(self.tick(2), "owned")
        self.obs.reconnecting, self.obs.active = True, False
        self.obs.duration = 130000
        self.assertEqual(self.tick(130), "owned")
        self.obs.reconnecting = False
        self.assertEqual(self.tick(132, game_ready=False), "game_wait")
        self.assertEqual(self.tick(136), "starting")
        self.assertEqual(self.obs.calls.count("StartStream"), 2)

    def test_waits_for_delayed_start_ack_without_duplicate(self):
        self.obs.delay = True
        self.assertEqual(self.tick(), "starting")
        self.assertEqual(self.tick(2), "starting")
        self.obs.active, self.obs.duration = True, 2000
        self.assertEqual(self.tick(7), "owned")
        self.assertEqual(self.obs.calls.count("StartStream"), 1)

    def test_stops_owned_output_after_frame_duration_drifts(self):
        self.end = self.now + timedelta(seconds=34)
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 2000
        for offset in (2, 12, 22, 32):
            self.assertEqual(self.tick(offset), "owned")
        self.assertEqual(self.tick(34), "stopping")
        self.assertEqual(self.tick(36), "ended")

    def test_multitrack_duration_keeps_the_same_output_through_shutdown(self):
        self.assertEqual(self.tick(), "starting")
        for offset in range(6, 360, 2):
            self.obs.duration = (offset - 1) * 3500
            self.assertEqual(self.tick(offset), "owned")
        self.obs.duration += 7000
        self.assertEqual(self.tick(360), "stopping")

    def test_replacement_during_first_seconds_is_not_ours(self):
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 3500
        self.assertEqual(self.tick(2), "owned")
        self.obs.duration = 200
        self.assertEqual(self.tick(4), "manual")
        self.obs.duration = 7200
        self.assertEqual(self.tick(6), "manual")
        self.assertEqual(self.tick(360), "unowned_at_end")
        self.assertNotIn("StopStream", self.obs.calls)

    def test_stops_output_that_activates_after_deadline(self):
        self.end = self.now + timedelta(seconds=10)
        self.obs.delay = True
        self.assertEqual(self.tick(), "starting")
        self.assertEqual(self.tick(10), "ending_pending_start")
        self.obs.active = True
        self.assertEqual(self.tick(12), "stopping")
        self.assertEqual(self.tick(14), "ended")

    def test_does_not_start_without_required_scene_source(self):
        self.obs.sources = []
        with self.assertRaisesRegex(ObsError, "Missing enabled OBS sources"):
            self.tick()
        self.assertNotIn("StartStream", self.obs.calls)

    def test_switches_only_owned_output_to_fallback_and_back(self):
        self.config["fallback_scene"] = "Hikari Reconnecting"
        self.assertEqual(self.tick(), "starting")
        self.obs.duration = 2000
        self.assertEqual(self.tick(2, game_ready=False), "owned")
        self.assertEqual(self.obs.scene, "Gold Rush Live")
        self.obs.duration = 6000
        self.assertEqual(self.tick(6, game_ready=False), "owned")
        self.assertEqual(self.obs.scene, "Hikari Reconnecting")
        self.obs.duration = 8000
        self.assertEqual(self.tick(8), "owned")
        self.assertEqual(self.obs.scene, "Gold Rush Live")

    def test_does_not_change_manual_program_scene_when_game_is_down(self):
        self.config["fallback_scene"] = "Hikari Reconnecting"
        self.obs.active = True
        self.assertEqual(self.tick(game_ready=False), "manual")
        self.assertEqual(self.tick(10, game_ready=False), "manual")
        self.assertNotIn("SetCurrentProgramScene", self.obs.calls)

    def test_prepares_program_scene_and_starts_local_record_only(self):
        self.obs.scene, self.obs.service = "Test", {}
        self.assertEqual(self.tick(mode="record"), "starting")
        self.assertIn("SetCurrentProgramScene", self.obs.calls)
        self.assertIn("StartRecord", self.obs.calls)
        self.assertNotIn("StartStream", self.obs.calls)

    def test_live_start_checks_service_before_request(self):
        self.obs.service = {}
        with self.assertRaisesRegex(ObsError, "needs a stream key"):
            self.tick()
        self.assertNotIn("StartStream", self.obs.calls)

    def test_live_start_rejects_a_different_twitch_broadcaster(self):
        self.config["expected_twitch_broadcaster_id"] = "123"
        self.obs.service["key"] = "live_456_fake"
        with self.assertRaisesRegex(ObsError, "different Twitch broadcaster"):
            self.tick()
        self.assertNotIn("StartStream", self.obs.calls)
        self.obs.service["key"] = "live_123_fake"
        self.assertEqual(self.tick(), "starting")

    def test_ready_marker_must_be_fresh_and_true(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / self.config["ready_file"]
            self.assertFalse(ready(self.config, root, self.now))
            marker.write_text(json.dumps({"ready": True}))
            stamp = self.now.timestamp() - 1
            os.utime(marker, (stamp, stamp))
            self.assertTrue(ready(self.config, root, self.now))
            self.assertFalse(ready(self.config, root, self.now + timedelta(seconds=16)))

    def test_accepts_only_explicit_offset_and_task_runs_in_interactive_session(self):
        self.config["start"] = "2026-12-09T09:00:00"
        with self.assertRaisesRegex(SchedulerError, "explicit time offset"):
            validate(self.config, timed=True)
        self.config["start"] = "2026-12-09T09:00:00-05:00"
        validate(self.config, timed=True)
        root = ET.fromstring(build_task_xml(Path("test.json"), self.config, "test-user"))
        ns = {"ts": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
        self.assertEqual(root.findtext(".//ts:LogonType", namespaces=ns), "InteractiveToken")
        self.assertEqual(root.findtext(".//ts:MultipleInstancesPolicy", namespaces=ns), "IgnoreNew")
        self.assertTrue(root.findtext(".//ts:Arguments", namespaces=ns).endswith("run --record"))
        live = ET.fromstring(build_task_xml(Path("test.json"), self.config, "test-user", "stream"))
        self.assertTrue(live.findtext(".//ts:Arguments", namespaces=ns).endswith("run --live"))

    def test_live_requires_named_service_and_twitch_channel(self):
        del self.config["expected_service"]
        validate(self.config, timed=False)
        with self.assertRaisesRegex(SchedulerError, "expected_service"):
            validate(self.config, timed=False, live=True)
        self.config["expected_service"] = "Twitch"
        with self.assertRaisesRegex(SchedulerError, "expected_twitch_broadcaster_id"):
            validate(self.config, timed=False, live=True)
        self.config["expected_twitch_broadcaster_id"] = "REPLACE_WITH_NUMERIC_CHANNEL_ID"
        with self.assertRaisesRegex(SchedulerError, "expected_twitch_broadcaster_id"):
            validate(self.config, timed=False, live=True)
        self.config["expected_twitch_broadcaster_id"] = "123"
        validate(self.config, timed=False, live=True)

    def test_live_start_refuses_without_configured_service(self):
        del self.config["expected_service"]
        with self.assertRaisesRegex(ObsError, "expected_service"):
            self.tick()
        self.assertNotIn("StartStream", self.obs.calls)

    def test_avatar_url_must_be_loopback_obs_page_on_any_port(self):
        for url in ("http://127.0.0.1:8800/obs", "http://localhost:9900/obs?voice=1"):
            validate({**self.config, "avatar_url": url}, timed=False)
        for url in ("http://192.168.1.5:8800/obs", "http://127.0.0.1/obs", "https://127.0.0.1:8800/obs",
                    "http://127.0.0.1:8800/", "http://127.0.0.1:8800/obs?x=1",
                    "http://fixture@127.0.0.1:8800/obs?voice=1"):
            with self.assertRaises(SchedulerError, msg=url):
                validate({**self.config, "avatar_url": url}, timed=False)

    def test_managed_studio_gets_avatar_port_and_watchdog_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            studio = stream_scheduler.Studio({
                **self.config, "studio_directory": "{repo}", "watchdog": ["fixture"],
                "avatar_url": "http://localhost:9900/obs?voice=1", "game_port": 27970,
            }, root)
            with (
                patch.object(stream_scheduler.socket, "create_connection", side_effect=OSError) as connect,
                patch.object(stream_scheduler.subprocess, "Popen") as spawn,
            ):
                studio.start_if_needed()
            connect.assert_called_once_with(("127.0.0.1", 9900), timeout=1)
            env = spawn.call_args.kwargs["env"]
            self.assertEqual(env["HIKARI_PORT"], "9900")
            self.assertEqual(env["HIKARI_GAME_PORT"], "27970")
            self.assertEqual(Path(env["HIKARI_GAME_LOG"]), root.resolve() / "match-server" / "legacy" / "etconsole.log")

    def test_placeholders_expand_to_this_checkout(self):
        argv = expand(["{python}", "{scripts}/game_watchdog.py", "--port", 1])
        self.assertEqual(argv[0], sys.executable)
        self.assertTrue(Path(argv[1]).is_file())
        self.assertEqual(argv[3], 1)
        self.assertTrue((Path(expand("{repo}")) / "server.py").is_file())


class GiveUpTests(unittest.TestCase):
    def setUp(self):
        self.t0 = utc_now()

    def at(self, seconds):
        return self.t0 + timedelta(seconds=seconds)

    def test_ends_only_after_five_minutes_of_the_same_outage(self):
        g = stream_scheduler.GiveUp({})
        self.assertIsNone(g.observe(self.at(0), ["game"]))
        self.assertIsNone(g.observe(self.at(299), ["game"]))
        self.assertEqual(g.observe(self.at(300), ["game"]), "game still broken after 5 min")

    def test_a_recovery_resets_the_clock(self):
        g = stream_scheduler.GiveUp({"give_up_seconds": 60})
        g.observe(self.at(0), ["game"])
        self.assertIsNone(g.observe(self.at(50), []))
        self.assertIsNone(g.observe(self.at(100), ["Hikari Studio"]))
        self.assertIsNotNone(g.observe(self.at(161), ["Hikari Studio"]))

    def test_every_problem_seen_during_the_outage_is_named(self):
        g = stream_scheduler.GiveUp({"give_up_seconds": 10})
        g.observe(self.at(0), ["game"])
        self.assertEqual(g.observe(self.at(10), ["Hikari Studio"]), "Hikari Studio, game still broken after 0 min")

    def test_zero_turns_it_off(self):
        g = stream_scheduler.GiveUp({"give_up_seconds": 0})
        self.assertIsNone(g.observe(self.at(0), ["game"]))
        self.assertIsNone(g.observe(self.at(9999), ["game"]))

    def test_problems_name_what_is_down(self):
        self.assertEqual(stream_scheduler.stream_problems(True, True), [])
        self.assertEqual(stream_scheduler.stream_problems(False, False), ["game", "Hikari Studio"])
        self.assertEqual(stream_scheduler.stream_problems(True, True, ["voice"]), ["Hikari's voice"])

    def test_studio_health_is_read_and_a_silent_studio_reports_nothing(self):
        class Resp:
            def __init__(self, status, body):
                self.status, self.body = status, body

            def read(self, _n=-1):
                return self.body

        class Conn:
            reply = Resp(200, b'{"ok": true, "problems": ["voice"]}')

            def __init__(self, *a, **k):
                pass

            def request(self, method, path):
                assert (method, path) == ("GET", "/api/health")

            def getresponse(self):
                if isinstance(self.reply, Exception):
                    raise self.reply
                return self.reply

            def close(self):
                pass

        url = "http://127.0.0.1:8800/obs?voice=1"
        with patch("stream_scheduler.HTTPConnection", Conn):
            self.assertEqual(stream_scheduler.studio_problems(url), ["voice"])
            Conn.reply = Resp(404, b"")
            self.assertEqual(stream_scheduler.studio_problems(url), [])
            Conn.reply = OSError("refused")
            self.assertEqual(stream_scheduler.studio_problems(url), [])
            Conn.reply = Resp(200, b"not json")
            self.assertEqual(stream_scheduler.studio_problems(url), [])
        self.assertEqual(stream_scheduler.studio_problems(""), [])

    def test_notify_writes_the_alert_and_posts_only_to_a_configured_webhook(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch("stream_scheduler.urlopen") as post:
                stream_scheduler.notify({}, root, "ended the stream early: game still broken after 5 min")
                post.assert_not_called()
                self.assertIn("game still broken", json.loads((root / "scheduler-alert.json").read_text())["message"])
                stream_scheduler.notify({"notify_webhook": "https://discord.com/api/webhooks/1/x"}, root, "hi")
                sent = post.call_args.args[0]
                self.assertEqual(sent.full_url, "https://discord.com/api/webhooks/1/x")
                self.assertIn(b"Hikari stream: hi", sent.data)

    def test_a_failing_webhook_never_raises(self):
        with tempfile.TemporaryDirectory() as td, patch("stream_scheduler.urlopen", side_effect=OSError("down")):
            stream_scheduler.notify({"notify_webhook": "https://discord.com/api/webhooks/1/x"}, Path(td), "hi")

    def test_a_live_run_whose_game_stays_down_is_ended_and_reported(self):
        """The real run() loop with a fake clock and a fake OBS: the game dies a minute in, stays down, and the
        stream is stopped once give_up_seconds have passed; the journal and the alert say why."""
        clock = [utc_now()]
        start = clock[0]

        class ClockObs(MockObs):
            def __init__(self):
                super().__init__()
                self.started_at = None

            def call(self, request, **data):
                if request == "StartStream":
                    self.started_at = clock[0]
                if request in {"GetStreamStatus", "GetRecordStatus"} and self.active:
                    # Multitrack OBS reported 3.5 frames for every drawn frame during a live show.
                    self.duration = int((clock[0] - self.started_at).total_seconds() * 3500)
                return super().call(request, **data)

        obs = ClockObs()

        class Ctx:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return obs

            def __exit__(self, *exc):
                return False

        def sleep(seconds):
            clock[0] += timedelta(seconds=seconds)
            if clock[0] - start > timedelta(hours=1):
                raise AssertionError("the run never ended")

        config = dict(profile="Untitled", collection="Hikari Gold Rush", scene="Gold Rush Live",
                      required_sources=["ET Legacy - Game"], ready_file="game-ready.json",
                      expected_service="Twitch", start=start.isoformat(), duration_seconds=7200,
                      prepare_seconds=0, give_up_seconds=120)
        with tempfile.TemporaryDirectory() as td, \
                patch("stream_scheduler.Obs", Ctx), \
                patch("stream_scheduler.utc_now", side_effect=lambda: clock[0]), \
                patch("stream_scheduler.time.sleep", side_effect=sleep), \
                patch("stream_scheduler.ready", side_effect=lambda *_a: clock[0] - start < timedelta(seconds=60)), \
                patch("stream_scheduler.avatar_ready", return_value=True), \
                patch("stream_scheduler.studio_problems", return_value=[]), \
                patch("stream_scheduler.ctypes") as fake_ctypes:
            fake_ctypes.windll.kernel32.SetThreadExecutionState.return_value = 1
            root = Path(td)
            stream_scheduler.run(config, root, root / "obs.json", "stream")
            journal = json.loads(next(root.glob("scheduler-stream-*.json")).read_text())
            alert = json.loads((root / "scheduler-alert.json").read_text())
        self.assertIn("StopStream", obs.calls)
        self.assertEqual(journal["gave_up"], "game still broken after 2 min")
        self.assertIn("ended the stream early", alert["message"])
        down_for = clock[0] - start - timedelta(seconds=60)
        self.assertTrue(timedelta(seconds=120) <= down_for <= timedelta(seconds=130), down_for)

    def test_a_live_run_whose_voice_stays_silent_is_ended_too(self):
        """Same loop, game fine, but Studio keeps reporting her voice as failing."""
        clock = [utc_now()]
        start = clock[0]

        class ClockObs(MockObs):
            def call(self, request, **data):
                if request == "StartStream":
                    self.started_at = clock[0]
                if request in {"GetStreamStatus", "GetRecordStatus"} and self.active:
                    self.duration = int((clock[0] - self.started_at).total_seconds() * 1000)
                return super().call(request, **data)

        obs = ClockObs()

        class Ctx:
            def __init__(self, _path):
                pass

            def __enter__(self):
                return obs

            def __exit__(self, *exc):
                return False

        def sleep(seconds):
            clock[0] += timedelta(seconds=seconds)
            if clock[0] - start > timedelta(hours=1):
                raise AssertionError("the run never ended")

        config = dict(profile="Untitled", collection="Hikari Gold Rush", scene="Gold Rush Live",
                      required_sources=["ET Legacy - Game"], ready_file="game-ready.json",
                      expected_service="Twitch", start=start.isoformat(), duration_seconds=7200,
                      prepare_seconds=0, give_up_seconds=120, avatar_url="http://127.0.0.1:8800/obs")
        with tempfile.TemporaryDirectory() as td, \
                patch("stream_scheduler.Obs", Ctx), \
                patch("stream_scheduler.utc_now", side_effect=lambda: clock[0]), \
                patch("stream_scheduler.time.sleep", side_effect=sleep), \
                patch("stream_scheduler.ready", return_value=True), \
                patch("stream_scheduler.avatar_ready", return_value=True), \
                patch("stream_scheduler.studio_problems", return_value=["voice"]), \
                patch("stream_scheduler.ctypes") as fake_ctypes:
            fake_ctypes.windll.kernel32.SetThreadExecutionState.return_value = 1
            root = Path(td)
            stream_scheduler.run(config, root, root / "obs.json", "stream")
            journal = json.loads(next(root.glob("scheduler-stream-*.json")).read_text())
        self.assertIn("StopStream", obs.calls)
        self.assertEqual(journal["gave_up"], "Hikari's voice still broken after 2 min")

    def test_config_checks(self):
        base = dict(profile="p", collection="c", scene="s", required_sources=["a"], ready_file="r.json")
        validate(dict(base, give_up_seconds=0, notify_webhook="https://discord.com/api/webhooks/1/x"), timed=False)
        for bad in (dict(give_up_seconds=-1), dict(give_up_seconds="300"),
                    dict(notify_webhook="http://discord.com/api/webhooks/1/x"),
                    dict(notify_webhook="https://example.com/api/webhooks/1/x")):
            with self.assertRaises(SchedulerError):
                validate(dict(base, **bad), timed=False)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        for handler in logging.root.handlers[:]:
            handler.close()
            logging.root.removeHandler(handler)
        self.temporary.cleanup()

    def check(self, example, *flags):
        config = self.root / example.replace(".example", "")
        shutil.copy(STREAMING / "examples" / example, config)
        with patch.object(stream_scheduler, "Obs", side_effect=AssertionError("check must stay offline")):
            return main(["--config", str(config), "check", *flags])

    def test_examples_pass_offline_check_for_recording(self):
        self.assertEqual(self.check("stream-config.example.json"), 0)
        self.assertEqual(self.check("rehearsal.example.json"), 0)

    def test_live_example_is_refused_until_channel_id_is_filled_in(self):
        self.assertEqual(self.check("stream-config.example.json", "--live"), 1)
        self.assertEqual(self.check("rehearsal.example.json", "--live"), 1)

    def test_run_defaults_to_local_recording(self):
        config = self.root / "stream-config.json"
        shutil.copy(STREAMING / "examples" / "stream-config.example.json", config)
        with patch.object(stream_scheduler, "run") as run:
            self.assertEqual(main(["--config", str(config), "run"]), 0)
            self.assertEqual(run.call_args.args[3], "record")
            self.assertEqual(main(["--config", str(config), "run", "--live"]), 1)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
