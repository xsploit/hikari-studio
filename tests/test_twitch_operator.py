"""Offline tests for opt-in Twitch operator commands (no network, no Twitch, no OBS, no paid APIs).

    python tests/test_twitch_operator.py
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402
from core.config import sanitize_ai_brain_patch  # noqa: E402
from core.events import HookRegistry  # noqa: E402
from modules.operator_commands import (  # noqa: E402
    OperatorCommand, operator_role, parse_command, sanitize_operator_cfg,
)
from modules.twitch_chat import TwitchMessage, parse_chat_message  # noqa: E402
from modules.twitch_replies import TwitchReplies  # noqa: E402
from plugins.etlegacy_game import EtLegacyGamePlugin  # noqa: E402

CH = "examplechan"
ROOM = "555000111"
CFG, _ = sanitize_operator_cfg({"twitchOperatorCommands": True})


def irc(text: str, *, login: str = "viewer", user_id: str = "42", room_id: str = ROOM, channel: str = CH,
        badges: str = "", mod: str = "0", display: str | None = None, msg_id: str = "m1") -> str:
    disp = display if display is not None else login
    tags = (f"@badge-info=;badges={badges};color=;display-name={disp};id={msg_id};mod={mod};"
            f"room-id={room_id};subscriber=0;tmi-sent-ts=1;turbo=0;user-id={user_id};user-type=")
    return f"{tags} :{login}!{login}@{login}.tmi.twitch.tv PRIVMSG #{channel} :{text}"


def broadcaster_line(text: str, **kw) -> str:
    return irc(text, login=CH, user_id=ROOM, badges="broadcaster/1", **kw)


class ParseTests(unittest.TestCase):
    def test_grammar(self):
        P = parse_command
        self.assertEqual(P("!hikari narrator on"), OperatorCommand("narrator", "on"))
        self.assertEqual(P("  !HIKARI   Narrator   OFF "), OperatorCommand("narrator", "off"))
        self.assertEqual(P("!hikari narrator auto"), OperatorCommand("narrator", "auto"))
        self.assertEqual(P("!hikari narrator"), OperatorCommand("narrator", "status"))
        self.assertEqual(P("!hikari status"), OperatorCommand("status", "status"))
        self.assertEqual(P("!hikari replies off"), OperatorCommand("replies", "off"))
        self.assertEqual(P("!narrator on"), OperatorCommand("narrator", "on"))
        self.assertEqual(P("!replies on"), OperatorCommand("replies", "on"))
        for bad in ("!hikari replies auto", "!hikari narrator on now", "!hikari vision on", "!hikari narrator ; rm -rf",
                    "!hikari narrator on\x00", "!narrator banana"):
            self.assertEqual(P(bad), OperatorCommand("invalid", "invalid"), bad)

    def test_normal_chat_viewer_help_and_votes_are_not_commands(self):
        for text in ("!hikari", "!HIKARI", "!options", "!go tank", "@hikari narrator off please", "hikari narrator off",
                     "!hikarinarrator off", "lol !hikari status", "@examplechan how are you", ""):
            self.assertIsNone(parse_command(text), text)
        self.assertIsNone(parse_command("!narrator on", aliases=False))
        self.assertEqual(parse_command("!hikari narrator on", aliases=False), OperatorCommand("narrator", "on"))


class AuthorityTests(unittest.TestCase):
    def role(self, line: str, cfg=CFG, channel=CH):
        msg = parse_chat_message(line, CH)
        return None if msg is None else operator_role(msg, channel, cfg)

    def test_commands_are_opt_in(self):
        default, err = sanitize_operator_cfg({})
        self.assertEqual((default["twitchOperatorCommands"], err), (False, ""))
        bad, err = sanitize_operator_cfg({"twitchOperatorCommands": "true"})
        self.assertFalse(bad["twitchOperatorCommands"])
        self.assertIn("twitchOperatorCommands", err)

    def test_broadcaster_from_twitch_tags(self):
        self.assertEqual(self.role(broadcaster_line("!hikari narrator off")), "broadcaster")
        self.assertEqual(self.role(irc("!hikari status", login=CH, user_id=ROOM)), "broadcaster")   # no badge needed

    def test_display_name_badge_and_mod_spoofing(self):
        self.assertIsNone(self.role(irc("!hikari narrator off", login="evil", display=CH, badges="broadcaster/1")))
        self.assertIsNone(self.role(irc("!hikari narrator off", login=CH, user_id="99", badges="broadcaster/1")))
        self.assertIsNone(self.role(irc("!hikari narrator off", login="evil", user_id=ROOM, badges="broadcaster/1")))
        self.assertIsNone(self.role(irc("!hikari narrator off", login="moddy", mod="1", badges="moderator/1")))
        self.assertIsNone(self.role(irc("!hikari narrator off", login=CH, user_id="", room_id="")))
        self.assertIsNone(self.role(irc("!hikari narrator off", login=CH, user_id="abc", room_id="abc")))

    def test_tags_cannot_be_injected_through_message_text(self):
        text = f"@badges=broadcaster/1;user-id={ROOM};room-id={ROOM} :{CH}!{CH}@x PRIVMSG #{CH} :!hikari narrator off"
        msg = parse_chat_message(irc(text, login="evil"), CH)
        self.assertEqual((msg.login, msg.user_id), ("evil", "42"))
        self.assertIsNone(operator_role(msg, CH, CFG))
        self.assertIsNone(parse_command(msg.text))

    def test_explicit_operator_usernames(self):
        line = irc("!hikari narrator off", login="helper", user_id="77")
        self.assertIsNone(self.role(line))
        cfg, err = sanitize_operator_cfg({"twitchOperatorCommands": True, "twitchOperatorUsers": ["@Helper"]})
        self.assertEqual((cfg["twitchOperatorUsers"], err), (["helper"], ""))
        self.assertEqual(self.role(line, cfg), "operator")
        self.assertIsNone(self.role(irc("!hikari narrator off", login="evil", display="helper"), cfg))   # display only
        self.assertIsNone(self.role(irc("!hikari narrator off", login="helper", user_id=""), cfg))       # no Twitch ids
        self.assertIsNone(self.role(irc("!hikari narrator off", login="helper", user_id=ROOM), cfg))     # claims room
        for bad in ("helper", ["ok", "not a name!"], [1], ["u"] * 21):
            cfg, err = sanitize_operator_cfg({"twitchOperatorCommands": True, "twitchOperatorUsers": bad})
            self.assertEqual(cfg["twitchOperatorUsers"], [], bad)
            self.assertIn("twitchOperatorUsers", err)
            self.assertIsNone(self.role(line, cfg))
            self.assertEqual(self.role(broadcaster_line("!hikari status"), cfg), "broadcaster")   # broadcaster unaffected

    def test_cross_channel_and_shared_chat(self):
        self.assertIsNone(parse_chat_message(broadcaster_line("!hikari narrator off", channel="otherchan"), CH))
        msg = parse_chat_message(broadcaster_line("!hikari narrator off"), CH)
        self.assertIsNone(operator_role(msg, "otherchan", CFG))
        self.assertIsNone(operator_role(msg, "", CFG))
        shared = broadcaster_line("!hikari narrator off").replace(f"room-id={ROOM};", f"room-id={ROOM};source-room-id=777;")
        self.assertIsNone(parse_chat_message(shared, CH))
        copy = TwitchMessage("x", CH, "!hikari status", CH, False, None, user_id=ROOM, room_id=ROOM, source_room_id="7")
        self.assertIsNone(operator_role(copy, CH, CFG))

    def test_broadcaster_pin_and_config_sanitizer(self):
        pinned = sanitize_operator_cfg({"twitchOperatorCommands": True, "twitchOperatorBroadcasterId": ROOM})[0]
        self.assertEqual(self.role(broadcaster_line("!hikari status"), pinned), "broadcaster")
        other = sanitize_operator_cfg({"twitchOperatorCommands": True, "twitchOperatorBroadcasterId": "1"})[0]
        self.assertIsNone(self.role(broadcaster_line("!hikari status"), other))
        bad_pin, err = sanitize_operator_cfg({"twitchOperatorCommands": True, "twitchOperatorBroadcasterId": CH})
        self.assertFalse(bad_pin["twitchOperatorCommands"])
        self.assertTrue(err)
        self.assertEqual(sanitize_operator_cfg("not a dict"), (sanitize_operator_cfg({})[0], ""))
        out = sanitize_ai_brain_patch({"twitchOperatorAliases": "true", "twitchOperatorBroadcasterId": "12x",
                                       "twitchOperatorCommands": False, "twitchOperatorUsers": "helper"})
        self.assertNotIn("twitchOperatorAliases", out)
        self.assertNotIn("twitchOperatorBroadcasterId", out)
        self.assertNotIn("twitchOperatorUsers", out)
        self.assertIs(out["twitchOperatorCommands"], False)
        out = sanitize_ai_brain_patch({"twitchOperatorBroadcasterId": f" {ROOM} ", "twitchOperatorUsers": ["B", "@a", "b"]})
        self.assertEqual((out["twitchOperatorBroadcasterId"], out["twitchOperatorUsers"]), (ROOM, ["a", "b"]))


class NarratorPluginTests(unittest.TestCase):
    def make(self, *, viewers: int, entertain: bool = True, live: bool = True):
        self.tw = {"state": "connected", "viewerCount": viewers, "viewerCountAgeSec": 5.0}
        self.enqueued: list[dict] = []
        self.cleared = 0

        def clear():
            self.cleared += 1

        studio = SimpleNamespace(twitch_status=lambda: dict(self.tw), clear_commentary=clear,
                                 enqueue_commentary=lambda e: self.enqueued.append(e) or True,
                                 config=SimpleNamespace(data={"ai": {"twitchChannel": CH}}))
        plug = EtLegacyGamePlugin()
        plug.settings.update({"entertainEnabled": entertain, "entertainAudienceMode": "auto", "entertainMinViewers": 4,
                              "commentaryFishModel": "s3-pro"})
        plug.register(HookRegistry(), studio)
        plug.enabled = True
        plug.live = live
        plug.match = {"game_state": "Playing", "map_id": "oasis", "options": {}}
        plug.updated = time.monotonic()
        return plug

    def emit(self, plug) -> bool:
        before = len(self.enqueued)
        plug._emit_entertain_event("map_changed", "confirmed", plug.match, detail={"map": "Oasis"})
        return len(self.enqueued) > before

    def test_on_off_auto_and_auto_returns_to_viewer_threshold(self):
        plug = self.make(viewers=3)
        self.assertEqual(plug.audience_gate(), (False, "below_viewer_threshold"))
        self.assertFalse(self.emit(plug))
        st = plug.set_operator_narrator("on")
        self.assertEqual((st["override"], st["allowed"], st["reason"]), ("on", True, "operator_on_live"))
        self.assertTrue(self.emit(plug))
        self.assertTrue(self.enqueued[-1]["audience_check"]())
        st = plug.set_operator_narrator("off")
        self.assertEqual((st["allowed"], st["reason"]), (False, "operator_off"))
        self.assertGreaterEqual(self.cleared, 1)
        self.assertFalse(self.emit(plug))
        self.tw["viewerCount"] = 50
        self.assertFalse(self.emit(plug))
        st = plug.set_operator_narrator("auto")
        self.assertEqual((st["override"], st["reason"]), ("auto", "audience_ready"))
        self.assertTrue(self.emit(plug))
        self.tw["viewerCount"] = 3
        self.assertEqual(plug.audience_gate(), (False, "below_viewer_threshold"))
        self.assertFalse(self.emit(plug))

    def test_on_never_skips_obs_live_and_works_when_saved_entertain_is_off(self):
        plug = self.make(viewers=0, entertain=False)
        self.assertEqual(plug.audience_gate(), (False, "entertain_disabled"))
        plug.set_operator_narrator("on")
        self.assertTrue(self.emit(plug))
        plug.live = False
        self.assertEqual(plug.audience_gate(), (False, "stream_offline"))
        self.assertFalse(self.emit(plug))
        plug.live = True
        plug.set_operator_narrator("auto")
        self.assertEqual(plug.audience_gate(), (False, "entertain_disabled"))
        self.assertFalse(self.emit(plug))

    def test_session_only_dashboard_recovery_and_channel_fallback(self):
        plug = self.make(viewers=3)
        self.assertEqual(plug.channel(), CH)                                # default channel fallback unchanged
        before = dict(plug.persisted_settings())
        plug.set_operator_narrator("off")
        self.assertEqual(plug.persisted_settings(), before)
        plug.on_settings_changed({"gameVisionEnabled": False})
        self.assertEqual(plug._operator_narrator, "off")
        with redirect_stdout(io.StringIO()):
            plug.on_settings_changed({"entertainEnabled": True})
        self.assertEqual(plug._operator_narrator, "auto")
        plug.set_operator_narrator("on")
        plug.enabled = False
        plug.on_enabled_changed()
        self.assertEqual(plug._operator_narrator, "auto")
        self.assertEqual(EtLegacyGamePlugin()._operator_narrator, "auto")
        with self.assertRaises(ValueError):
            plug.set_operator_narrator("rm -rf /")


class StudioWiringTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        test = self
        self.viewers = 3

        class Intake:
            def __init__(self, callback, on_clear=None):
                self.callback = callback
                self.set_channel = AsyncMock()
                self.close = AsyncMock()
                self.send_chat = AsyncMock()
                test.intake = self

            def status(self):
                return {"channel": CH, "state": "connected", "viewerCount": test.viewers, "viewerCountAgeSec": 1.0}

            def can_write(self):
                return True

        self.added: list[TwitchMessage] = []

        class RecordingReplies(TwitchReplies):
            def add(self, message, *a, **kw):           # record the queue entry; nothing pending -> no drain worker
                test.added.append(message)
                return False

        self.hooks = HookRegistry()
        self.approved: list = []
        self.plugin = EtLegacyGamePlugin()
        self.plugin.settings.update({"entertainEnabled": True, "entertainMinViewers": 4, "viewerChatHelpEnabled": True})
        self.gateway = SimpleNamespace(configured=True, complete=AsyncMock(side_effect=AssertionError("no model call")))
        self.runtime = SimpleNamespace(
            config=SimpleNamespace(data={"ai": {"twitchChatEnabled": True, "twitchChannel": CH,
                                                "twitchOperatorCommands": True}, "studio": {"mode": "stream"}}),
            hooks=self.hooks, plugins=SimpleNamespace(plugins={"etlegacy_game": self.plugin}),
            start_loop=lambda _: None, stop_loop=lambda: None, _shutdown_task=None, _fish_ended_on_shutdown=True,
            _chat_turn=None, _interaction_state="idle", ai=SimpleNamespace(gateway=self.gateway, notes=None),
            onair=None, receipts=server.Receipts(), decisions=SimpleNamespace(resolve_decider=lambda: "heuristic"),
            speak_text=AsyncMock(), memory=SimpleNamespace(close=AsyncMock(), last_recall=[]),
            attach_viewer=lambda *a, **k: None, detach_viewer=lambda _: None, ws_clients=set(),
        )
        self.plugin.register(self.hooks, self.runtime)
        self.plugin.enabled = True
        self.plugin.live = True
        self.hooks.register("spy", "on_twitch_message_approved", lambda _c, p: self.approved.append(p))
        self._tmp = tempfile.TemporaryDirectory()               # uploads/ is git-ignored and absent in a fresh checkout
        uploads = Path(self._tmp.name) / "uploads"
        uploads.mkdir()
        with patch.object(server, "TwitchChat", side_effect=Intake) as factory, \
                patch.object(server, "TwitchReplies", RecordingReplies), patch.object(server, "UPLOADS_DIR", uploads):
            self.app = server.build_app(self.runtime)
        self.callback = factory.call_args.args[0]
        self.client = TestClient(TestServer(self.app, host="127.0.0.1"))
        await self.client.start_server()
        await self.client.get("/api/twitch/status")
        # build_app keeps the channel empty until sync_twitch runs at startup; set it the same way the app does.
        cfg_patch = {"ai": {"twitchChatEnabled": True}, "save": False}
        cfg = self.runtime.config
        cfg.patch = lambda sec, vals: cfg.data.setdefault(sec, {}).update(vals)
        cfg.save_async = AsyncMock()
        self.runtime.apply_ai_config = lambda vals: None
        self.runtime.broadcast_json = AsyncMock()
        self.runtime.decisions.status = lambda: {}
        self.assertEqual((await self.client.post("/api/config", json=cfg_patch)).status, 200)

    async def asyncTearDown(self):
        await self.client.close()
        self._tmp.cleanup()

    async def status(self):
        return await (await self.client.get("/api/twitch/status")).json()

    async def send(self, line: str, channel: str = CH):
        msg = parse_chat_message(line, channel)
        self.assertIsNotNone(msg)
        out = io.StringIO()
        with redirect_stdout(out):
            await self.callback(msg)
        return out.getvalue()

    async def test_commands_consumed_before_context_votes_and_queue(self):
        await self.send(irc("@hikari hi there!", login="alice", msg_id="a1"))
        st = await self.status()
        self.assertEqual((st["stats"]["contextReceived"], len(self.added)), (1, 1))
        window = st["stats"]["contextWindowSize"]

        log = await self.send(broadcaster_line("!hikari narrator off", msg_id="b1"))
        st = await self.status()
        self.assertEqual(st["stats"]["contextReceived"], 1)
        self.assertEqual(st["stats"]["contextWindowSize"], window)
        self.assertEqual(len(self.added), 1)
        self.assertEqual(st["stats"]["operatorApplied"], 1)
        self.assertEqual(self.plugin._operator_narrator, "off")
        self.assertEqual(st["operator"]["narrator"]["reason"], "operator_off")
        self.assertEqual(st["operator"]["last"]["role"], "broadcaster")
        self.assertIn("Twitch operator broadcaster: narrator off -> narrator=off gate=operator_off", log)
        self.assertEqual(self.approved, [])
        self.intake.send_chat.assert_not_awaited()                         # nothing posted to Twitch chat
        self.runtime.speak_text.assert_not_awaited()
        self.gateway.complete.assert_not_awaited()

        await self.send(broadcaster_line("!narrator auto", msg_id="b2"))
        self.assertEqual((await self.status())["operator"]["narrator"]["reason"], "below_viewer_threshold")
        self.viewers = 9
        self.assertEqual((await self.status())["operator"]["narrator"]["reason"], "audience_ready")
        await self.send(broadcaster_line("!hikari narrator on", msg_id="b3"))
        self.assertEqual((await self.status())["operator"]["narrator"]["reason"], "operator_on_live")

    async def test_bare_hikari_stays_viewer_help_for_the_broadcaster(self):
        await self.send(broadcaster_line("!hikari", msg_id="h1"))
        st = await self.status()
        self.assertEqual(st["stats"]["operatorApplied"], 0)
        self.intake.send_chat.assert_awaited_once()                        # the existing help reply
        self.assertEqual(self.added, [])                                   # help commands stop there, as before

    async def test_viewer_spoof_is_plain_chat_and_cross_channel_ignored(self):
        await self.send(irc("!hikari narrator off", login="evil", display=CH, badges="broadcaster/1", msg_id="e1"))
        st = await self.status()
        self.assertEqual(self.plugin._operator_narrator, "auto")
        self.assertEqual((st["stats"]["operatorIgnored"], st["stats"]["operatorApplied"]), (1, 0))
        self.assertEqual(st["stats"]["contextReceived"], 1)
        self.assertEqual([m.text for m in self.added], ["!hikari narrator off"])
        other = TwitchMessage("x1", CH, "!hikari narrator off", "otherchan", False, 3, user_id=ROOM, room_id=ROOM)
        await self.callback(other)
        self.assertEqual(self.plugin._operator_narrator, "auto")
        self.assertEqual((await self.status())["stats"]["contextReceived"], 1)

    async def test_listed_operator_and_opt_out(self):
        line = irc("!hikari narrator off", login="helper", user_id="77", msg_id="o1")
        await self.send(line)
        self.assertEqual(self.plugin._operator_narrator, "auto")          # not listed -> plain chat
        self.runtime.config.data["ai"]["twitchOperatorUsers"] = ["helper"]
        log = await self.send(line.replace("id=o1", "id=o2"))
        self.assertEqual(self.plugin._operator_narrator, "off")
        self.assertIn("Twitch operator operator: narrator off", log)
        self.runtime.config.data["ai"]["twitchOperatorCommands"] = False
        await self.send(broadcaster_line("!hikari narrator on", msg_id="o3"))
        self.assertEqual(self.plugin._operator_narrator, "off")
        self.assertFalse((await self.status())["operator"]["enabled"])

    async def test_replies_toggle_status_invalid_and_no_gateway(self):
        await self.send(broadcaster_line("!hikari replies off", msg_id="r1"))
        await self.send(irc("@hikari hello?", login="alice", msg_id="a1"))
        st = await self.status()
        self.assertFalse(st["operator"]["repliesEnabled"])
        self.assertEqual(self.added, [])
        self.assertEqual(st["stats"]["contextOnly"], 1)
        await self.send(broadcaster_line("!replies on", msg_id="r2"))
        await self.send(irc("@hikari hello again?", login="alice", msg_id="a2"))
        self.assertEqual(len(self.added), 1)

        log = await self.send(broadcaster_line("!hikari status", msg_id="s1"))
        self.assertIn("status narrator=auto gate=below_viewer_threshold replies=on", log)
        log = await self.send(broadcaster_line("!hikari narrator ;shutdown", msg_id="s2"))
        self.assertIn("invalid -> invalid", log)
        self.assertNotIn("shutdown", log)
        self.assertEqual((await self.status())["operator"]["rejectedInvalid"], 1)
        self.assertEqual(self.plugin._operator_narrator, "auto")

        self.gateway.configured = False                                    # commands still work without a model
        await self.send(broadcaster_line("!narrator off", msg_id="g1"))
        self.assertEqual(self.plugin._operator_narrator, "off")

    async def test_bad_pin_falls_back_to_plain_chat(self):
        self.runtime.config.data["ai"]["twitchOperatorBroadcasterId"] = "not-a-number"
        await self.send(broadcaster_line("!hikari narrator off", msg_id="p1"))
        st = await self.status()
        self.assertEqual(self.plugin._operator_narrator, "auto")
        self.assertTrue(st["operator"]["configError"])
        self.assertFalse(st["operator"]["enabled"])

    async def test_local_recovery_endpoint_and_dashboard_reply_control(self):
        await self.send(broadcaster_line("!hikari narrator off", msg_id="b1"))
        await self.send(broadcaster_line("!hikari replies off", msg_id="b2"))
        bad = await self.client.post("/api/twitch/operator", json={"reset": True},
                                     headers={"Origin": "https://evil.example"})
        self.assertEqual(bad.status, 403)
        self.assertEqual(self.plugin._operator_narrator, "off")
        self.assertEqual((await self.client.post("/api/twitch/operator", json={"narrator": "loud"})).status, 400)
        body = await (await self.client.post("/api/twitch/operator", json={"reset": True})).json()
        self.assertTrue(body["ok"])
        self.assertEqual((self.plugin._operator_narrator, body["operator"]["repliesEnabled"]), ("auto", True))

        await self.send(broadcaster_line("!hikari replies off", msg_id="b3"))
        self.assertFalse((await self.status())["operator"]["repliesEnabled"])
        r = await self.client.post("/api/config", json={"ai": {"twitchPickQuestions": False}, "save": False})
        self.assertEqual(r.status, 200)
        self.assertTrue((await self.status())["operator"]["repliesEnabled"])
        self.runtime.config.save_async.assert_not_awaited()


if __name__ == "__main__":
    unittest.main(verbosity=2)
