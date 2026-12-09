"""Loopback IRC and mocked Twitch HTTP tests. No real credentials or external traffic."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import httpx
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import twitch_chat


class TwitchParserTests(unittest.TestCase):
    def test_channel_and_mentions(self):
        self.assertEqual(twitch_chat.normalize_channel(" #Cool_Channel "), "cool_channel")
        self.assertEqual(twitch_chat.normalize_channel("HikariChan4U"), "hikarichan4u")
        self.assertEqual(twitch_chat.normalize_channel("@hikarichan4u"), "hikarichan4u")
        self.assertEqual(twitch_chat.normalize_channel("https://m.twitch.tv/hikarichan4u/home"), "")
        self.assertEqual(twitch_chat.normalize_channel("bad\r\nPRIVMSG"), "")
        self.assertEqual(twitch_chat.normalize_channel(None), "")
        line = "@id=a :alice!alice@example PRIVMSG #teahouse :"
        for text in ("Hi @Hikari!", "@teahouse, can I ask a question?"):
            with self.subTest(text=text):
                message = twitch_chat.parse_chat_message(line + text, "teahouse", 3)
                self.assertEqual((message.id, message.login, message.viewer_count), ("a", "alice", 3))
                self.assertTrue(message.mention)
        for text in ("Contact hello@hikari", "@HikariFan", "Just saying hi."):
            with self.subTest(text=text):
                self.assertFalse(twitch_chat.parse_chat_message(line + text, "teahouse").mention)
        selected = twitch_chat.normalize_channel("hikarichan4u")
        message = twitch_chat.parse_chat_message(":alice!alice@example PRIVMSG #hikarichan4u :Hi @hikarichan4u!", selected)
        self.assertTrue(message.mention)

    def test_rejects_other_rooms_and_mirrored_shared_chat(self):
        line = ":alice!alice@example PRIVMSG #teahouse : @Hikari hello "
        self.assertIsNone(twitch_chat.parse_chat_message(line, "different_room"))
        self.assertIsNone(twitch_chat.parse_chat_message("@source-room-id=2;room-id=1 " + line, "teahouse"))
        self.assertEqual(twitch_chat.parse_chat_message("@source-room-id=1;room-id=1 " + line, "teahouse").text,
                         "@Hikari hello")


class TwitchConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_connects_and_reads_without_sending_chat(self):
        commands: list[str] = []
        delivered: asyncio.Queue[twitch_chat.TwitchMessage] = asyncio.Queue()
        chat = twitch_chat.TwitchChat(delivered.put)
        got_commands = asyncio.Event()
        authorize_join = asyncio.Event()
        close_seen = asyncio.Event()
        http_requests: list[httpx.Request] = []

        async def mock_irc(ws):
            for _ in range(4):
                commands.append(await ws.recv())
            got_commands.set()
            await authorize_join.wait()
            await ws.send(
                "PING :tmi.twitch.tv\r\n"
                "@room-id=1 :tmi.twitch.tv ROOMSTATE #teahouse\r\n"
                "@id=1 :alice!alice@example PRIVMSG #teahouse :What are you making?\r\n"
                "@id=1 :alice!alice@example PRIVMSG #teahouse :This duplicate should be ignored\r\n"
                "@id=2;source-room-id=2;room-id=1 :bob!bob@example PRIVMSG #teahouse :Mirrored\r\n"
                "@id=3 :bob!bob@example PRIVMSG #teahouse :Hi @Hikari!\r\n"
            )
            commands.append(await ws.recv())
            await ws.wait_closed()
            close_seen.set()

        def mock_http(request):
            http_requests.append(request)
            if request.url.path == "/oauth2/validate":
                return httpx.Response(200, json={"login": "testreader", "client_id": "testclient", "scopes": ["chat:read"]})
            return httpx.Response(200, json={"data": [{"viewer_count": 19}]})

        async with (
            serve(mock_irc, "127.0.0.1", 0) as listening,
            httpx.AsyncClient(transport=httpx.MockTransport(mock_http)) as http,
        ):
            port = listening.sockets[0].getsockname()[1]
            values = {"TWITCH_CHAT_TOKEN": "oauth:fixture-token", "TWITCH_CHAT_LOGIN": ""}
            with (
                patch.object(twitch_chat, "IRC_URL", f"ws://127.0.0.1:{port}"),
                patch.object(twitch_chat.http_pool, "client", return_value=http),
                patch.object(twitch_chat.server_keys, "get", side_effect=values.__getitem__),
            ):
                try:
                    await chat.set_channel("#Teahouse")
                    await asyncio.wait_for(got_commands.wait(), 2)
                    self.assertEqual(chat.status()["state"], "connecting")
                    authorize_join.set()
                    first = await asyncio.wait_for(delivered.get(), 2)
                    second = await asyncio.wait_for(delivered.get(), 2)
                    self.assertEqual((first.id, second.id), ("1", "3"))
                    self.assertEqual(first.viewer_count, 19)
                    self.assertTrue(second.mention)
                    status = chat.status()
                    self.assertEqual(
                        (status["state"], status["channel"], status["viewerCount"], status["error"]),
                        ("connected", "teahouse", 19, ""),
                    )
                    self.assertFalse(status["canWrite"])
                    self.assertIsNotNone(status["viewerCountAgeSec"])
                    self.assertEqual(http_requests[1].url.params.get("user_login"), "teahouse")
                    self.assertEqual(http_requests[1].headers.get("Client-Id"), "testclient")
                finally:
                    authorize_join.set()
                    await chat.close()
                await asyncio.wait_for(close_seen.wait(), 2)
        self.assertEqual(commands, [
            "CAP REQ :twitch.tv/tags twitch.tv/commands\r\n",
            "PASS oauth:fixture-token\r\n",
            "NICK testreader\r\n",
            "JOIN #teahouse\r\n",
            "PONG :tmi.twitch.tv\r\n",
        ])
        self.assertEqual(chat.status()["state"], "disabled")

    async def test_missing_credentials_stays_offline(self):
        delivered: asyncio.Queue[twitch_chat.TwitchMessage] = asyncio.Queue()
        chat = twitch_chat.TwitchChat(delivered.put)
        with patch.object(twitch_chat.server_keys, "get", return_value=""), patch.object(twitch_chat, "connect") as ws:
            try:
                await chat.set_channel("teahouse")
                await asyncio.sleep(0)
                self.assertEqual(chat.status()["state"], "error")
                ws.assert_not_called()
            finally:
                await chat.close()


if __name__ == "__main__":
    unittest.main()
