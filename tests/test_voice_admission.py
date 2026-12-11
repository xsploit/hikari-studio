"""Voice admission: who may speak when the host, a Twitch viewer reply and the Auto Yapper narrator compete.

Characterization first (written against the code before the admission owner moved), then the owner itself.
Runs the REAL server.build_app lanes, StudioRuntime speech / interrupt / broadcast methods, SegmentPlayer and
LiveLipSyncEngine. The LLM, Fish and Twitch are faked in process: no network, no keys, no paid call.

Tests marked "CURRENT BEHAVIOUR" pin a timing gap the native-streaming review found. They document what the
code does today so the refactor cannot change it silently; each one names the race it shows.

    py -3.13 -B tests/test_voice_admission.py
"""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

import server  # noqa: E402
from modules.decision_engine import Decision  # noqa: E402
from modules.lipsync import LiveLipSyncEngine  # noqa: E402
from modules.memory_store import PromptContext  # noqa: E402
from modules.twitch_chat import TwitchMessage  # noqa: E402

CH = "example"
GAME = ("Live game observations (data): " + json.dumps({
    "game": "Fixture Game", "map": "Gold Rush", "alive": True, "current_objective": "Build the bridge"}))


def write_wav(path: Path, seconds: float = 0.3, rate: int = 24000) -> Path:
    n = int(seconds * rate)
    frames = b"".join(struct.pack("<h", int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(n))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(frames)
    return path


def pcm_blocks(seconds: float = 0.4, rate: int = 24000) -> list[bytes]:
    n = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(n))
    return [pcm[i:i + 4800] for i in range(0, len(pcm), 4800)]


class HeldLip(LiveLipSyncEngine):
    """The real lip-sync engine; a WAV whose name is in `hold` waits (worker thread) until released."""

    def __init__(self) -> None:
        super().__init__()
        self.hold: dict[str, threading.Event] = {}
        self.loading: set[str] = set()

    def load_wav_and_play(self, wav_path, cues_path=None, track_id="", expect_gen=None):
        gate = self.hold.get(Path(wav_path).name)
        if gate is not None:
            self.loading.add(Path(wav_path).name)
            gate.wait(5.0)
        return super().load_wav_and_play(wav_path, cues_path, track_id, expect_gen)


class Lane:
    def __init__(self, name: str, stage_only: bool = False, obs_voice: bool = False) -> None:
        self.name, self.stage_only, self.obs_voice = name, stage_only, obs_voice
        self.got: list[dict[str, Any]] = []

    def offer_reliable(self, message: str, stage_update: bool = False) -> bool:
        self.got.append(json.loads(message))
        return True

    def offer_telemetry(self, message: str) -> None:
        pass


class Rig:
    def __init__(self) -> None:
        self.actions: list[Any] = []

    def trigger_temp_action(self, act: Any, duration: float = 0.0) -> None:
        self.actions.append(act)

    def trigger_barge_in(self) -> None:
        pass

    def trigger_emote(self, *_a: Any) -> None:
        pass

    def get_interaction_state(self) -> str:
        return "idle"


class FakeAI:
    """Just enough AICompanion: classic generation / synthesis and the streamed LLM -> phrase gate -> PCM path."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.persona = "You are Hikari."
        self.cfg: dict[str, Any] = {"ttsEnabled": True, "fishModel": "s1"}
        self.gateway = SimpleNamespace(configured=True, complete=AsyncMock(side_effect=self._complete))
        self.brain_mode = "vercel_fish"
        self.last_error = ""
        self.history: list[dict[str, str]] = []
        self.voices_inline = False
        self.public_voice_inline = False          # True = public speech takes the streamed path
        self.fish_tts = SimpleNamespace(configured=True, save_wav=AsyncMock(return_value=None))
        self.vocal_cues_active = False
        self.last_turn: dict[str, Any] = {}
        self.review_delay = 0.0
        self.synth: list[str] = []                # every classic synthesis request (text)
        self.generations: list[tuple[str, str]] = []   # (lane, prompt text)
        self.hold_synth: dict[str, asyncio.Event] = {}
        self.stream_hooks: dict[str, Any] = {}    # lane -> async callback(stage) for the streamed fake
        self._n = 0

    async def _complete(self, messages, **_kw):
        if self.review_delay:
            await asyncio.sleep(self.review_delay)
        rules = str(messages[0]["content"])
        body = json.loads(messages[1]["content"])
        if "borderline" in rules:
            return json.dumps({key: "allow" for key in body})
        return '{"reply":"allow"}'

    def _messages(self, _text: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.persona}]

    @staticmethod
    def is_cohost(context: Any) -> bool:
        """An on-air reply to the host (stream mode): its prompt carries the co-host instruction."""
        return server.COHOST_ON_AIR_INSTRUCTION in str(getattr(context, "dynamic", "") or "")

    async def local_complete(self, messages, lane):
        self.generations.append((lane, json.dumps(messages)))
        return "The tank is rolling, everyone."

    async def generate_reply(self, text, context, *, reply_guard=None, ephemeral=False, **_kw):
        if reply_guard is None:
            self.generations.append(("chat", text))
            return "Host reply here."
        cohost = self.is_cohost(context)
        self.generations.append(("cohost" if cohost else "twitch", text))
        result = await reply_guard("Co-host reply here." if cohost else "Viewer reply here.")
        self.last_error = "" if result else "Public chat reply skipped."
        return result

    async def synthesize_tts(self, text, emotion=None, **_kw):
        self.synth.append(text)
        for key, gate in self.hold_synth.items():
            if key in text:
                await gate.wait()
        self._n += 1
        return write_wav(self.tmp / f"tts_{self._n}.wav")

    async def generate_reply_with_voice(self, text, ctx, *, on_segment=None, on_stream=None, ephemeral=False,
                                        phrase_gate=None, messages=None, lane="chat", fish_model=None, **_kw):
        if self.is_cohost(ctx):
            lane = "cohost"
        self.generations.append((lane, text or json.dumps(messages)))
        phrases = (["Ooh, the tank. ", "It is rolling now. "] if lane == "commentary"
                   else ["Streamed co-host reply. ", "Second part. "] if lane == "cohost"
                   else ["Streamed viewer reply. ", "Second part. "])
        hook = self.stream_hooks.get(lane)
        said: list[str] = []
        for i, phrase in enumerate(phrases):
            if hook is not None:
                await hook(f"before_gate_{i}")
            if phrase_gate is not None and not await phrase_gate([phrase]):
                break

            async def chunks():
                for block in pcm_blocks():
                    yield block
                    await asyncio.sleep(0.01)
            await on_stream(i, phrase, 24000, chunks())
            said.append(phrase)
            if hook is not None:
                await hook(f"after_audio_{i}")
        self.last_turn = {"tts": {}}
        return "".join(said).strip(), None


class Rt(server.StudioRuntime):
    """StudioRuntime's real speech / interrupt / broadcast methods on a minimal object (no engine, no sockets)."""

    def __init__(self, ai: FakeAI) -> None:      # noqa: D401 - deliberately not super().__init__
        self.config = SimpleNamespace(data={"ai": {
            "twitchChatEnabled": True, "twitchChannel": CH, "twitchReplyIntervalSec": 0, "segmentedPlayback": True,
        }, "narrator": {}})
        self.config.patch = lambda sec, vals: self.config.data.setdefault(sec, {}).update(vals)
        self.config.save_async = AsyncMock()
        self.ai = ai
        self.lipsync = HeldLip()
        self.rig = Rig()
        self.hooks = server.HookRegistry()
        self.receipts = server.Receipts()
        self.decisions = SimpleNamespace(resolve_decider=lambda: "heuristic", cfg={},
                                         decide=AsyncMock(return_value=Decision(source="reply", emote="")),
                                         get_mood_state=lambda: {"valence": 0.0, "arousal": 0.3, "label": "calm"},
                                         status=lambda: {})
        self.decide_and_apply = AsyncMock(return_value=Decision(source="user"))
        self.ensure_memory = AsyncMock()
        self.memory = SimpleNamespace(close=AsyncMock(), last_recall=[], last_recall_ms=0.0)
        self.onair = None
        self.plugins = SimpleNamespace(plugins={})
        self._shutdown_task = None
        self._fish_ended_on_shutdown = True
        self._chat_turn = None
        self._segment_player = None
        self._active_speech = None
        self._subtitle = ""
        self._interaction_state = "idle"
        self._turn_tasks: set = set()
        self._write_tasks: set = set()
        self._wave_task = None
        self._pending_reply_emote = None
        self._pending_reply_at = 0.0
        self._bg: set = set()
        self.ws_clients: set = set()
        self.studio = Lane("studio")
        self.obs = Lane("obs-voice", stage_only=True, obs_voice=True)
        self.onair_lines: list[tuple[str, str]] = []
        self.onair_lanes: list[str] = []
        self.applied: list[Any] = []
        self.hooks.register("fixture_game", "on_prompt_context", lambda _ctx, _data: GAME)

    def start_loop(self, _loop: Any) -> None:
        pass

    def stop_loop(self) -> None:
        pass

    def attach_viewer(self, *_a: Any, **_k: Any) -> None:
        return None

    def detach_viewer(self, *_a: Any) -> None:
        pass

    def _viewer_lanes(self, exclude: Any = None) -> list[Any]:
        return [self.studio, self.obs]

    def spawn(self, coro: Any) -> asyncio.Task:
        t = asyncio.ensure_future(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return t

    def set_interaction(self, state: str) -> None:
        self._interaction_state = state

    async def apply_decision(self, d: Any, **_k: Any) -> Any:
        self.applied.append(d)
        return d

    async def prompt_context(self, query: str, **_k: Any) -> PromptContext:
        return PromptContext()

    def commit_context(self, *_a: Any, **_k: Any) -> None:
        pass

    def apply_ai_config(self, values: Any) -> None:
        pass

    def onair_block(self, skip: Any = (), kinds: Any = None) -> str:
        return ""

    async def onair_record(self, lane: str, text: str, **_k: Any) -> bool:
        self.onair_lines.append(("reply" if lane in ("twitch", server.ON_AIR_SOURCE) else "commentary", text))
        self.onair_lanes.append(lane)
        return True

    def speeches(self, lane: Lane | None = None) -> list[tuple[str, str]]:
        """(source, text) of every audible speech start a lane got: classic WAV speech and live PCM phrases."""
        out = []
        for m in (lane or self.studio).got:
            if (m.get("type") == "speech" and m.get("audioUrl")) or m.get("type") == "pcm_start":
                out.append((m.get("source", ""), m.get("text", "")))
        return out


class Intake:
    last: "Intake | None" = None

    def __init__(self, on_message: Any, **kw: Any) -> None:
        Intake.last = self
        self.on_message = on_message
        self.on_clear = kw.get("on_clear")
        self.set_channel = AsyncMock()
        self.send_chat = AsyncMock()
        self.can_write = lambda *_a, **_k: False
        self.close = AsyncMock()

    def status(self) -> dict[str, Any]:
        return {"state": "connected", "viewerCount": 3}


def mention(text: str, n: int, login: str = "alice") -> TwitchMessage:
    return TwitchMessage(id=f"m{n}", login=login, text=f"@hikari {text}", channel=CH, mention=True, viewer_count=3)


def chatter(text: str, n: int, login: str = "dave") -> TwitchMessage:
    return TwitchMessage(id=f"c{n}", login=login, text=text, channel=CH, mention=False, viewer_count=3)


def beat(**over: Any) -> dict[str, Any]:
    event = {"kind": "goal_started", "status": "confirmed", "priority": 3,
             "facts": {"event": "goal_started", "status": "confirmed", "objective": "Escort the tank"},
             "public_context": GAME, "expires_at": time.monotonic() + 30, "min_interval_sec": 30,
             "audience_check": lambda: True, "state_check": lambda: True, "time_sensitive": False}
    event.update(over)
    return event


async def wait_for(cond: Any, timeout: float = 6.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return bool(cond())


class AppCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        (tmp / "uploads").mkdir()
        self.ai = FakeAI(tmp)
        self.rt = Rt(self.ai)
        self._prune = patch.object(server, "_prune_audio_cache", lambda keep=20: None)
        self._prune.start()
        with patch.object(server, "TwitchChat", side_effect=Intake) as factory, \
                patch.object(server, "UPLOADS_DIR", tmp / "uploads"):
            self.app = server.build_app(self.rt)
        self.callback = factory.call_args.args[0]
        self.intake = Intake.last
        self.client = TestClient(TestServer(self.app, host="127.0.0.1"))
        await self.client.start_server()
        await self.client.get("/api/twitch/status")

    async def asyncTearDown(self) -> None:
        for gate in self.rt.lipsync.hold.values():
            gate.set()
        for gate in self.ai.hold_synth.values():
            gate.set()
        await self.client.close()
        self._prune.stop()
        await asyncio.sleep(0.05)
        self._tmp.cleanup()

    async def idle(self, timeout: float = 6.0) -> bool:
        rt = self.rt
        return await wait_for(lambda: rt._chat_turn is None and not rt.lipsync.is_speaking()
                              and rt._segment_player is None and rt.commentary_status()["phase"] == "idle", timeout)


class SameTickAdmissionTests(AppCase):
    async def test_host_viewer_and_narrator_arriving_together(self):
        """A host /api/chat turn, a viewer mention and a narration beat all start in the same tick. The viewer
        drain claims the voice lane first (synchronously, before its review); the host request then barges it
        before any audio, and the mention is retried without losing an attempt. Order heard: host, viewer,
        narrator - the narrator never starts while a viewer reply is pending."""
        self.ai.review_delay = 0.15             # the viewer reply is still in moderation when the host arrives
        host = asyncio.ensure_future(self.client.post("/api/chat", json={"message": "hey hikari"}))
        await self.callback(mention("how are you?", 1))
        self.assertTrue(self.rt.enqueue_commentary(beat()))
        resp = await host
        self.assertEqual(resp.status, 200)
        self.assertTrue((await resp.json())["ok"])
        self.assertTrue(await wait_for(lambda: len(self.rt.speeches()) >= 3, 8.0), self.rt.speeches())
        sources = [src for src, _ in self.rt.speeches()]
        self.assertEqual(sources[:3], ["", "twitch", "commentary"])
        self.assertEqual([lane for lane, _ in self.ai.generations].count("twitch"), 1)
        # each on-air line is recorded right after its speech starts
        self.assertTrue(await wait_for(lambda: [k for k, _ in self.rt.onair_lines] == ["reply", "commentary"]),
                        self.rt.onair_lines)
        self.assertTrue(await self.idle())

    async def test_open_host_mic_holds_both_public_lanes(self):
        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})
        await asyncio.sleep(0.05)
        await self.callback(mention("hello?", 2))
        self.assertTrue(self.rt.enqueue_commentary(beat()))
        await asyncio.sleep(0.6)
        self.assertEqual(self.rt.speeches(), [])
        self.assertEqual(self.ai.generations, [])
        await ws.send_json({"type": "host_mic", "active": False})
        self.assertTrue(await wait_for(lambda: len(self.rt.speeches()) >= 2, 8.0), self.rt.speeches())
        self.assertEqual([src for src, _ in self.rt.speeches()][:2], ["twitch", "commentary"])
        await ws.close()


class QueuedPlayerGapTests(AppCase):
    """Fixed race 2 (was CURRENT BEHAVIOUR): a public SegmentPlayer whose next WAV is still loading has queued
    work but no audible lip-sync and no turn owner."""

    async def queued_public_line(self, name: str, text: str):
        rt = self.rt
        wav = write_wav(self.ai.tmp / name)
        rt.lipsync.hold[wav.name] = threading.Event()
        player = rt.new_segment_player(prov=rt.modes.stamp("twitch"))
        player.push_wav(wav, text)
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in rt.lipsync.loading))
        self.assertFalse(player.task.done())
        self.assertEqual(player.remaining(), 0.0)
        self.assertFalse(rt.lipsync.is_speaking())
        return wav, player

    async def test_host_mic_flushes_a_queued_public_wav(self):
        rt = self.rt
        wav, player = await self.queued_public_line("queued_public.wav", "An old public line.")
        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})
        self.assertTrue(await wait_for(lambda: [m for m in rt.studio.got if m.get("type") == "interrupt"]),
                        "the host mic stops the queued public line")
        self.assertTrue(await wait_for(lambda: player.task.done()))
        rt.lipsync.hold[wav.name].set()
        await asyncio.sleep(0.4)
        self.assertNotIn(("twitch", "An old public line."), rt.speeches())
        self.assertFalse(rt.lipsync.is_speaking())
        await ws.send_json({"type": "host_mic", "active": False})
        await ws.close()

    async def test_viewer_reply_waits_for_a_queued_public_wav(self):
        rt = self.rt
        wav, player = await self.queued_public_line("queued_public_2.wav", "Another queued line.")
        self.assertTrue(rt.voice.public_voice_busy())
        await self.callback(mention("you there?", 3))
        await asyncio.sleep(0.5)
        self.assertEqual([g for g in self.ai.generations if g[0] == "twitch"], [], "no reply over the queued line")
        rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in rt.speeches(), 8.0),
                        rt.speeches())
        sources = [text for _, text in rt.speeches()]
        self.assertEqual(sources[:2], ["Another queued line.", "Viewer reply here."])

    async def test_a_playing_segment_is_no_longer_unplayed(self):
        rt = self.rt
        player = rt.new_segment_player(prov=rt.modes.stamp("twitch"))
        player.push_wav(write_wav(self.ai.tmp / "long.wav", seconds=1.0), "A longer public line.")
        player.push_wav(write_wav(self.ai.tmp / "second.wav", seconds=2.0), "And a second.")
        player.close()
        self.assertTrue(player.has_unplayed())
        self.assertTrue(await wait_for(lambda: ("twitch", "A longer public line.") in rt.speeches()))
        self.assertTrue(player.has_unplayed())             # the second segment still waits its turn
        self.assertTrue(await wait_for(lambda: ("twitch", "And a second.") in rt.speeches()))
        self.assertFalse(player.task.done())                # still playing the last segment
        self.assertFalse(player.has_unplayed())

    async def test_host_activity_leaves_a_private_owner_alone_over_a_queued_public_wav(self):
        """A private turn owns the conversation while an older public line is still queued: host activity must not
        fire an interrupt that would cut the private owner's reply."""
        rt = self.rt
        wav, player = await self.queued_public_line("queued_under_private.wav", "A queued public line.")
        private = server.ChatTurn()
        rt._chat_turn = private
        try:
            await rt.voice.stop_public_voice()
            self.assertEqual([m for m in rt.studio.got if m.get("type") == "interrupt"], [])
            self.assertFalse(private.barged)
            self.assertTrue(player.has_unplayed())
        finally:
            private.finish()
            rt._chat_turn = None
            rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: player.task.done()))

    async def test_host_activity_never_flushes_a_private_queued_wav(self):
        rt = self.rt
        wav = write_wav(self.ai.tmp / "queued_private.wav")
        rt.lipsync.hold[wav.name] = threading.Event()
        player = rt.new_segment_player()                  # private reply (no public source)
        player.push_wav(wav, "A private line.")
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in rt.lipsync.loading))
        await rt.voice.stop_public_voice()
        self.assertEqual([m for m in rt.studio.got if m.get("type") == "interrupt"], [])
        rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: ("", "A private line.") in rt.speeches()))


class DelayedWavAcrossBargeTests(AppCase):
    async def test_public_wav_released_after_the_host_replacement_never_plays(self):
        """A public reply's WAV is still loading when the host barges in. The host's reply plays; when the old
        load finally returns it belongs to a stale playback generation: no old speech event, subtitle, audio or
        emote, and the active speech stays the host's."""
        rt = self.rt
        held = threading.Event()
        rt.decisions.decide = AsyncMock(side_effect=lambda text, src: Decision(
            source="reply", emote="old_emote" if "Viewer" in text else "host_emote"))
        orig_synth = self.ai.synthesize_tts

        async def synth(text, emotion=None, **kw):
            path = await orig_synth(text, emotion=emotion, **kw)
            if "Viewer reply" in text:
                rt.lipsync.hold[path.name] = held
            return path
        self.ai.synthesize_tts = synth
        await self.callback(mention("say hi", 4))
        self.assertTrue(await wait_for(lambda: bool(rt.lipsync.loading)))
        gen_before = rt.lipsync.playback_generation()
        resp = await self.client.post("/api/chat", json={"message": "wait, me first"})
        self.assertTrue((await resp.json())["ok"])
        self.assertGreater(rt.lipsync.playback_generation(), gen_before)
        self.assertEqual(rt._active_speech["text"], "Host reply here.")
        held.set()
        await asyncio.sleep(0.4)
        old = [m for m in rt.studio.got + rt.obs.got if "Viewer reply" in json.dumps(m)]
        self.assertEqual(old, [])
        self.assertNotIn("old_emote", [getattr(d, "emote", None) for d in rt.applied])
        self.assertEqual(rt._subtitle, "Host reply here.")
        self.assertEqual(rt._active_speech["text"], "Host reply here.")
        self.assertNotIn("reply", [lane for lane, _ in rt.onair_lines])


class CommentaryPreAudioTests(AppCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.ai.public_voice_inline = True      # public speech streams: LLM -> phrase gate -> Fish PCM

    async def test_time_sensitive_streamed_beat_reaches_audio(self):
        """Fixed race 1 (was CURRENT BEHAVIOUR): the streamed narrator installs its own turn as the voice owner
        before the first phrase check; the time-sensitive freshness check no longer counts that turn as busy, so a
        valid time-sensitive beat is voiced and recorded (once, no retry)."""
        self.assertTrue(self.rt.enqueue_commentary(beat(time_sensitive=True)))
        self.assertTrue(await wait_for(lambda: ("commentary", "Ooh, the tank.") in self.rt.speeches()),
                        self.rt.speeches())
        self.assertTrue(await self.idle())
        self.assertEqual([src for src, _ in self.rt.speeches()], ["commentary", "commentary"])
        self.assertEqual([k for k, _ in self.rt.onair_lines], ["commentary"])
        self.assertEqual(len([g for g in self.ai.generations if g[0] == "commentary"]), 1)

    async def test_time_sensitive_beat_still_yields_to_a_genuinely_busy_voice(self):
        """The host starting to talk, or ANOTHER turn owning the voice, before her first audio still stops a
        time-sensitive beat silently (only her own turn is exempt)."""
        voice = self.rt.voice
        for case in ("host_mic", "other_turn"):
            with self.subTest(case=case):
                other = server.ChatTurn()

                async def hook(stage, case=case, other=other):
                    if stage != "before_gate_0":
                        return
                    if case == "host_mic":
                        voice.studio_mic.set_active("tab", True)
                    else:
                        self.rt._chat_turn = other          # someone else holds the voice now
                self.ai.stream_hooks["commentary"] = hook
                n = len(self.ai.generations)
                self.assertTrue(self.rt.enqueue_commentary(beat(time_sensitive=True, kind=f"goal_{case}",
                                                                facts={"event": f"goal_{case}"})))
                self.assertTrue(await wait_for(lambda: len(self.ai.generations) > n))
                self.assertTrue(await wait_for(lambda: self.rt.commentary_status()["phase"] == "idle"))
                await asyncio.sleep(0.3)
                self.assertEqual(self.rt.speeches(), [])
                self.assertEqual(self.rt.onair_lines, [])
                voice.studio_mic.set_active("tab", False)
                other.finish()
                if self.rt._chat_turn is other:
                    self.rt._chat_turn = None
                self.assertTrue(await self.idle())

    async def test_viewer_mention_just_before_first_audio_wins(self):
        """A viewer mention lands after the narration line was generated but before its first audio: the
        narrator yields silently; the viewer reply is spoken; the narration's chat watermark does not advance and
        the beat is not retried."""
        rt = self.rt
        await self.callback(chatter("that jump was wild", 1))
        asked = asyncio.Event()

        async def hook(stage):
            if stage == "before_gate_0" and not asked.is_set():
                asked.set()
                await self.callback(mention("what's up?", 5))
        self.ai.stream_hooks["commentary"] = hook
        self.assertTrue(rt.enqueue_commentary(beat()))
        self.assertTrue(await wait_for(lambda: ("twitch", "Streamed viewer reply.") in rt.speeches(), 8.0),
                        rt.speeches())
        self.assertTrue(await self.idle())
        self.assertNotIn("commentary", [src for src, _ in rt.speeches()])
        self.assertEqual(len([g for g in self.ai.generations if g[0] == "commentary"]), 1)
        # the narrator's view of new chat (untagged lines) is unchanged: its watermark did not advance
        self.assertEqual([e.text for e in rt.twitch_context.new_human_chat(CH) if not e.mention],
                         ["that jump was wild"])

    async def test_viewer_mention_after_first_audio_waits_for_the_narrator(self):
        rt = self.rt
        asked = asyncio.Event()

        async def hook(stage):
            if stage == "after_audio_0" and not asked.is_set():
                asked.set()
                await self.callback(mention("what's up?", 6))
        self.ai.stream_hooks["commentary"] = hook
        self.assertTrue(rt.enqueue_commentary(beat()))
        self.assertTrue(await wait_for(lambda: len(rt.speeches()) >= 3, 8.0), rt.speeches())
        sources = [src for src, _ in rt.speeches()]
        self.assertEqual(sources[:3], ["commentary", "commentary", "twitch"])
        self.assertTrue(await wait_for(lambda: rt.onair_lines and rt.onair_lines[0][0] == "commentary"))


# ---------------------------------------------------------------------------------------------- the owner itself
class FakeDiscordVoice:
    """A future host input source (e.g. a Discord voice chat): registers without any change to the owner."""

    name = "discord_voice"

    def __init__(self) -> None:
        self.talking = False

    def speaking(self) -> bool:
        return self.talking


def bare_runtime(**over: Any) -> SimpleNamespace:
    lip = SimpleNamespace(is_speaking=lambda: False)
    rt = SimpleNamespace(_chat_turn=None, _segment_player=None, _active_speech=None, lipsync=lip,
                         rig=SimpleNamespace(get_interaction_state=lambda: "idle"), fish_duplex=None,
                         handle_interrupt=lambda barge=True: {"interrupted": True, "spoken": ""}, broadcast_json=AsyncMock())
    for key, value in over.items():
        setattr(rt, key, value)
    return rt


class VoiceAdmissionOwnerTests(unittest.IsolatedAsyncioTestCase):
    def owner(self, mode: str = "auto", **over: Any):
        from modules.public_sink import ModeEpochs
        from modules.voice_admission import VoiceAdmission
        modes = ModeEpochs(mode)
        rt = bare_runtime(**over)
        return VoiceAdmission(rt, modes), rt, modes

    def test_default_host_inputs_are_studio_mic_and_fish_call(self):
        voice, _rt, _ = self.owner()
        self.assertEqual(voice.host_inputs.names(), ["studio_mic", "fish_call"])

    def test_a_new_host_input_source_registers_and_unregisters(self):
        voice, _rt, _ = self.owner()
        discord = FakeDiscordVoice()
        unregister = voice.host_inputs.register(discord)
        self.assertFalse(voice.host_voice_busy())
        discord.talking = True
        self.assertTrue(voice.host_voice_busy())
        self.assertTrue(voice.public_voice_busy())
        unregister()
        self.assertFalse(voice.host_voice_busy())
        self.assertNotIn("discord_voice", voice.host_inputs.names())

    def test_studio_mic_and_fish_call_make_the_host_busy(self):
        voice, rt, _ = self.owner()
        voice.studio_mic.set_active("tab-1", True)
        self.assertTrue(voice.host_voice_busy())
        voice.studio_mic.set_active("tab-1", False)
        self.assertFalse(voice.host_voice_busy())
        rt.fish_duplex = SimpleNamespace(active_session_id="call-1")
        self.assertTrue(voice.host_voice_busy())
        rt.fish_duplex = None
        rt.rig = SimpleNamespace(get_interaction_state=lambda: "listening")
        self.assertTrue(voice.host_voice_busy())

    def test_modes(self):
        voice, _rt, modes = self.owner("auto")
        self.assertEqual((voice.public_lanes_open(), modes.stamp("cohost").public), (True, False))
        self.assertFalse(voice.public_voice_busy())
        modes.switch("stream")
        self.assertEqual((voice.public_lanes_open(), modes.stamp("cohost").public), (True, True))
        self.assertFalse(voice.public_voice_busy())
        modes.switch("personal")
        self.assertEqual((voice.public_lanes_open(), modes.stamp("cohost").public), (False, False))
        self.assertTrue(voice.public_voice_busy())
        self.assertEqual(voice.status()["mode"], "personal")

    def test_personal_mode_refuses_a_public_claim_but_admits_the_host(self):
        voice, rt, _ = self.owner("personal")
        public = server.ChatTurn()
        self.assertFalse(voice.try_claim_public(public, lane="twitch"))
        self.assertIsNone(rt._chat_turn)
        host, prev, _info = voice.admit_private_turn(voice.modes.stamp("cohost"))
        self.assertIs(rt._chat_turn, host)
        self.assertIsNone(prev)

    def test_claim_and_identity_checked_release(self):
        voice, rt, _ = self.owner()
        first = server.ChatTurn()
        self.assertTrue(voice.try_claim_public(first, lane="twitch"))
        self.assertIs(rt._chat_turn, first)
        self.assertIs(voice.lane_turn("twitch"), first)
        self.assertFalse(voice.try_claim_public(server.ChatTurn(), lane="commentary"))   # the voice is held
        host, prev, info = voice.admit_private_turn(voice.modes.stamp("cohost"))                                 # the host barges
        self.assertIs(prev, first)
        self.assertIsNotNone(info)
        voice.release_turn(first)                      # the old public owner's cleanup never drops the host
        self.assertIs(rt._chat_turn, host)
        self.assertIsNone(voice.lane_turn("twitch"))

    async def test_stop_public_voice_clears_narration_prep_without_interrupting(self):
        voice, rt, _ = self.owner()
        prep = server.ChatTurn()
        voice.reserve_public(prep, lane="commentary")
        calls = []
        rt.handle_interrupt = lambda barge=True: calls.append(1) or {"interrupted": True, "spoken": ""}
        await voice.stop_public_voice()
        self.assertTrue(prep.barged)
        self.assertEqual(calls, [])
        rt.broadcast_json.assert_not_awaited()

    async def test_stop_public_voice_stops_a_public_owner_and_never_private_speech(self):
        voice, rt, _ = self.owner()
        public = server.ChatTurn()
        voice.try_claim_public(public, lane="twitch")
        calls = []
        rt.handle_interrupt = lambda barge=True: calls.append(1) or {"interrupted": True, "spoken": "hi"}
        await voice.stop_public_voice()
        self.assertEqual(calls, [1])
        rt.broadcast_json.assert_awaited_once_with({"type": "interrupt", "interrupted": True, "spoken": "hi"})
        voice.release_turn(public)
        host, _prev, _info = voice.admit_private_turn(voice.modes.stamp("cohost"))
        rt.lipsync = SimpleNamespace(is_speaking=lambda: True)
        rt._active_speech = {"source": "", "text": "private"}
        await voice.stop_public_voice()
        self.assertEqual(calls, [1])                   # private speech is never stopped by host activity


class CommentaryReviewWindowTests(AppCase):
    """The outbound review (a model call) runs between the narrator's pre-audio checks and its first audio. Anything
    that changes while the review is in flight must still be honoured before a single sound is made."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.ai.public_voice_inline = True
        self.rt.config.data["ai"]["twitchOutputReview"] = True     # the model review is the window under test

    async def test_beat_that_expires_during_review_is_never_heard(self):
        self.ai.review_delay = 0.8
        self.assertTrue(self.rt.enqueue_commentary(beat(expires_at=time.monotonic() + 0.4)))
        self.assertTrue(await wait_for(lambda: [g for g in self.ai.generations if g[0] == "commentary"]))
        self.assertTrue(await wait_for(lambda: self.rt.commentary_status()["phase"] == "idle", 6.0))
        await asyncio.sleep(0.3)
        self.assertEqual(self.rt.speeches(), [])
        self.assertEqual(self.rt.onair_lines, [])

    async def test_viewer_mention_during_review_goes_first(self):
        rt = self.rt
        asked = asyncio.Event()
        orig = self.ai._complete

        async def complete(messages, **kw):
            if "Ooh, the tank" in json.dumps(messages) and not asked.is_set():
                asked.set()
                await self.callback(mention("what's up?", 7))
                await asyncio.sleep(0.05)
            return await orig(messages, **kw)
        self.ai.gateway.complete.side_effect = complete
        self.assertTrue(rt.enqueue_commentary(beat()))
        self.assertTrue(await wait_for(lambda: ("twitch", "Streamed viewer reply.") in rt.speeches(), 8.0),
                        rt.speeches())
        self.assertTrue(await self.idle())
        self.assertTrue(asked.is_set())
        self.assertNotIn("commentary", [src for src, _ in rt.speeches()])


class StudioModeConfigTests(unittest.TestCase):
    def test_sanitizer_and_default(self):
        from core.config import DEFAULT_STUDIO_CFG, default_config, sanitize_studio_patch, studio_mode
        self.assertEqual(DEFAULT_STUDIO_CFG, {"mode": "auto"})
        self.assertEqual(default_config()["studio"], {"mode": "auto"})
        for mode in ("auto", "personal", "stream"):
            self.assertEqual(sanitize_studio_patch({"mode": mode}), {"mode": mode})
        for bad in ({"mode": "STREAM"}, {"mode": 1}, {"mode": None}, {"other": "x"}, [], "stream", None):
            self.assertEqual(sanitize_studio_patch(bad), {})
        self.assertEqual(studio_mode({}), "auto")
        self.assertEqual(studio_mode({"studio": {"mode": "bogus"}}), "auto")
        self.assertEqual(studio_mode({"studio": {"mode": "stream"}}), "stream")

    def test_saved_settings_without_or_with_a_bad_studio_section_load_as_auto(self):
        from core.config import ConfigStore
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            path.write_text(json.dumps({"ai": {"twitchChannel": "example"}}), encoding="utf-8")
            self.assertEqual(ConfigStore(path).data["studio"], {"mode": "auto"})
            path.write_text(json.dumps({"studio": {"mode": "chaos", "extra": 1}}), encoding="utf-8")
            self.assertEqual(ConfigStore(path).data["studio"], {"mode": "auto"})
            path.write_text(json.dumps({"studio": {"mode": "personal"}}), encoding="utf-8")
            self.assertEqual(ConfigStore(path).data["studio"], {"mode": "personal"})


class StudioModeAppTests(AppCase):
    async def set_mode(self, mode: str) -> None:
        resp = await self.client.post("/api/config", json={"studio": {"mode": mode}, "save": False})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.rt.config.data["studio"]["mode"], mode)

    async def test_unknown_mode_is_dropped(self):
        self.rt.config.data["studio"] = {"mode": "auto"}
        await self.client.post("/api/config", json={"studio": {"mode": "loud"}, "save": False})
        self.assertEqual(self.rt.config.data["studio"], {"mode": "auto"})

    async def test_personal_mode_keeps_both_public_lanes_silent_and_still_answers_the_host(self):
        await self.set_mode("personal")
        await self.callback(mention("are you live?", 7))
        self.assertFalse(self.rt.enqueue_commentary(beat()))
        await asyncio.sleep(0.5)
        self.assertEqual(self.ai.generations, [])
        self.assertEqual(self.rt.speeches(), [])
        self.assertTrue(self.rt.twitch_context.has_entries(CH))       # still context for later, never a reply
        self.assertFalse(self.rt.twitch_replies.has_pending())
        resp = await self.client.post("/api/chat", json={"message": "just us tonight"})
        self.assertTrue((await resp.json())["ok"])
        self.assertEqual([src for src, _ in self.rt.speeches()], [""])
        self.assertEqual(self.rt.onair_lines, [])

    async def test_switching_to_personal_drops_what_was_queued_for_the_public_lanes(self):
        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})     # holds the lanes so the mention stays queued
        await asyncio.sleep(0.05)
        await self.callback(mention("hello?", 8))
        self.assertTrue(self.rt.twitch_replies.has_pending())
        await self.set_mode("personal")
        self.assertFalse(self.rt.twitch_replies.has_pending())
        await ws.send_json({"type": "host_mic", "active": False})
        await asyncio.sleep(0.6)
        self.assertEqual(self.ai.generations, [])
        await ws.close()

    def spy_private_writes(self) -> dict[str, Any]:
        spies = {"begin": AsyncMock(return_value=41), "abort": AsyncMock(), "commit": Mock(),
                 "mood": AsyncMock()}
        self.ai.begin_turn = spies["begin"]
        self.ai.abort_turn = spies["abort"]
        self.rt.commit_context = spies["commit"]
        self.rt.memory.record_session_mood = spies["mood"]
        return spies

    async def test_stream_mode_host_replies_go_on_air(self):
        """Stream mode: the host is her co-host on air. Her reply is public - the OBS voice, the on-air ledger -
        and nothing of the turn enters her private history or memory."""
        await self.set_mode("stream")
        spies = self.spy_private_writes()
        self.rt.memory.last_recall = [{"text": "PRIVATE-RECALL: a private memory"}]
        await self.callback(mention("hi!", 9))
        self.assertTrue(await wait_for(lambda: ("twitch", "Viewer reply here.") in self.rt.speeches()))
        self.assertTrue(await self.idle())
        resp = await self.client.post("/api/chat", json={"message": "co-host here"})
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["reply"], "Co-host reply here.")
        self.assertEqual(data["memories"], [])
        host_speech = [m for m in self.rt.studio.got if m.get("type") == "speech" and m.get("text") == "Co-host reply here."]
        self.assertEqual(len(host_speech), 1)
        self.assertEqual(host_speech[0].get("source"), "cohost")
        on_obs = [m for m in self.rt.obs.got if m.get("type") == "speech" and m.get("text") == "Co-host reply here."]
        self.assertEqual(len(on_obs), 1)
        self.assertTrue(on_obs[0].get("audioUrl"))                                     # heard on the OBS voice
        self.assertTrue(await wait_for(lambda: len(self.rt.onair_lines) == 2))
        self.assertEqual(self.rt.onair_lines, [("reply", "Viewer reply here."), ("reply", "Co-host reply here.")])
        self.assertEqual(self.rt.onair_lanes, ["twitch", "cohost"])
        self.assertEqual([lane for lane, _ in self.ai.generations], ["twitch", "cohost"])
        spies["begin"].assert_not_awaited()
        spies["commit"].assert_not_called()
        spies["mood"].assert_not_awaited()
        self.assertEqual(self.ai.history, [])
        self.assertTrue(await self.idle())

    async def test_streamed_on_air_host_reply_is_screened_and_reaches_obs(self):
        await self.set_mode("stream")
        self.ai.public_voice_inline = True
        resp = await self.client.post("/api/chat", json={"message": "streamed co-host"})
        self.assertTrue((await resp.json())["ok"])
        self.assertEqual(self.ai.generations, [("cohost", "streamed co-host")])
        self.assertIn(("cohost", "Streamed co-host reply."), self.rt.speeches())
        self.assertTrue(await wait_for(lambda: [m for m in self.rt.obs.got
                                                if m.get("type") == "pcm_start" and m.get("source") == "cohost"]))
        self.assertTrue(await wait_for(lambda: ("reply", "Streamed co-host reply. Second part.") in self.rt.onair_lines))
        self.assertTrue(await self.idle())

    async def test_an_on_air_host_reply_the_outbound_guard_blocks_is_never_heard(self):
        await self.set_mode("stream")
        self.ai.public_voice_inline = True
        self.rt.config.data["ai"]["twitchOutputReview"] = True
        self.ai.gateway.complete.side_effect = AsyncMock(return_value='{"reply":"block"}')
        resp = await self.client.post("/api/chat", json={"message": "say something bad"})
        self.assertFalse((await resp.json())["ok"])
        self.assertEqual([s for s in self.rt.speeches() if s[0] == "cohost"], [])
        self.assertFalse([m for m in self.rt.obs.got if m.get("source") == "cohost"])
        self.assertEqual(self.rt.onair_lines, [])
        self.assertTrue(await self.idle())

    async def test_on_air_host_replies_are_ledger_replies_without_a_source_message(self):
        """The real StudioRuntime.onair_record on a real on-air ledger (temp file): an on-air reply to the host is a
        `reply` row with no source message, so a moderator's targeted delete / timeout never matches it; a full
        chat clear removes every reply row, including these."""
        from modules.onair_ledger import OnAirLedger
        with tempfile.TemporaryDirectory() as d:
            ledger = OnAirLedger.open(Path(d) / "onair.db")
            try:
                self.rt.onair = ledger
                self.rt.onair_channel = lambda: CH
                self.ai.last_route = {}
                self.assertTrue(await server.StudioRuntime.onair_record(self.rt, "cohost", "Co-host line on air.",
                                                                        channel=CH))
                self.assertTrue(await server.StudioRuntime.onair_record(self.rt, "twitch", "A viewer reply.",
                                                                        channel=CH, msg_id="m1", login="mallory"))
                self.assertEqual(ledger.count(CH), {"reply": 2})
                self.assertIn("Co-host line on air.", ledger.render(CH, kinds=("reply",)))
                ledger.purge(CH, msg_id="m1")
                ledger.purge(CH, login="mallory")
                self.assertEqual(ledger.count(CH), {"reply": 1})
                self.assertIn("Co-host line on air.", ledger.render(CH, kinds=("reply",)))
                ledger.purge(CH, full_clear=True)
                self.assertEqual(ledger.count(CH), {})
                delivered = [r for r in self.rt.receipts.recent() if r.get("kind") == "delivered" or "lane" in r]
                self.assertIn("cohost", json.dumps(delivered))
            finally:
                ledger.close()

    async def test_auto_mode_host_replies_stay_private(self):
        """Auto keeps today's host behaviour exactly: private speech, private history and memory, never on air."""
        await self.set_mode("auto")
        spies = self.spy_private_writes()
        resp = await self.client.post("/api/chat", json={"message": "just between us"})
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["reply"], "Host reply here.")
        host_speech = [m for m in self.rt.studio.got if m.get("type") == "speech" and m.get("text") == "Host reply here."]
        self.assertEqual(len(host_speech), 1)
        self.assertNotIn("source", host_speech[0])
        self.assertFalse([m for m in self.rt.obs.got if "Host reply" in json.dumps(m)])   # never on the OBS voice
        self.assertEqual(self.rt.onair_lines, [])                                          # never in the ledger
        self.assertEqual([lane for lane, _ in self.ai.generations], ["chat"])
        spies["begin"].assert_awaited_once()
        spies["commit"].assert_called_once()
        self.assertTrue(await wait_for(lambda: spies["mood"].await_count == 1))
        self.assertTrue(await self.idle())

    async def test_host_mic_never_flushes_an_on_air_host_reply(self):
        """An on-air reply to the host belongs to the host's conversation, not to a public lane: host activity
        leaves it alone, exactly like a private reply."""
        rt = self.rt
        wav = write_wav(self.ai.tmp / "queued_cohost.wav")
        rt.lipsync.hold[wav.name] = threading.Event()
        rt.modes.switch("stream")
        player = rt.new_segment_player(prov=rt.modes.stamp("cohost"))
        self.assertTrue(player.public)
        player.push_wav(wav, "An on-air line to the host.")
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in rt.lipsync.loading))
        await rt.voice.stop_public_voice()
        self.assertEqual([m for m in rt.studio.got if m.get("type") == "interrupt"], [])
        rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: ("cohost", "An on-air line to the host.") in rt.speeches()))
        self.assertTrue(await wait_for(lambda: player.task.done()))

    async def test_barging_an_on_air_host_reply_never_rewrites_private_history(self):
        rt = self.rt
        recorded = Mock()
        self.ai.record_interruption = recorded
        rt.modes.switch("stream")
        player = rt.new_segment_player(prov=rt.modes.stamp("cohost"))
        player.push_wav(write_wav(self.ai.tmp / "long_cohost.wav", seconds=2.0), "A long on-air answer for the host.")
        self.assertTrue(await wait_for(lambda: ("cohost", "A long on-air answer for the host.") in rt.speeches()))
        info = rt.handle_interrupt()
        self.assertTrue(info["interrupted"])
        recorded.assert_not_called()
        player.close()

    async def test_barging_a_classic_on_air_host_reply_never_rewrites_private_history(self):
        """Classic delivery (one WAV, no segment player) of an on-air reply to the host, cut off mid-speech."""
        await self.set_mode("stream")
        recorded = Mock()
        self.ai.record_interruption = recorded

        async def long_synth(text, emotion=None, **_kw):
            self.ai.synth.append(text)
            return write_wav(self.ai.tmp / "long_classic.wav", seconds=2.0)
        self.ai.synthesize_tts = long_synth
        resp = await self.client.post("/api/chat", json={"message": "tell the stream a story"})
        self.assertTrue((await resp.json())["ok"])
        self.assertEqual(self.rt._active_speech["source"], "cohost")
        self.assertTrue(self.rt.lipsync.is_speaking())
        info = self.rt.handle_interrupt()
        self.assertTrue(info["interrupted"])
        recorded.assert_not_called()
        # control: the same cut-off of a private reply IS recorded against her private history
        await self.set_mode("auto")
        resp = await self.client.post("/api/chat", json={"message": "a private story"})
        self.assertTrue((await resp.json())["ok"])
        self.assertTrue(self.rt.lipsync.is_speaking())
        self.rt.handle_interrupt()
        recorded.assert_called_once()


# ------------------------------------------------------------------------------------- one-way memory rule
PRIVATE_NOTE = "PRIVATE-NOTE: the host's sister is visiting on Friday."
PRIVATE_HISTORY = "PRIVATE-HISTORY: my bank pin is 4321"
PRIVATE_RECALL = "PRIVATE-RECALL: the host had surgery last week."
PRIVATE_SPOKEN = "PRIVATE-SPOKEN: about the surgery"
PRIVATE_SCREEN = "PRIVATE-SCREEN: the host's messages are open"
PRIVATE_MARKERS = ("PRIVATE-NOTE", "PRIVATE-HISTORY", "PRIVATE-RECALL", "PRIVATE-SPOKEN", "PRIVATE-SCREEN")
ON_AIR_LEDGER = "ON-AIR-LEDGER: you already told the stream the tank is rolling."


class MemoryRuleTests(AppCase):
    """Personal memory (private history, private running notes, recalled memories, private interruption notes)
    never reaches a public prompt, in any Studio mode. Each public prompt is rendered by the REAL
    AICompanion._messages from exactly the context server.build_app hands it, with private state seeded."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from modules.ai_companion import AICompanion
        real = AICompanion(self.ai.tmp / "audio")
        real.history = [{"role": "user", "content": PRIVATE_HISTORY}, {"role": "assistant", "content": "Noted."}]
        real.notes = SimpleNamespace(block=lambda: PRIVATE_NOTE, adopt=lambda: None, after_turn=lambda *_: None,
                                     clear=lambda: None)
        real._interrupted_ctx = {"spoken": PRIVATE_SPOKEN, "unspoken": "rest", "at": time.monotonic()}
        # a Screen Watch view captured while the host was private (no on-air tag)
        self.rt._vision_watch_active = True
        self.rt._live_screen_obs = {"text": PRIVATE_SCREEN, "model": "vision-model", "at": time.monotonic(),
                                    "source": "desktop", "sourceLabel": "Primary Monitor", "hash": ""}
        self.real = real

        async def begin_turn(text):                  # a private turn opens in history first, as the real one does
            real.history.append({"role": "user", "content": text})
            return len(real.history)
        self.ai.begin_turn = begin_turn
        self.ai.persona = real.persona
        self.ai._messages = real._messages          # the real renderer, private state included
        self.rendered: list[tuple[str, str]] = []
        self.private_recalls = 0
        orig_generate = self.ai.generate_reply

        async def generate(text, context, **kw):
            lane = ("cohost" if FakeAI.is_cohost(context)
                    else "twitch" if kw.get("reply_guard") is not None else "chat")
            self.rendered.append((lane, json.dumps(real._messages(context, kw.get("screen_observation")))))
            return await orig_generate(text, context, **kw)
        self.ai.generate_reply = generate

        async def local_complete(messages, lane):
            self.rendered.append((lane, json.dumps(messages)))
            return "The tank is rolling, everyone."
        self.ai.local_complete = local_complete
        orig_stream = self.ai.generate_reply_with_voice

        async def streamed(text, ctx, **kw):
            msgs = kw.get("messages")
            lane = "cohost" if FakeAI.is_cohost(ctx) else kw.get("lane", "chat")
            self.rendered.append((lane, json.dumps(msgs if msgs is not None
                                                   else real._messages(ctx, kw.get("screen_observation")))))
            return await orig_stream(text, ctx, **kw)
        self.ai.generate_reply_with_voice = streamed

        async def prompt_context(query, **_k):
            self.private_recalls += 1
            return PromptContext(pinned=PRIVATE_RECALL)
        self.rt.prompt_context = prompt_context
        self.ledger_kinds: list[Any] = []

        def onair_block(skip=(), kinds=None):
            self.ledger_kinds.append(kinds)
            return ON_AIR_LEDGER
        self.rt.onair_block = onair_block

    async def set_mode(self, mode: str) -> None:
        resp = await self.client.post("/api/config", json={"studio": {"mode": mode}, "save": False})
        self.assertEqual(resp.status, 200)

    async def host_turn(self, message: str) -> str:
        resp = await self.client.post("/api/chat", json={"message": message})
        data = await resp.json()
        self.assertTrue(data["ok"], data)
        self.assertTrue(await self.idle())
        return data["reply"]

    def prompts(self, lane: str) -> list[str]:
        return [blob for ln, blob in self.rendered if ln == lane]

    def assert_public_prompts_clean(self) -> None:
        public = [blob for lane, blob in self.rendered if lane in ("twitch", "commentary", "cohost")]
        self.assertTrue(public, self.rendered)
        for blob in public:
            for marker in PRIVATE_MARKERS:
                self.assertNotIn(marker, blob)
        self.assertIn(self.real.persona[:40], public[0])     # the same persona; only the private lane is left out

    async def run_lanes(self) -> None:
        resp = await self.client.post("/api/chat", json={"message": "remember my news?"})   # a private turn first
        self.assertTrue((await resp.json())["ok"])
        self.assertTrue(await self.idle())
        await self.callback(chatter("gg", 10))
        await self.callback(mention("what's new?", 11))
        self.assertTrue(await wait_for(lambda: any(lane == "twitch" for lane, _ in self.rendered)))
        self.assertTrue(await self.idle())
        self.assertTrue(self.rt.enqueue_commentary(beat()))
        self.assertTrue(await wait_for(lambda: any(lane == "commentary" for lane, _ in self.rendered)))
        self.assertTrue(await self.idle())

    async def test_private_turns_do_see_private_memory(self):
        """Control: the seeded private state really is in a private prompt (so the clean checks mean something)."""
        resp = await self.client.post("/api/chat", json={"message": "remember my news?"})
        self.assertTrue((await resp.json())["ok"])
        private = [blob for lane, blob in self.rendered if lane == "chat"]
        self.assertTrue(private and all(m in private[0] for m in ("PRIVATE-NOTE", "PRIVATE-HISTORY", "PRIVATE-RECALL",
                                                                  "PRIVATE-SCREEN")), private)

    async def test_public_prompts_never_carry_private_memory_in_auto_mode(self):
        await self.run_lanes()
        self.assert_public_prompts_clean()
        self.assertEqual(self.private_recalls, 1)           # only the private turn asked for a memory recall

    async def test_public_prompts_never_carry_private_memory_in_stream_mode(self):
        """Stream mode: the host's own turn is public too (on air), so every prompt - the host's, Twitch's and
        the narrator's - is clean, and no memory recall runs at all."""
        await self.set_mode("stream")
        await self.run_lanes()
        self.assertEqual({lane for lane, _ in self.rendered}, {"cohost", "twitch", "commentary"})
        self.assert_public_prompts_clean()
        self.assertEqual(self.private_recalls, 0)

    async def test_stream_mode_host_prompt_is_public_safe(self):
        """The host's on-air prompt: the same persona, the on-air ledger and the co-host instruction; never the
        private notes, history, recall or interruption note. Classic and streamed generation alike."""
        for streamed in (False, True):
            with self.subTest(streamed=streamed):
                self.rendered.clear()
                self.ai.public_voice_inline = streamed
                await self.set_mode("stream")
                await self.host_turn(f"what did we say on air? {streamed}")
                host = self.prompts("cohost")
                self.assertEqual(len(host), 1, self.rendered)
                for marker in PRIVATE_MARKERS:
                    self.assertNotIn(marker, host[0])
                self.assertIn(self.real.persona[:40], host[0])
                self.assertIn(ON_AIR_LEDGER, host[0])
                self.assertIn(json.dumps(server.COHOST_ON_AIR_INSTRUCTION)[1:-1], host[0])
        self.assertEqual(self.private_recalls, 0)
        self.assertEqual(self.ledger_kinds, [("reply",), ("reply",)])     # her on-air replies, never narration

    async def test_the_on_air_thread_with_the_host_carries_over_and_ends_with_stream_mode(self):
        await self.set_mode("stream")
        first = await self.host_turn("FIRST-ON-AIR-LINE from the host")
        await self.host_turn("and now?")
        second = self.prompts("cohost")[-1]
        self.assertIn("FIRST-ON-AIR-LINE from the host", second)
        self.assertIn(first, second)
        for marker in PRIVATE_MARKERS:
            self.assertNotIn(marker, second)
        await self.set_mode("auto")
        await self.set_mode("stream")
        await self.host_turn("fresh start?")
        self.assertNotIn("FIRST-ON-AIR-LINE", self.prompts("cohost")[-1])

    async def test_private_host_turns_never_get_the_on_air_ledger(self):
        """Auto and personal keep the private host prompt exactly as it was: no on-air ledger recall added."""
        for mode in ("auto", "personal"):
            with self.subTest(mode=mode):
                self.rendered.clear()
                await self.set_mode(mode)
                await self.host_turn(f"just us ({mode})")
                private = self.prompts("chat")
                self.assertEqual(len(private), 1, self.rendered)
                self.assertNotIn("ON-AIR-LEDGER", private[0])
                self.assertNotIn(json.dumps(server.COHOST_ON_AIR_INSTRUCTION)[1:-1], private[0])
                self.assertIn("PRIVATE-NOTE", private[0])
        self.assertEqual(self.ledger_kinds, [])

    async def test_streamed_public_prompts_never_carry_private_memory(self):
        self.ai.public_voice_inline = True
        await self.run_lanes()
        self.assertEqual({lane for lane, _ in self.rendered}, {"chat", "twitch", "commentary"})
        self.assert_public_prompts_clean()

    async def test_private_replies_never_reach_the_on_air_ledger(self):
        await self.run_lanes()
        self.assertEqual([k for k, _ in self.rt.onair_lines], ["reply", "commentary"])
        self.assertNotIn("Host reply here.", json.dumps(self.rt.onair_lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
