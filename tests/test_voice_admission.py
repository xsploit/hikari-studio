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
from unittest.mock import AsyncMock, patch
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

    async def local_complete(self, messages, lane):
        self.generations.append((lane, json.dumps(messages)))
        return "The tank is rolling, everyone."

    async def generate_reply(self, text, context, *, reply_guard=None, ephemeral=False, **_kw):
        if reply_guard is None:
            self.generations.append(("chat", text))
            return "Host reply here."
        self.generations.append(("twitch", text))
        result = await reply_guard("Viewer reply here.")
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
        self.generations.append((lane, text or json.dumps(messages)))
        phrases = (["Ooh, the tank. ", "It is rolling now. "] if lane == "commentary"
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
                                         get_mood_state=lambda: {"valence": 0.0, "arousal": 0.3, "label": "calm"})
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

    def onair_block(self, skip: Any = (), kinds: Any = None) -> str:
        return ""

    async def onair_record(self, lane: str, text: str, **_k: Any) -> bool:
        self.onair_lines.append(("reply" if lane == "twitch" else "commentary", text))
        return True

    def speeches(self, lane: Lane | None = None) -> list[tuple[str, str]]:
        """(source, text) of every audible speech start a lane got: classic WAV speech and live PCM phrases."""
        out = []
        for m in (lane or self.studio).got:
            if (m.get("type") == "speech" and m.get("audioUrl")) or m.get("type") == "pcm_start":
                out.append((m.get("source", ""), m.get("text", "")))
        return out


class Intake:
    def __init__(self, on_message: Any, **_k: Any) -> None:
        self.on_message = on_message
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
    async def test_queued_public_wav_with_quiet_lipsync(self):
        """CURRENT BEHAVIOUR (review section 5, queued-player gap): a public SegmentPlayer whose next WAV is
        still loading has queued work but no audible lip-sync and no turn owner. The host mic does not stop it
        (stop_twitch_voice's playback path requires audible lip-sync), so the stale public line starts after the
        host began speaking; and the public busy check ignores the queued work, so a viewer reply claims the
        lane at the same time."""
        rt = self.rt
        wav = write_wav(self.ai.tmp / "queued_public.wav")
        rt.lipsync.hold[wav.name] = threading.Event()
        player = rt.new_segment_player(source="twitch")
        player.push_wav(wav, "An old public line.")
        player.close()
        self.assertTrue(await wait_for(lambda: wav.name in rt.lipsync.loading))
        self.assertFalse(player.task.done())
        self.assertEqual(player.remaining(), 0.0)
        self.assertFalse(rt.lipsync.is_speaking())

        ws = await self.client.ws_connect("/ws")
        await ws.send_json({"type": "host_mic", "active": True})
        await asyncio.sleep(0.1)
        self.assertEqual([m for m in rt.studio.got if m.get("type") == "interrupt"], [],
                         "the host mic did not stop the queued public line")
        rt.lipsync.hold[wav.name].set()
        self.assertTrue(await wait_for(lambda: ("twitch", "An old public line.") in rt.speeches()),
                        "the stale public line played while the host mic was open")
        await ws.send_json({"type": "host_mic", "active": False})
        await ws.close()
        self.assertTrue(await wait_for(lambda: player.task.done()))

        # the busy check ignores queued player work: with a second queued line, a viewer reply is admitted
        wav2 = write_wav(self.ai.tmp / "queued_public_2.wav")
        rt.lipsync.hold[wav2.name] = threading.Event()
        player2 = rt.new_segment_player(source="twitch")
        player2.push_wav(wav2, "Another queued line.")
        player2.close()
        self.assertTrue(await wait_for(lambda: wav2.name in rt.lipsync.loading))
        await self.callback(mention("you there?", 3))
        self.assertTrue(await wait_for(lambda: ("twitch", "you there?") in [
            (lane, text.split(": ", 1)[-1].replace("@hikari ", "")) for lane, text in self.ai.generations]),
            self.ai.generations)
        rt.lipsync.hold[wav2.name].set()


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
        """The streamed narrator installs its own turn as the voice owner before the first phrase check; the
        time-sensitive freshness check must not count that turn as busy, so the beat is voiced once."""
        self.assertTrue(self.rt.enqueue_commentary(beat(time_sensitive=True)))
        self.assertTrue(await wait_for(lambda: ("commentary", "Ooh, the tank.") in self.rt.speeches()),
                        self.rt.speeches())
        self.assertTrue(await self.idle())
        self.assertEqual([src for src, _ in self.rt.speeches()], ["commentary", "commentary"])
        self.assertEqual([k for k, _ in self.rt.onair_lines], ["commentary"])
        self.assertEqual(len([g for g in self.ai.generations if g[0] == "commentary"]), 1)

    async def test_time_sensitive_beat_still_yields_to_another_turn(self):
        other = server.ChatTurn()

        async def hook(stage):
            if stage == "before_gate_0":
                self.rt._chat_turn = other              # someone else holds the voice before her first audio
        self.ai.stream_hooks["commentary"] = hook
        self.assertTrue(self.rt.enqueue_commentary(beat(time_sensitive=True)))
        self.assertTrue(await wait_for(lambda: [g for g in self.ai.generations if g[0] == "commentary"]))
        self.assertTrue(await wait_for(lambda: self.rt.commentary_status()["phase"] == "idle"))
        await asyncio.sleep(0.3)
        self.assertEqual(self.rt.speeches(), [])
        self.assertEqual(self.rt.onair_lines, [])
        other.finish()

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
