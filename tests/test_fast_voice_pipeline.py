"""Verification: the 0.75 s streaming voice pipeline (docs/VOICE_PIPELINE_BENCHMARK.md, Upgrade #1).

  1. Fish realtime WebSocket ASR for push-to-talk (modules/fish_asr_stream.py + server.py /ws/asr): msgpack
     config -> session_started -> 1280-byte binary PCM audio frames -> 120 ms silence pad -> finalize ->
     committed transcript; batch Transcribe 2 Pro fallback with the same audio when realtime fails.
  2. Gateway `reasoning_effort` (ai.gatewayReasoningEffort, default "none") only on gateway bodies, with the
     baseten strict provider pin, gpt-5 handling and the HTTP 400 retry without the field.
  3. Fish HTTP raw PCM streaming (format "pcm", latency "low"): first block yielded BEFORE the body completes,
     odd network splits never tear a sample, and the server's SegmentPlayer forwards blocks to viewers while
     the lip-sync engine's live track is fed in lockstep.
  4. End to end on loopback: realtime ASR -> Gateway (reasoning_effort none) -> streamed PCM phrases + lip-sync.

Fully offline: every Fish / Gateway call goes to aiohttp servers on ephemeral loopback ports (port 0; never
8800). No API keys are read or sent (local URLs never receive credentials).

    py -3.13 tests/test_fast_voice_pipeline.py        (or: py -3.13 -m pytest tests/test_fast_voice_pipeline.py)
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any
from unittest.mock import AsyncMock, patch
import wave

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import msgpack  # noqa: E402
from aiohttp import FormData, WSMsgType, web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from core.config import ConfigStore, sanitize_ai_brain_patch  # noqa: E402
from modules import fish_asr_stream, http_pool, vercel_gateway  # noqa: E402
from modules.ai_companion import DEFAULT_AI_CFG, AICompanion  # noqa: E402
from modules.fish_asr_stream import (  # noqa: E402
    BLOCK_BYTES, FishAsrError, FishAsrSession, clean_transcript, config_message, pcm_to_wav, silence,
    transcribe_realtime, transcribe_with_fallback,
)
from modules.fish_tts_stream import FishTtsStreamer  # noqa: E402
from modules.lipsync import LiveLipSyncEngine  # noqa: E402
from modules.vercel_gateway import VercelGateway, build_chat_payload, local_chat_request  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
DEEPSEEK = "deepseek/deepseek-v4.1-flash"
COMMITTED = "[laughs] What   causes thunder?"
DELTAS = ["Good question, thunder is loud. ", "It is the sound lightning makes ", "when it heats the air!"]


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""), flush=True)


def pack(obj: Any) -> bytes:
    return msgpack.packb(obj, use_bin_type=True)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, raw=False)


def tone(seconds: float, rate: int = 24000, hz: float = 220.0, amp: float = 0.45) -> bytes:
    n = int(seconds * rate)
    return b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * hz * i / rate))) for i in range(n))


def speech16k(seconds: float = 0.5) -> bytes:
    return tone(seconds, 16000, 180.0, 0.3)


# ------------------------------------------------------------------------------------------ mock Fish + Gateway
class MockCloud:
    """One aiohttp app standing in for api.fish.audio (ASR WS + TTS HTTP) and the AI Gateway."""

    def __init__(self) -> None:
        self.asr: list[dict[str, Any]] = []
        self.tts: list[dict[str, Any]] = []
        self.chat: list[dict[str, Any]] = []
        self.tts_mode = "pcm"                   # pcm | wav | json
        self.tts_hold: asyncio.Event | None = None
        self.tts_phrase_holds: dict[str, asyncio.Event] = {}
        self.tts_pause = 0.15                   # gap between the first block and the rest of the body
        self.reject_reasoning = False
        self.runner: web.AppRunner | None = None
        self.port = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/v1/asr/realtime", self.asr_ws)
        app.router.add_get("/v1/asr/broken", self.asr_ws)
        app.router.add_get("/v1/asr/silent-close", self.asr_ws)
        app.router.add_post("/v1/tts", self.tts_http)
        app.router.add_post("/v1/chat/completions", self.chat_http)
        return app

    async def start(self) -> "MockCloud":
        self.runner = web.AppRunner(self.app())
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]   # type: ignore[union-attr]
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()

    def url(self, path: str, scheme: str = "http") -> str:
        return f"{scheme}://127.0.0.1:{self.port}{path}"

    async def asr_ws(self, req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        st: dict[str, Any] = {"headers": dict(req.headers), "events": [], "audio": bytearray(), "finalizeAt": None,
                              "done": False, "frameSizes": [], "binary": True}
        self.asr.append(st)
        first = await ws.receive()
        st["binary"] = first.type == WSMsgType.BINARY
        st["config"] = unpack(first.data) if first.type == WSMsgType.BINARY else None
        if req.path.endswith("/broken"):
            await ws.send_bytes(pack({"type": "error", "error_type": "unauthorized", "recoverable": False}))
            await ws.close()
            return ws
        await ws.send_bytes(pack({"type": "session_started", "session_id": "s1"}))
        drafted = False
        async for m in ws:
            if m.type != WSMsgType.BINARY:
                st["binary"] = False
                continue
            ev = unpack(m.data)
            kind = ev.get("type")
            st["events"].append(kind)
            if kind == "audio":
                st["audio"] += ev["data"]
                st["frameSizes"].append(len(ev["data"]))
                if not drafted and len(st["audio"]) >= 3200:
                    drafted = True
                    await ws.send_bytes(pack({"type": "draft", "text": "What causes"}))
            elif kind == "finalize":
                st["finalizeAt"] = len(st["audio"])
                if req.path.endswith("/silent-close"):
                    await ws.close()
                    return ws
                await ws.send_bytes(pack({"type": "committed", "text": COMMITTED, "user_turn": True,
                                          "reason": "finalize"}))
            elif kind == "audio_done":
                st["done"] = True
                break
        return ws

    async def tts_http(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        rec: dict[str, Any] = {"body": body, "headers": dict(req.headers), "firstSentAt": None, "finishedAt": None,
                               "sent": b""}
        self.tts.append(rec)
        if self.tts_mode == "json":
            return web.json_response({"error": "bad"}, status=200)
        rate = int(body.get("sample_rate") or 24000)
        pcm = tone(0.4, rate)
        payload = pcm
        if self.tts_mode == "wav":
            fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
            payload = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
                       + b"data" + struct.pack("<I", len(pcm)) + pcm)
        rec["sent"] = pcm
        resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
        await resp.prepare(req)
        cuts = [4801, 4804, 4805, 4806, 4807, 6001]          # odd split boundaries: samples cross chunks
        pieces, prev = [], 0
        for c in cuts:
            if c < len(payload):
                pieces.append(payload[prev:c])
                prev = c
        pieces.append(payload[prev:])
        await resp.write(pieces[0])
        rec["firstSentAt"] = time.monotonic()
        hold = self.tts_phrase_holds.get(body["text"][:12], self.tts_hold)
        if hold is not None:
            await asyncio.wait_for(hold.wait(), 3.0)
        else:
            await asyncio.sleep(self.tts_pause)
        for p in pieces[1:]:
            await resp.write(p)
            await asyncio.sleep(0.005)
        rec["finishedAt"] = time.monotonic()
        await resp.write_eof()
        return resp

    async def chat_http(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        self.chat.append(body)
        if self.reject_reasoning and "reasoning_effort" in body:
            return web.json_response({"error": {"message": "reasoning_effort unsupported"}}, status=400)
        if body.get("stream"):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for d in DELTAS:
                await resp.write(f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}\n\n".encode())
                await asyncio.sleep(0.01)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        return web.json_response({"choices": [{"message": {"content": "Plain reply."}}]})


# ------------------------------------------------------------------------------------------ 1. realtime ASR
async def test_asr(cloud: MockCloud) -> None:
    cfg = config_message()
    check("asr. config frame = tested protocol (manual turn, 16 kHz s16le mono, drafts, Hikari term)",
          cfg["type"] == "config" and cfg["audio"] == {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1}
          and cfg["turn_detection"] == {"mode": "manual"} and cfg["results"]["drafts"] is True
          and cfg["context"]["terms"] == ["Hikari"] and cfg["protocol_version"] == 1, str(cfg))
    check("asr. 120 ms trailing pad = 3840 zero bytes", silence(120) == bytes(3840))
    check("asr. transcript cleaned (cues / tokens out, spaces collapsed)",
          clean_transcript("[laughs] Hi  <|en|> there ") == "Hi there")
    check("asr. official URL without a key is refused before any socket",
          _raises(lambda: FishAsrSession("", fish_asr_stream.FISH_ASR_URL), FishAsrError))
    check("asr. module URL is the tested realtime endpoint",
          fish_asr_stream.FISH_ASR_URL == "wss://api.fish.audio/v1/asr/realtime")

    speech = speech16k(0.5)                                   # 16000 bytes of real (nonzero) speech-band audio
    drafts: list[str] = []
    sess = FishAsrSession("", cloud.url("/v1/asr/realtime", "ws"), on_draft=lambda t: drafts.append(t)).start()
    # odd-sized writes (like a browser worklet): a byte split across sends must never tear a sample
    for off in range(0, len(speech), 1001):
        sess.send_audio(speech[off:off + 1001])
    ready_ms = await sess.wait_ready(3.0)
    text = await sess.commit()
    await sess.close()
    st = cloud.asr[-1]
    audio = bytes(st["audio"])
    check("asr. committed transcript returned (cleaned)", text == "What causes thunder?", repr(text))
    check("asr. draft forwarded while held", drafts == ["What causes"], str(drafts))
    check("asr. headers: model transcribe-stream-2, no Authorization to a local URL",
          st["headers"].get("model") == "transcribe-stream-2" and "Authorization" not in st["headers"], str(st["headers"]))
    check("asr. config sent first as a binary msgpack frame", st["binary"] and st["config"]["type"] == "config")
    check("asr. audio frames are binary msgpack, even-length, <= 1280 bytes (40 ms)",
          st["frameSizes"] and all(n % 2 == 0 and 0 < n <= BLOCK_BYTES for n in st["frameSizes"]), str(st["frameSizes"][:8]))
    check("asr. every speech sample arrives intact, in order", audio[:len(speech)] == speech)
    check("asr. exactly 120 ms of silence appended after release, before finalize",
          len(audio) == len(speech) + 3840 and audio[len(speech):] == bytes(3840) and st["finalizeAt"] == len(audio),
          f"{len(audio)} vs {len(speech) + 3840}")
    check("asr. event order: audio..., finalize, audio_done",
          st["events"][-2:] == ["finalize", "audio_done"] and set(st["events"][:-2]) == {"audio"} and st["done"],
          str(st["events"][-4:]))
    check("asr. ready + commit timings recorded", ready_ms >= 0 and "commitMs" in sess.stats, str(sess.stats))

    one_shot = await transcribe_realtime(speech, "", cloud.url("/v1/asr/realtime", "ws"))
    check("asr. transcribe_realtime one-shot helper", one_shot == "What causes thunder?", one_shot)

    # failures -> batch fallback with the same audio
    async def realtime_broken(pcm: bytes) -> str:
        return await transcribe_realtime(pcm, "", cloud.url("/v1/asr/broken", "ws"))

    batch_got: list[bytes] = []

    async def batch(wav_bytes: bytes) -> str:
        batch_got.append(wav_bytes)
        return "batch heard you"

    text, via = await transcribe_with_fallback(speech, realtime_broken, batch)
    wav_ok = False
    if batch_got:
        import io
        with wave.open(io.BytesIO(batch_got[0]), "rb") as wf:
            wav_ok = (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (16000, 1, 2) and \
                wf.readframes(wf.getnframes()) == speech
    check("asr. realtime error event -> batch fallback with the same audio as a 16 kHz WAV",
          (text, via) == ("batch heard you", "batch") and wav_ok, f"{text!r} {via}")

    async def realtime_closed(pcm: bytes) -> str:
        return await transcribe_realtime(pcm, "", cloud.url("/v1/asr/silent-close", "ws"))

    text2, via2 = await transcribe_with_fallback(speech, realtime_closed, batch)
    check("asr. socket closed without a transcript -> batch fallback", via2 == "batch" and text2 == "batch heard you")

    async def realtime_refused(pcm: bytes) -> str:
        return await transcribe_realtime(pcm, "", "ws://127.0.0.1:9/v1/asr/realtime", open_timeout=1.5)

    text3, via3 = await transcribe_with_fallback(speech, realtime_refused, batch)
    check("asr. connection refused -> batch fallback", via3 == "batch" and text3 == "batch heard you")


def _raises(fn: Any, exc: type[BaseException]) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ------------------------------------------------------------------------------------------ 2. reasoning effort
async def test_reasoning(cloud: MockCloud) -> None:
    msgs = [{"role": "user", "content": "hi"}]
    pinned = {"vercelModel": DEEPSEEK, "gatewayReasoningEffort": "none", "vercelProviderOrder": ["baseten"],
              "vercelProviderOnly": True}
    p = build_chat_payload(pinned, msgs, stream=True, reasoning=True)
    check("gw. reasoning_effort 'none' on the gateway body", p.get("reasoning_effort") == "none", str(p))
    check("gw. baseten strict pin intact (order + only)",
          p["providerOptions"]["gateway"] == {"order": ["baseten"], "only": ["baseten"]}, str(p.get("providerOptions")))
    check("gw. model, stream, and temperature unchanged without an output cap",
          p["model"] == DEEPSEEK and p["stream"] is True and p["temperature"] == 0.82 and "max_tokens" not in p)
    check("gw. missing setting -> default 'none'",
          build_chat_payload({"vercelModel": DEEPSEEK}, msgs, stream=True, reasoning=True).get("reasoning_effort") == "none")
    check("gw. '' (gateway default) -> field omitted",
          "reasoning_effort" not in build_chat_payload({"vercelModel": DEEPSEEK, "gatewayReasoningEffort": ""}, msgs, stream=True, reasoning=True))
    check("gw. unknown value -> 'none'",
          build_chat_payload({"vercelModel": DEEPSEEK, "gatewayReasoningEffort": "turbo"}, msgs, stream=True, reasoning=True)
          .get("reasoning_effort") == "none")
    g5 = build_chat_payload({"vercelModel": "openai/gpt-5-nano", "gatewayReasoningEffort": "none"}, msgs, stream=True, reasoning=True)
    check("gw. gpt-5: never 'none' at top level; providerOptions.openai stays minimal",
          "reasoning_effort" not in g5 and g5["providerOptions"]["openai"]["reasoningEffort"] == "minimal", str(g5))
    g5l = build_chat_payload({"vercelModel": "openai/gpt-5-nano", "gatewayReasoningEffort": "low"}, msgs, stream=True, reasoning=True)
    check("gw. gpt-5 + low: top-level low + providerOptions.openai low",
          g5l.get("reasoning_effort") == "low" and g5l["providerOptions"]["openai"]["reasoningEffort"] == "low")
    _, _, local = local_chat_request({"gatewayReasoningEffort": "none"}, msgs)
    check("gw. local Ollama / llama-server body never carries reasoning_effort", "reasoning_effort" not in local)
    gwx = VercelGateway(dict(pinned), base_url=cloud.url("/v1"))
    _, _, chat_p = gwx.chat_request(msgs, stream=True)
    _, _, vis_p = gwx.chat_request(msgs, stream=False, model_override="google/gemini-2.5-flash")
    _, _, json_p = gwx.chat_request(msgs, stream=False, json_mode=True)
    plain = build_chat_payload(pinned, msgs, stream=False, json_mode=True, temperature=0.0, max_tokens=60)
    check("gw. scoped to the chat model: Vision Eye override, JSON (memory) and decision bodies unchanged",
          chat_p.get("reasoning_effort") == "none" and "reasoning_effort" not in vis_p
          and "reasoning_effort" not in json_p and "reasoning_effort" not in plain, str([chat_p, vis_p]))

    sp = sanitize_ai_brain_patch({"gatewayReasoningEffort": "HIGH", "fishAsrMode": "nope", "fishPcmSampleRate": "abc",
                                  "fishHttpStreamPcm": "yes", "fishHttpChunked": True})
    check("cfg. sanitize: effort lower-cased, bad ASR mode -> realtime, bad rate -> 24000, non-bool toggle dropped",
          sp.get("gatewayReasoningEffort") == "high" and sp.get("fishAsrMode") == "realtime"
          and sp.get("fishPcmSampleRate") == 24000 and "fishHttpStreamPcm" not in sp and sp.get("fishHttpChunked") is True,
          str(sp))
    check("cfg. sanitize: bogus effort -> none, '' kept",
          sanitize_ai_brain_patch({"gatewayReasoningEffort": "max"})["gatewayReasoningEffort"] == "none"
          and sanitize_ai_brain_patch({"gatewayReasoningEffort": ""})["gatewayReasoningEffort"] == "")
    check("cfg. defaults: reasoning none, realtime ASR, HTTP PCM streaming on, 24 kHz",
          DEFAULT_AI_CFG["gatewayReasoningEffort"] == "none" and DEFAULT_AI_CFG["fishAsrMode"] == "realtime"
          and DEFAULT_AI_CFG["fishHttpStreamPcm"] is True and DEFAULT_AI_CFG["fishPcmSampleRate"] == 24000
          and DEFAULT_AI_CFG["fishHttpChunked"] is False)

    # VercelGateway.complete + AICompanion.generate_reply: a 400 for the field is retried once without it
    gw = VercelGateway(dict(pinned), base_url=cloud.url("/v1"))
    cloud.reject_reasoning = True
    cloud.chat.clear()
    out = await gw.complete(msgs)
    check("gw. HTTP 400 for reasoning_effort -> retried once without it",
          out == "Plain reply." and len(cloud.chat) == 2 and "reasoning_effort" in cloud.chat[0]
          and "reasoning_effort" not in cloud.chat[1], str([sorted(c) for c in cloud.chat]))
    with tempfile.TemporaryDirectory(prefix="hikari-fast-voice-") as td:
        ai = AICompanion(Path(td))
        ai.update_config({"brainMode": "vercel_fish", "ttsEnabled": False, **pinned})
        ai.gateway.base_url = cloud.url("/v1")
        cloud.chat.clear()
        reply = await ai.generate_reply("hello")
        check("ai. generate_reply recovers from a reasoning_effort 400", reply == "Plain reply."
              and "reasoning_effort" not in cloud.chat[-1], reply)
        cloud.reject_reasoning = False
        cloud.chat.clear()
        reply = await ai.generate_reply("hello again")
        check("ai. a rejected reasoning_effort is remembered for that model (next turn: one request, no field)",
              reply == "Plain reply." and len(cloud.chat) == 1 and "reasoning_effort" not in cloud.chat[0],
              str([sorted(c) for c in cloud.chat]))
        ai = AICompanion(Path(td))                       # a companion whose model never rejected the field
        ai.update_config({"brainMode": "vercel_fish", "ttsEnabled": False, **pinned})
        ai.gateway.base_url = cloud.url("/v1")
        cloud.chat.clear()
        reply = await ai.generate_reply("hello")
        check("ai. companion sends reasoning_effort 'none' + strict baseten pin through the gateway",
              cloud.chat and cloud.chat[0].get("reasoning_effort") == "none"
              and cloud.chat[0]["providerOptions"]["gateway"]["only"] == ["baseten"], str(cloud.chat[:1]))
        # legacy OpenAI-compatible provider (LM Studio / Ollama on a local URL): never gets the field
        ai.update_config({"brainMode": "fish_duplex", "provider": "lmstudio", "baseUrl": cloud.url("/v1")})
        cloud.chat.clear()
        reply = await ai.generate_reply("local please")
        check("ai. legacy LM Studio / Ollama body has no reasoning_effort",
              reply == "Plain reply." and cloud.chat and "reasoning_effort" not in cloud.chat[0], str(cloud.chat[:1]))


# ------------------------------------------------------------------------------------------ 3. streamed PCM TTS
def _streamer(cloud: MockCloud, **cfg: Any) -> FishTtsStreamer:
    st = FishTtsStreamer({"ttsProvider": "fish", "fishModel": "drama-3", "fishTtsTransport": "http",
                          "fishLatency": "low", "fishReferenceId": "hikari-voice", **cfg})
    st.urls = {"http": cloud.url("/v1/tts"), "sse": cloud.url("/v1/tts/stream/with-timestamp"),
               "ws": cloud.url("/v1/tts/live", "ws")}
    return st


async def test_tts_stream(cloud: MockCloud) -> None:
    st = _streamer(cloud)
    check("tts. streaming PCM is on for HTTP by default; off for SSE",
          st.stream_pcm and not _streamer(cloud, fishTtsTransport="sse").stream_pcm)
    cloud.tts_hold = asyncio.Event()
    cloud.tts.clear()
    blocks: list[bytes] = []
    first_seen_unfinished = None
    async for b in st.stream_http_pcm("Hello there, this is Hikari."):
        blocks.append(b)
        if first_seen_unfinished is None:
            first_seen_unfinished = cloud.tts[-1]["finishedAt"] is None
            cloud.tts_hold.set()                 # only now may the server finish the body
    cloud.tts_hold = None
    rec = cloud.tts[-1]
    body = rec["body"]
    check("tts. first PCM block yielded BEFORE the HTTP body completed", first_seen_unfinished is True)
    check("tts. request: format pcm, sample_rate 24000, latency low, voice + model header",
          body["format"] == "pcm" and body["sample_rate"] == 24000 and body["latency"] == "low"
          and body["reference_id"] == "hikari-voice" and rec["headers"].get("model") == "drama-3", str(body))
    check("tts. odd network splits: every yielded block is whole 16-bit samples",
          all(len(b) % 2 == 0 and b for b in blocks), str([len(b) for b in blocks]))
    check("tts. reassembled stream == the PCM Fish sent (no torn / lost samples)", b"".join(blocks) == rec["sent"])
    check("tts. first block is the first 4800 bytes (odd byte carried)", len(blocks[0]) == 4800, str(len(blocks[0])))

    free = _streamer(cloud, fishModel="s3-pro-free")

    async def directed_reply():
        yield "[giggling softly] Hello there, this is Hikari."

    async def drain_stream(idx: int, text: str, rate: int, chunks: Any) -> None:
        async for _ in chunks:
            pass

    await free.speak_stream(directed_reply(), on_stream=drain_stream, return_pcm=False)
    rec = cloud.tts[-1]
    body = rec["body"]
    check("tts. S3 Pro Free streams with balanced latency, Hikari's voice and expressive cues",
          rec["headers"].get("model") == "s3-pro-free" and body["latency"] == "balanced" and body["format"] == "pcm"
          and body["reference_id"] == "hikari-voice" and body["text"].startswith("[giggling softly]"), str(body))

    cloud.tts_mode = "wav"
    got = b"".join([b async for b in st.stream_http_pcm("A wav header sneaks in.")])
    check("tts. stray WAV header skipped", got == cloud.tts[-1]["sent"])
    cloud.tts_mode = "json"
    try:
        _ = [b async for b in st.stream_http_pcm("Error please.")]
        bad = False
    except RuntimeError:
        bad = True
    check("tts. JSON (non-audio) response rejected", bad)
    cloud.tts_mode = "pcm"

    # speak_stream(on_stream=...): phrases in order, each consumed while still downloading, lookahead
    cloud.tts.clear()
    order: list[tuple[int, str, int]] = []
    early: list[bool] = []
    cloud.tts_phrase_holds = {text[:12]: asyncio.Event() for text in DELTAS[:2]}

    async def deltas():
        for d in DELTAS:
            yield d
            await asyncio.sleep(0.01)

    async def on_stream(idx: int, text: str, rate: int, chunks: Any) -> None:
        order.append((idx, text, rate))
        n = 0
        async for c in chunks:
            if n == 0:
                prefix = text[:12]
                fin = [r["finishedAt"] for r in cloud.tts if r["body"]["text"].startswith(prefix)]
                early.append(bool(fin) and fin[0] is None)
                cloud.tts_phrase_holds[prefix].set()
            n += len(c)

    full, pcm, rate = await st.speak_stream(deltas(), on_stream=on_stream, return_pcm=False)
    cloud.tts_phrase_holds.clear()
    check("tts. speak_stream returns the full reply text", full == "".join(DELTAS))
    check("tts. on_stream called in order per phrase with the PCM rate",
          [o[0] for o in order] == [0, 1] and all(o[2] == 24000 for o in order), str(order))
    check("tts. every phrase's first block reached the consumer before its body completed", early == [True, True],
          str(early))
    check("tts. last_stats marks streamed PCM + first audio time",
          st.last_stats.get("streamPcm") is True and st.last_stats.get("firstAudioMs") is not None, str(st.last_stats))
    # with no live consumer the HTTP path is the classic WAV path (no regressions for callers without on_stream)
    cloud.tts.clear()
    calls: list[str] = []

    async def fake_http(text: str) -> tuple[bytes, int]:
        calls.append(text)
        return b"\x01\x00" * 32, 16000
    st.synth_http = fake_http                                     # type: ignore[method-assign]
    full2, pcm2, _ = await st.speak_stream(deltas())
    check("tts. without on_stream: whole-reply synth_http, WAV PCM returned, no PCM streaming",
          calls == ["".join(DELTAS).strip()] and pcm2 and not cloud.tts and st.last_stats["streamPcm"] is False, str(calls))


# ------------------------------------------------------------------------------------------ lip-sync live track
def test_lipsync_track() -> None:
    lip = LiveLipSyncEngine()
    gen = lip.begin_stream(24000, lead_sec=0.06)
    a = lip.append_stream_pcm(tone(0.2), gen, 24000)
    b = lip.append_stream_pcm(tone(0.1)[:-1] + b"", gen, 24000)        # odd byte ignored
    c = lip.append_stream_pcm(tone(0.1), gen, 24000, gap_sec=0.04)
    check("lip. blocks land back to back after the lead; gap inserted before a new phrase",
          abs(a - 0.06) < 1e-6 and abs(b - 0.26) < 1e-6 and abs(c - (0.26 + 2399 / 24000 + 0.04)) < 2e-4,
          f"{a} {b} {c}")
    check("lip. stream open = speaking", lip.is_speaking() and lip.stream_active(gen))
    d = lip.append_stream_pcm(tone(0.05, 48000), gen, 48000)
    check("lip. other-rate block resampled onto the track rate", d > 0 and lip._sr == 24000)
    time.sleep(0.1)
    lip.step(1 / 60, time.perf_counter())
    check("lip. analysing the live track while it plays", lip.active_source == "playback" and lip.live_rms > 0.01,
          f"{lip.active_source} {lip.live_rms}")
    lip.stop_playback()
    check("lip. barge-in: late blocks for the old generation are dropped",
          lip.append_stream_pcm(tone(0.1), gen, 24000) == -1.0 and not lip.stream_active())
    gen2 = lip.begin_stream(24000)
    with lip.lock:
        lip._play_start -= 0.5                                     # 0.5 s passed with nothing queued: underrun
    e = lip.append_stream_pcm(tone(0.05), gen2, 24000)
    check("lip. underrun: next block starts 'now' (like the browser queue)", 0.45 < e < 0.6, str(e))
    lip.end_stream(gen2)
    time.sleep(0.12)
    lip.step(1 / 60, time.perf_counter())
    lip.step(1 / 60, time.perf_counter())
    check("lip. ended stream stops speaking after its last sample", not lip.is_speaking())


# ------------------------------------------------------------------------------------------ 4. end to end
class StageRuntime:
    """The parts of StudioRuntime that SegmentPlayer touches."""

    def __init__(self, ai: AICompanion, lip: LiveLipSyncEngine) -> None:
        self.ai = ai
        self.lipsync = lip
        self.broadcasts: list[tuple[float, dict[str, Any]]] = []
        self._segment_player = None
        self._subtitle = ""
        self.states: list[str] = []
        self._bg: set[asyncio.Task] = set()
        self.actions: list[Any] = []

        class Rig:
            def trigger_temp_action(_s, act: Any, duration: float = 0.0) -> None:   # noqa: N805
                self.actions.append((act, duration))
        self.rig = Rig()

    def spawn(self, coro: Any) -> asyncio.Task:
        t = asyncio.ensure_future(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return t

    async def broadcast_json(self, msg: dict[str, Any], exclude: Any = None, **_kw) -> None:
        self.broadcasts.append((time.monotonic(), msg))

    def set_interaction(self, state: str) -> None:
        self.states.append(state)


async def test_end_to_end(cloud: MockCloud, tmp: Path) -> None:
    import server

    server._prune_audio_cache = lambda keep=20: None              # type: ignore[assignment]  (never touch real uploads)
    orig_url = fish_asr_stream.FISH_ASR_URL
    fish_asr_stream.FISH_ASR_URL = cloud.url("/v1/asr/realtime", "ws")
    audio_dir = tmp / "audio"
    ai = AICompanion(audio_dir)
    ai.update_config({"brainMode": "vercel_fish", "ttsProvider": "fish", "ttsEnabled": True, "fishModel": "drama-3",
                      "fishTtsTransport": "http", "fishHttpStreamPcm": True, "fishLatency": "low",
                      "fishReferenceId": "hikari-voice", "vercelModel": DEEPSEEK, "vercelProviderOrder": ["baseten"],
                      "vercelProviderOnly": True, "gatewayReasoningEffort": "none"})
    ai.gateway.base_url = cloud.url("/v1")
    ai.fish_tts.urls = {"http": cloud.url("/v1/tts"), "sse": cloud.url("/v1/tts/stream/with-timestamp"),
                        "ws": cloud.url("/v1/tts/live", "ws")}
    batch_calls: list[tuple[bytes, str, str]] = []

    class FakeDuplex:
        async def transcribe_audio(self, raw: bytes, filename: str = "", mime: str = "") -> str:
            batch_calls.append((raw, filename, mime))
            return "batch transcript"

    class FakeRuntime:
        def __init__(self) -> None:
            (tmp / "http").mkdir()
            self.config = ConfigStore(tmp / "http" / "settings.json")
            self.config.data["ai"]["fishApiKey"] = ""
            self.config.data["ai"]["vercelApiKey"] = ""
            self.config.data["ai"]["fishAsrMode"] = "realtime"
            self._shutdown_task = None
            self._fish_ended_on_shutdown = True
            self.ai = ai
            self.fish_duplex = FakeDuplex()
            self.states: list[str] = []

        def set_interaction(self, s: str) -> None:
            self.states.append(s)

        def spawn(self, coro: Any) -> Any:              # as StudioRuntime.spawn (fire-and-forget)
            return asyncio.ensure_future(coro)

        def apply_ai_config(self, vals: Any) -> None:
            pass

        def start_loop(self, loop: Any) -> None:
            pass

        def stop_loop(self) -> None:
            pass

        async def broadcast_json(self, msg: Any, exclude: Any = None, **_kw) -> None:
            pass

        class memory:                                   # noqa: N801 - on_cleanup closes it
            @staticmethod
            async def close() -> None:
                pass

    rt = FakeRuntime()
    app = server.build_app(rt)
    speech = speech16k(0.6)
    try:
        async with TestClient(TestServer(app, host="127.0.0.1")) as cl:
            async def ptt_turn() -> tuple[list[dict[str, Any]], float]:
                ws = await cl.ws_connect("/ws/asr")
                for off in range(0, len(speech), 1920):              # ~60 ms worklet blocks, real time not needed
                    await ws.send_bytes(speech[off:off + 1920])
                released = time.monotonic()
                await ws.send_str(json.dumps({"type": "stop"}))
                msgs: list[dict[str, Any]] = []
                async for m in ws:
                    if m.type == WSMsgType.TEXT:
                        msgs.append(json.loads(m.data))
                        if msgs[-1]["type"] in ("final", "error"):
                            break
                await ws.close()
                return msgs, time.monotonic() - released

            msgs, asr_s = await ptt_turn()
            final = msgs[-1]
            check("e2e. /ws/asr streams PCM to Fish realtime ASR and returns the committed transcript",
                  final.get("type") == "final" and final.get("text") == "What causes thunder?"
                  and final.get("via") == "realtime", str(msgs))
            check("e2e. /ws/asr: listening (realtime) first, draft relayed",
                  msgs[0] == {"type": "listening", "mode": "realtime"} and any(m["type"] == "draft" for m in msgs), str(msgs))
            st = cloud.asr[-1]
            check("e2e. Fish got every PCM byte + exactly 120 ms silence, then finalize",
                  bytes(st["audio"]) == speech + bytes(3840) and st["finalizeAt"] == len(speech) + 3840)
            check("e2e. no batch upload on the realtime path", not batch_calls)

            fish_asr_stream.FISH_ASR_URL = cloud.url("/v1/asr/broken", "ws")
            msgs_b, _ = await ptt_turn()
            fb = msgs_b[-1]
            check("e2e. realtime ASR failure -> automatic batch fallback with the same audio",
                  fb.get("type") == "final" and fb.get("via") == "batch" and fb.get("text") == "batch transcript"
                  and batch_calls and batch_calls[0][1:] == ("mic.wav", "audio/wav")
                  and batch_calls[0][0] == pcm_to_wav(speech), str(msgs_b))
            rt.config.data["ai"]["fishAsrMode"] = "batch"
            ws = await cl.ws_connect("/ws/asr")
            m = await ws.receive_json()
            await ws.close()
            check("e2e. fishAsrMode batch: /ws/asr refuses with fallback=true (browser uploads to /api/stt)",
                  m.get("type") == "error" and m.get("fallback") is True, str(m))

            previous_batch_calls = len(batch_calls)
            local_asr = AsyncMock(return_value="local transcript")
            for mode, url in (("parakeet", "/api/stt"), ("realtime", "/api/stt?mode=parakeet")):
                rt.config.data["ai"]["fishAsrMode"] = mode
                audio = FormData()
                audio.add_field("audio", pcm_to_wav(speech), filename="mic.wav", content_type="audio/wav")
                with patch.object(server.parakeet_asr, "transcribe_audio", local_asr):
                    response = await cl.post(url, data=audio)
                    answer = await response.json()
                check(f"e2e. {url} uses Parakeet in {mode} mode without uploading audio to Fish",
                      answer == {"ok": True, "text": "local transcript"}
                      and local_asr.call_args.args[0] == pcm_to_wav(speech)
                      and len(batch_calls) == previous_batch_calls, str(answer))
    finally:
        fish_asr_stream.FISH_ASR_URL = orig_url

    # transcript -> Gateway (reasoning_effort none) -> streamed PCM phrases -> viewers + lip-sync in lockstep
    lip = LiveLipSyncEngine()
    stage = StageRuntime(ai, lip)
    player = server.SegmentPlayer(stage)
    stage._segment_player = player
    cloud.chat.clear()
    cloud.tts.clear()
    t_turn = time.monotonic()
    reply, wav = await ai.generate_reply_with_voice(final["text"], "", on_segment=player.push_pcm,
                                                    on_stream=player.push_stream)
    req = cloud.chat[0]
    check("e2e. gateway request: deepseek, stream, reasoning_effort none, strict baseten pin",
          req["model"] == DEEPSEEK and req["stream"] is True and req.get("reasoning_effort") == "none"
          and req["providerOptions"]["gateway"] == {"order": ["baseten"], "only": ["baseten"]}, str(req))
    check("e2e. user line reached the LLM", req["messages"][-1] == {"role": "user", "content": "What causes thunder?"})
    check("e2e. reply text complete; no single WAV (segmented live stream)", reply == "".join(DELTAS).strip() and wav is None)
    check("e2e. Fish TTS requests: raw pcm, low latency, one per phrase",
          len(cloud.tts) == 2 and all(r["body"]["format"] == "pcm" and r["body"]["latency"] == "low" for r in cloud.tts),
          str([r["body"].get("format") for r in cloud.tts]))
    events = [m for _, m in stage.broadcasts]
    kinds = [m["type"] for m in events]
    check("e2e. viewer events per phrase: pcm_start, pcm_chunk..., pcm_end (in order)",
          kinds[0] == "pcm_start" and kinds.count("pcm_start") == 2 and kinds.count("pcm_end") == 2
          and kinds.index("pcm_chunk") == 1 and kinds[-1] == "pcm_end", str(kinds[:6]))
    first_chunk_at = next(t for t, m in stage.broadcasts if m["type"] == "pcm_chunk")
    check("e2e. first PCM block reached viewers BEFORE Fish finished sending phrase 1",
          first_chunk_at < cloud.tts[0]["finishedAt"], f"{first_chunk_at} vs {cloud.tts[0]['finishedAt']}")
    seg0 = b"".join(base64.b64decode(m["data"]) for m in events if m["type"] == "pcm_chunk" and m["segment"] == 0)
    seg1 = b"".join(base64.b64decode(m["data"]) for m in events if m["type"] == "pcm_chunk" and m["segment"] == 1)
    check("e2e. viewers received every PCM sample of both phrases", seg0 == cloud.tts[0]["sent"] and seg1 == cloud.tts[1]["sent"])
    starts = [m for m in events if m["type"] == "pcm_start"]
    check("e2e. pcm_start carries rate / text / lead / phrase gap for the browser timeline",
          starts[0]["rate"] == 24000 and starts[0]["lead"] == player.LEAD_SEC and starts[0]["gap"] == 0.0
          and starts[1]["gap"] == player.GAP_SEC and starts[0]["stream"] == starts[1]["stream"]
          and starts[0]["text"].startswith("Good question"), str(starts))
    n_samples = (len(seg0) + len(seg1)) // 2
    with lip.lock:
        track = 0 if lip._pcm is None else len(lip._pcm)
    lead_gap = int(player.LEAD_SEC * 24000) + int(player.GAP_SEC * 24000)
    check("e2e. lip-sync live track holds the same samples (lead + gap + any underrun padding)",
          track >= n_samples + lead_gap, f"{track} vs {n_samples + lead_gap}")
    check("e2e. lip-sync sees her speaking while the stream plays", lip.is_speaking())
    lip.step(1 / 60, time.perf_counter())
    check("e2e. mouth driven by the streamed audio", lip.active_source == "playback" and lip.live_rms > 0.01,
          f"{lip.active_source} {lip.live_rms}")
    check("e2e. first phrase started her voice (interaction idle, subtitle set)",
          player.started.is_set() and stage.states[:1] == ["idle"] and stage._subtitle.startswith("It is the sound"))
    turn = ai.last_turn
    check("e2e. last_turn: streamPcm, 2 voiced segments, nothing unvoiced",
          turn.get("streamPcm") is True and turn.get("segments") == 2 and turn.get("unvoiced") == ""
          and turn.get("segmented") is True, str(turn))
    saved = sorted(audio_dir.glob("tts_*.wav"))
    check("e2e. each streamed phrase still saved as a WAV", len(saved) == 2 and player._wavs, str(saved))
    sp, un = player.snapshot_progress()
    check("e2e. interruption snapshot splits by scheduled playback time", (sp or un) and "Good question" in sp + " " + un)
    player.close()
    await asyncio.wait_for(player.task, 5.0)
    check("e2e. player retires after the audio; stream closed", not lip.stream_active())
    print(f"      (mock loopback: release->transcript {asr_s * 1000:.0f} ms, "
          f"transcript->first PCM to viewers {(first_chunk_at - t_turn) * 1000:.0f} ms)", flush=True)

    # barge-in mid-stream drops the rest for viewers and lip-sync
    player2 = server.SegmentPlayer(stage)
    stage._segment_player = player2
    stage.broadcasts.clear()
    cloud.tts_pause = 0.4

    async def barge() -> None:
        while not any(m["type"] == "pcm_chunk" for _, m in stage.broadcasts):
            await asyncio.sleep(0.01)
        player2.cancel()
        lip.stop_playback()
    bt = asyncio.create_task(barge())
    await ai.generate_reply_with_voice("again", "", on_segment=player2.push_pcm, on_stream=player2.push_stream)
    await bt
    cloud.tts_pause = 0.15
    chunks_after = [m for _, m in stage.broadcasts if m["type"] == "pcm_chunk"]
    check("e2e. barge-in: no further PCM forwarded once cancelled", len(chunks_after) == 1, str(len(chunks_after)))
    check("e2e. barge-in: lip-sync track stopped", not lip.is_speaking())


# ------------------------------------------------------------------------------------------ runner
async def amain() -> int:
    cloud = await MockCloud().start()
    try:
        await test_asr(cloud)
        await test_reasoning(cloud)
        await test_tts_stream(cloud)
        test_lipsync_track()
        with tempfile.TemporaryDirectory(prefix="hikari-fast-voice-") as td:
            await test_end_to_end(cloud, Path(td))
    finally:
        await http_pool.aclose()
        await cloud.stop()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} checks passed", flush=True)
    return 0 if passed == len(RESULTS) else 1


def test_all() -> None:                      # pytest entry point
    assert asyncio.run(amain()) == 0


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
