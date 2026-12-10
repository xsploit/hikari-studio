"""Fish Speech multi-transport TTS: "sse" | "ws" | "http" (config ai.fishTtsTransport).

  sse   POST https://api.fish.audio/v1/tts/stream/with-timestamp (Accept: text/event-stream; events
        carry base64 WAV fragments) — sentence-chunked as the LLM streams, so Fish synthesizes early
        sentences while later ones are still being written (Waifu Studio fish_live.rs).
  ws    wss://api.fish.audio/v1/tts/live, MessagePack frames: start{request} -> text/flush ... -> stop,
        receiving audio{bytes} and finish{reason} (Waifu Studio fish_ws.rs / WebWaifu4
        RemoteTtsProvider convertRealtime). LLM text is forwarded phrase by phrase on one socket.
  http  POST https://api.fish.audio/v1/tts (whole reply) — simplest fallback. With ai.fishHttpStreamPcm and a
        caller that plays raw PCM (`speak_stream(on_stream=...)`), every phrase is requested as format "pcm"
        (ai.fishPcmSampleRate, default 24 kHz) and its 16-bit samples are handed over AS THEY ARRIVE, before the
        response body completes (the 0.75 s path in docs/VOICE_PIPELINE_BENCHMARK.md).

All transports produce one 16-bit mono WAV per reply, assembled in order (no ffmpeg, writes off the
event loop). HTTP uses the shared pooled httpx client; WS uses one `websockets` connection per reply.
"""
from __future__ import annotations

import asyncio
import copy
import base64
import json
from pathlib import Path
import re
import struct
import time
from typing import Any, AsyncIterator, Awaitable, Callable
import uuid
import wave

import httpx

from modules import http_pool, server_keys

FISH_TTS_URL = "https://api.fish.audio/v1/tts"
FISH_SSE_URL = "https://api.fish.audio/v1/tts/stream/with-timestamp"
FISH_WS_URL = "wss://api.fish.audio/v1/tts/live"
FISH_TRANSPORTS = ("sse", "ws", "http")
FISH_FREE_MODELS = ("s3-pro-free", "s2.1-pro-free")
REMOTE_TTS_TIMEOUT = 45.0
MAX_AUDIO_BYTES = 32 * 1024 * 1024
DEFAULT_PCM_RATE = 44100
PCM_SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)
DEFAULT_STREAM_PCM_RATE = 24000
_WAV_HEADER_MAX = 4096

ANY_TAG_RE = re.compile(r"\[([^\[\]\n]*)\]")
_SENT_END_RE = re.compile(r"([.!?…~。！？]+[\"')\]]*)(\s+|$)")


def _strip_tags(text: str) -> str:
    from modules.ai_companion import strip_vocal_tags
    return strip_vocal_tags(text)


def fish_model_supports_tags(model: str) -> bool:
    """Fish Drama 3, S3 and S2 models support bracket cues."""
    return str(model or "").strip().lower().startswith(("drama", "s3", "s2"))


def fish_latency(model: str, latency: str) -> str:
    if latency == "low" and model.strip().lower() in FISH_FREE_MODELS:
        return "balanced"
    return latency if latency in ("normal", "balanced", "low") else "balanced"


def clean_for_speech(text: str, *, preserve_vocal_tags: bool = False, fish_model: str = "drama-3") -> str:
    """Text for the TTS engine. Default: every [...] cue + markdown stripped (backwards compatible).
    With preserve_vocal_tags=True, ai_companion.prepare_tts_text normalizes cues for the selected model."""
    if not preserve_vocal_tags:
        return _strip_tags(text)
    from modules.ai_companion import prepare_tts_text   # lazy: ai_companion imports this module
    return prepare_tts_text(text or "", tts_provider="fish", fish_model=fish_model or "drama-3",
                            vocal_tags_enabled=True).strip()


class SentenceChunker:
    """Incremental phrase splitter for streamed LLM text (WebWaifu4 splitTextForStreaming
    thresholds: min ~20, soft ~90, hard ~180 chars). Holds back an unclosed [tag].
    With preserve_vocal_tags=True, phrases keep their (normalized) Fish vocal cues; length thresholds are
    always measured on the tag-free text."""

    def __init__(self, min_chars: int = 20, soft_chars: int = 90, max_chars: int = 180, *,
                 preserve_vocal_tags: bool = False, fish_model: str = "drama-3") -> None:
        self.buf = ""
        self.min_chars, self.soft_chars, self.max_chars = min_chars, soft_chars, max_chars
        self.preserve_vocal_tags, self.fish_model = bool(preserve_vocal_tags), fish_model

    def _speech(self, chunk: str) -> str:
        c = clean_for_speech(chunk, preserve_vocal_tags=self.preserve_vocal_tags, fish_model=self.fish_model)
        return c if _strip_tags(c) else ""          # a cue-only fragment has nothing to say

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            chunk = self._take()
            if chunk is None:
                break
            c = self._speech(chunk)
            if c:
                out.append(c)
        return out

    def _take(self) -> str | None:
        b = self.buf
        if b.rfind("[") > b.rfind("]"):
            b_scan = b[: b.rfind("[")]                  # don't split inside a pending [tag]
        else:
            b_scan = b
        # Each cue occupies a single space while choosing a boundary. Then map the cut
        # back to the original reply, keeping directions attached to the following phrase.
        plain = ANY_TAG_RE.sub(" ", b_scan)
        cut = None
        for match in _SENT_END_RE.finditer(plain):
            if len(plain[:match.end(1)].strip()) >= self.min_chars:
                cut = match.end(1)
                break
        if cut is None and len(plain) >= self.max_chars:
            window = plain[:self.max_chars + 1]
            space = window.rfind(" ")
            cut = space if space > self.min_chars else self.max_chars
        if cut is None:
            return None
        cut = len(plain[:cut].rstrip())
        if not cut:
            return None
        for cue in ANY_TAG_RE.finditer(b_scan):
            if cue.start() >= cut:
                break
            cut += len(cue[0]) - 1
        self.buf = b[cut:].lstrip()
        return b[:cut]

    def flush(self) -> list[str]:
        rest, self.buf = self.buf, ""
        c = self._speech(rest)
        return [c] if c else []


# --------------------------------------------------------------------------- audio helpers
SPEECH_CHARS_PER_SEC = 14.0     # rough speaking rate (the same figure the stage uses for subtitle timing)


def heard_words(text: str, seconds: float) -> str:
    """The leading words of `text` that were certainly heard after `seconds` of its audio. Whole words only, at
    SPEECH_CHARS_PER_SEC: a word that may have been cut is left out (voiced again rather than dropped)."""
    words = (text or "").split()
    if not words or not seconds > 0.0:
        return ""
    budget = float(seconds) * SPEECH_CHARS_PER_SEC
    used, n = 0.0, 0
    for w in words:
        used += len(w) + 1
        if used > budget:
            break
        n += 1
    return " ".join(words[:n])


def heard_prefix(text: str, pcm_bytes: int, rate: int) -> str:
    """heard_words for a phrase whose audio stopped after `pcm_bytes` of s16le mono (its Fish stream broke mid-way).
    "" when nothing audible arrived."""
    if pcm_bytes <= 0 or rate <= 0:
        return ""
    return heard_words(text, (pcm_bytes // 2) / float(rate))


def parse_wav_stream(data: bytes, default_rate: int = DEFAULT_PCM_RATE) -> tuple[bytes, int, int]:
    """Tolerant WAV parse for streamed audio (placeholder sizes allowed). Raw PCM passes through.
    Returns (pcm_s16le_mono, sample_rate, channels)."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data[: len(data) & ~1], default_rate, 1
    rate, channels, bits = default_rate, 1, 16
    off = 12
    while off + 8 <= len(data):
        cid = data[off:off + 4]
        size = struct.unpack_from("<I", data, off + 4)[0]
        start = off + 8
        if cid == b"fmt " and start + 16 <= len(data):
            _fmt, channels, rate, _br, _ba, bits = struct.unpack_from("<HHIIHH", data, start)
        elif cid == b"data":
            end = len(data) if size in (0, 0xFFFFFFFF) or start + size > len(data) else start + size
            pcm = data[start:end]
            if bits != 16:
                return b"", rate, channels
            if channels > 1:
                import numpy as np
                arr = np.frombuffer(pcm[: len(pcm) // (2 * channels) * 2 * channels], dtype="<i2")
                pcm = arr.reshape(-1, channels).mean(axis=1).astype("<i2").tobytes()
                channels = 1
            return pcm[: len(pcm) & ~1], rate, channels
        if size in (0xFFFFFFFF,) or size > len(data):
            break
        off = start + size + (size % 2)
    return b"", rate, channels


def _resample_pcm(pcm: bytes, src: int, dst: int) -> bytes:
    if src == dst or not pcm:
        return pcm
    import numpy as np
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    n = int(round(len(x) * dst / src))
    if n <= 1:
        return b""
    y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return np.clip(y, -32768, 32767).astype("<i2").tobytes()


def write_wav(path: Path, pcm: bytes, rate: int) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return path


# --------------------------------------------------------------------------- minimal-dep msgpack
try:
    import msgpack as _msgpack
except Exception:  # pragma: no cover
    _msgpack = None


def mp_pack(obj: Any) -> bytes:
    if _msgpack is None:
        raise RuntimeError("msgpack is required for the Fish WebSocket transport")
    return _msgpack.packb(obj, use_bin_type=True)


def mp_unpack(data: bytes) -> Any:
    if _msgpack is None:
        raise RuntimeError("msgpack is required for the Fish WebSocket transport")
    return _msgpack.unpackb(data, raw=False, max_bin_len=MAX_AUDIO_BYTES, max_str_len=1 << 20)


async def _cancel_all(tasks: list[asyncio.Task]) -> None:
    pending = [t for t in tasks if not t.done()]
    for t in pending:
        t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


# --------------------------------------------------------------------------- streamer
class FishTtsStreamer:
    def __init__(self, cfg: dict[str, Any] | None = None, audio_dir: Path | None = None) -> None:
        self.cfg: dict[str, Any] = dict(cfg or {})
        self.audio_dir = audio_dir
        self.urls = {"http": FISH_TTS_URL, "sse": FISH_SSE_URL, "ws": FISH_WS_URL}
        self.last_stats: dict[str, Any] = {}

    def update_config(self, cfg: dict[str, Any]) -> None:
        self.cfg.update(cfg or {})

    @property
    def transport(self) -> str:
        t = str(self.cfg.get("fishTtsTransport") or "sse").lower()
        return t if t in FISH_TRANSPORTS else "sse"

    def key(self) -> str:
        return str(self.cfg.get("fishApiKey") or "").strip() or server_keys.fish_key()

    @property
    def configured(self) -> bool:
        url = self.urls["sse"]
        return (bool(self.key()) and server_keys.is_official_url(url, "fish")) or server_keys.is_local_url(url)

    def request_body(self, text: str, fmt: str = "wav") -> dict[str, Any]:
        """Shared Fish request body (fish_live.rs / fish_ws.rs / RemoteTtsProvider)."""
        latency = fish_latency(self.fish_model, str(self.cfg.get("fishLatency") or "balanced"))
        try:
            chunk_length = int(max(100, min(300, int(self.cfg.get("fishChunkLength", 160)))))
        except (TypeError, ValueError):
            chunk_length = 160
        body: dict[str, Any] = {
            "text": text,
            "format": fmt,
            "normalize": True,
            "latency": latency,
            "chunk_length": chunk_length,
            "min_chunk_length": 20,
            "condition_on_previous_chunks": bool(self.cfg.get("fishConditionOnPrevious", True)),
            "prosody": {"speed": max(0.5, min(2.0, float(self.cfg.get("fishSpeed", 1.0) or 1.0)))},
        }
        ref = str(self.cfg.get("fishReferenceId") or "").strip()
        if ref:
            body["reference_id"] = ref
        return body

    @property
    def pcm_rate(self) -> int:
        """Sample rate requested for streamed raw PCM (ai.fishPcmSampleRate)."""
        try:
            r = int(self.cfg.get("fishPcmSampleRate") or DEFAULT_STREAM_PCM_RATE)
        except (TypeError, ValueError):
            r = DEFAULT_STREAM_PCM_RATE
        return r if r in PCM_SAMPLE_RATES else DEFAULT_STREAM_PCM_RATE

    @property
    def stream_pcm(self) -> bool:
        """HTTP transport + ai.fishHttpStreamPcm: phrases stream raw PCM to a live player."""
        return self.transport == "http" and bool(self.cfg.get("fishHttpStreamPcm", True))

    def pcm_request_body(self, text: str) -> dict[str, Any]:
        body = self.request_body(text, "pcm")
        body["sample_rate"] = self.pcm_rate
        return body

    @property
    def fish_model(self) -> str:
        return str(self.cfg.get("fishModel") or "drama-3").strip()

    @property
    def preserve_vocal_tags(self) -> bool:
        """Keep bracket cues for compatible models when enabled."""
        return (str(self.cfg.get("ttsProvider", "fish")).lower() == "fish"
                and bool(self.cfg.get("fishVocalTags", True)) and fish_model_supports_tags(self.fish_model))

    def _headers(self, url: str, accept: str | None = None) -> dict[str, str]:
        """Fish key only for the official api.fish.audio host; localhost gets none; others are refused."""
        key = server_keys.key_for_url(url, "fish", self.key())
        if not key and not server_keys.is_local_url(url):
            raise RuntimeError("Fish Speech TTS requires FISH_SPEECH_API_KEY / FISH_AUDIO_API_KEY "
                               "and the official api.fish.audio endpoint")
        h = {"Content-Type": "application/json", "model": self.fish_model}
        if key:
            h["Authorization"] = f"Bearer {key}"
        if accept:
            h["Accept"] = accept
        return h

    # ---------------- single-text transports -> (pcm, rate)
    async def synth_http(self, text: str) -> tuple[bytes, int]:
        r = await http_pool.client().post(self.urls["http"], headers=self._headers(self.urls["http"]),
                                          json=self.request_body(text, "wav"),
                                          timeout=httpx.Timeout(REMOTE_TTS_TIMEOUT, connect=10.0))
        if r.status_code >= 400:
            raise RuntimeError(f"Fish TTS HTTP {r.status_code}")
        pcm, rate, _ = parse_wav_stream(r.content[:MAX_AUDIO_BYTES])
        return pcm, rate

    async def stream_http_pcm(self, text: str) -> AsyncIterator[bytes]:
        """POST /v1/tts with format "pcm" and yield even-length s16le mono blocks the moment they arrive (the first
        block is yielded long before the body completes). A byte split across network chunks is carried into the
        next block, so no sample is ever torn; a stray WAV header is skipped."""
        url = self.urls["http"]
        async with http_pool.client().stream(
                "POST", url, headers=self._headers(url, "application/octet-stream"),
                json=self.pcm_request_body(text),
                timeout=httpx.Timeout(REMOTE_TTS_TIMEOUT, connect=10.0)) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                raise RuntimeError(f"Fish TTS HTTP {resp.status_code}")
            ctype = resp.headers.get("content-type", "").lower()
            if "json" in ctype or ctype.startswith("text/"):
                raise RuntimeError("Fish TTS returned a non-audio response")
            carry = b""
            total = 0
            head = True
            async for block in resp.aiter_bytes():
                if not block:
                    continue
                total += len(block)
                if total > MAX_AUDIO_BYTES:
                    raise RuntimeError("Fish PCM stream exceeds its size limit")
                buf = carry + block
                if head:
                    if buf[:4] == b"RIFF" or (len(buf) < 4 and b"RIFF".startswith(buf)):
                        at = buf.find(b"data", 12)
                        if at < 0 or len(buf) < at + 8:
                            if len(buf) > _WAV_HEADER_MAX:
                                raise RuntimeError("Fish PCM stream has an unreadable header")
                            carry = buf
                            continue
                        buf = buf[at + 8:]
                    head = False
                even = len(buf) & ~1
                carry = buf[even:]
                if even:
                    yield buf[:even]

    async def synth_sse(self, text: str) -> tuple[bytes, int]:
        audio = bytearray()
        async with http_pool.client().stream(
                "POST", self.urls["sse"], headers=self._headers(self.urls["sse"], "text/event-stream"),
                json=self.request_body(text, "wav"),
                timeout=httpx.Timeout(REMOTE_TTS_TIMEOUT, connect=10.0)) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                raise RuntimeError(f"Fish SSE HTTP {resp.status_code}")
            ctype = resp.headers.get("content-type", "")
            if "text/event-stream" not in ctype.lower():
                raise RuntimeError("Fish SSE returned an unsupported content type")
            event = "message"
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip() or "message"
                    if event == "error":
                        raise RuntimeError("Fish provider reported a stream error")
                    continue
                if not line.startswith("data:"):
                    if not line:
                        event = "message"
                    continue
                try:
                    frame = json.loads(line[5:].strip())
                except Exception:
                    continue
                b64 = frame.get("audio_base64") if isinstance(frame, dict) else None
                if b64:
                    audio += base64.b64decode(b64)
                    if len(audio) > MAX_AUDIO_BYTES:
                        raise RuntimeError("Fish SSE audio exceeds its size limit")
        pcm, rate, _ = parse_wav_stream(bytes(audio))
        return pcm, rate

    async def stream_ws(self, phrases: AsyncIterator[str]) -> tuple[bytes, int]:
        """One Fish live socket; forward phrases as they arrive; collect audio until finish."""
        import websockets
        headers = self._headers(self.urls["ws"])
        hdrs = {k: v for k, v in headers.items() if k in ("Authorization", "model")}
        audio = bytearray()
        async with websockets.connect(self.urls["ws"], additional_headers=hdrs, max_size=2 * 1024 * 1024,
                                      open_timeout=10, close_timeout=2) as ws:
            await ws.send(mp_pack({"event": "start", "request": self.request_body("", "wav")}))
            stop_sent = asyncio.Event()

            async def sender() -> None:
                async for phrase in phrases:
                    await ws.send(mp_pack({"event": "text", "text": phrase + " "}))
                    await ws.send(mp_pack({"event": "flush"}))
                await ws.send(mp_pack({"event": "stop"}))
                stop_sent.set()

            send_task = asyncio.create_task(sender())
            finished = False
            try:
                async for raw in ws:
                    if isinstance(raw, str):
                        continue
                    msg = mp_unpack(raw)
                    ev = msg.get("event") if isinstance(msg, dict) else None
                    if ev == "audio":
                        chunk = msg.get("audio")
                        if isinstance(chunk, (bytes, bytearray)):
                            audio += chunk
                            if len(audio) > MAX_AUDIO_BYTES:
                                raise RuntimeError("Fish WebSocket audio exceeds its size limit")
                    elif ev == "finish":
                        if msg.get("reason") == "stop" and stop_sent.is_set():
                            finished = True
                            break
                        raise RuntimeError("Fish WebSocket finished unexpectedly")
                    elif ev == "error":
                        raise RuntimeError("Fish WebSocket reported a synthesis error")
                if send_task.done() and not send_task.cancelled() and send_task.exception():
                    raise send_task.exception()  # type: ignore[misc]
                if not finished:
                    # The socket closed (even with a clean close frame) without Fish's `finish`: the audio collected
                    # so far can end anywhere mid-word. It is never passed off as the complete reply.
                    raise RuntimeError("Fish WebSocket closed before the audio finished")
            finally:
                if not send_task.done():
                    send_task.cancel()
        pcm, rate, _ = parse_wav_stream(bytes(audio))
        return pcm, rate

    # ---------------- orchestration: LLM delta stream -> one WAV
    async def speak_stream(self, deltas: AsyncIterator[str], *, transport: str | None = None,
                           on_text: Callable[[str], Awaitable[None] | None] | None = None,
                           on_segment: Callable[[bytes, int, str, int], Awaitable[None]] | None = None,
                           preserve_vocal_tags: bool | None = None,
                           return_pcm: bool = True,
                           on_stream: Callable[[int, str, int, AsyncIterator[bytes]], Awaitable[None]] | None = None,
                           phrase_gate: Callable[[list[str]], Awaitable[bool]] | None = None,
                           fish_model: str | None = None,
                           ) -> tuple[str, bytes, int]:
        """Consume LLM deltas, synthesize while streaming, return (full_text, pcm, rate).
        `on_segment(pcm, rate, text, index)` (optional) receives each phrase's audio IN ORDER as soon as it is
        ready, so playback of sentence 1 starts while later sentences are still being written / synthesized.
        (The live WebSocket transport yields one continuous stream: it is delivered as a single segment.)
        preserve_vocal_tags (None = from cfg: Fish Drama 3 / S3 / S2 + fishVocalTags) keeps inline [cues] in the text
        sent to Fish; `on_segment` always receives the tag-free display text.
        `on_stream(index, text, rate, chunks)` (optional; HTTP transport + fishHttpStreamPcm) replaces on_segment
        with live raw PCM: it is awaited IN ORDER per phrase and iterates `chunks` (even-length s16le blocks) while
        that phrase is still downloading; the next phrase's request runs meanwhile (lookahead).
        `phrase_gate(phrases)` (optional; public speech): no phrase is sent to Fish before the gate approved it. Calls
        run one at a time and IN ORDER; the first phrase is asked about alone (first audio as early as possible) and
        phrases written while a call runs are coalesced into the next call. A False (or an error) blocks that batch
        and everything after it: nothing more is synthesized, the LLM stream is closed, already approved phrases still
        play, and the returned text is only the approved part. last_stats["blocked"] tells the caller.
        `fish_model`: one-reply Fish model override (the profile's own model otherwise)."""
        # Profile changes affect the next reply. All requests for this one use the same voice/model
        # and transport settings that were used to format its cues.
        voice = copy.copy(self)
        voice.cfg = self.cfg.copy()
        if fish_model:
            voice.cfg["fishModel"] = str(fish_model).strip()
        transport = transport or voice.transport
        if phrase_gate is not None and transport == "ws":
            transport = "sse"                        # the live socket has no per-phrase hand-off to gate
        if preserve_vocal_tags is None:
            preserve_vocal_tags = voice.preserve_vocal_tags
        model = voice.fish_model
        t0 = time.perf_counter()
        full: list[str] = []
        chunker = SentenceChunker(preserve_vocal_tags=preserve_vocal_tags, fish_model=model)

        def speech(text: str) -> str:
            return clean_for_speech(text, preserve_vocal_tags=preserve_vocal_tags, fish_model=model)
        first_audio_at: list[float] = []
        streaming_used = [False]
        blocked = [False]

        if transport == "ws":
            q: asyncio.Queue[str | None] = asyncio.Queue()   # unbounded: a dead socket never stalls the LLM reader

            async def phrase_iter() -> AsyncIterator[str]:
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            ws_task = asyncio.create_task(voice.stream_ws(phrase_iter()))
            try:
                try:
                    async for d in deltas:
                        full.append(d)
                        for ph in chunker.feed(d):
                            q.put_nowait(ph)
                    for ph in chunker.flush():
                        q.put_nowait(ph)
                finally:
                    q.put_nowait(None)
                pcm, rate = await asyncio.wait_for(ws_task, REMOTE_TTS_TIMEOUT)
            except BaseException:
                await _cancel_all([ws_task])         # LLM failed / timeout / caller cancelled: stop the socket
                raise
            if on_segment is not None and pcm:
                await on_segment(pcm, rate, _strip_tags("".join(full)), 0)
        else:
            synth = voice.synth_sse if transport == "sse" else voice.synth_http
            streaming = on_stream is not None and transport == "http" and voice.stream_pcm
            streaming_used[0] = streaming
            pcm_rate = voice.pcm_rate
            sem = asyncio.Semaphore(2)               # bounded concurrent Fish requests per reply
            tasks: list[asyncio.Task] = []
            emit_q: asyncio.Queue = asyncio.Queue()
            emitter: asyncio.Task | None = None
            gate_q: asyncio.Queue = asyncio.Queue()
            gate_task: asyncio.Task | None = None
            approved: list[str] = []

            async def gate_loop() -> None:
                closed = False
                while not closed:
                    batch = [await gate_q.get()]
                    while not gate_q.empty():
                        batch.append(gate_q.get_nowait())
                    if batch[-1] is None:
                        closed = True
                    batch = [b for b in batch if b is not None]
                    if not batch:
                        continue
                    ok = False
                    if not blocked[0]:
                        try:
                            ok = bool(await phrase_gate([p for p, _ in batch]))
                        except Exception:
                            ok = False                   # a screen that fails never lets text through
                    if ok:
                        approved.extend(p for p, _ in batch)
                    else:
                        blocked[0] = True
                    for _, fut in batch:
                        if not fut.done():
                            fut.set_result(ok)

            def gate_for(phrase: str) -> asyncio.Future | None:
                nonlocal gate_task
                if phrase_gate is None:
                    return None
                if gate_task is None:
                    gate_task = asyncio.create_task(gate_loop())
                fut = asyncio.get_running_loop().create_future()
                gate_q.put_nowait((phrase, fut))
                return fut

            async def emit_in_order() -> None:
                idx = 0
                while True:
                    item = await emit_q.get()
                    if item is None:
                        return
                    gate = item[-1]
                    if gate is not None and not await gate:
                        return                       # blocked: nothing from here on is spoken
                    if streaming:
                        task, phrase, chunk_q, _ = item
                        await on_stream(idx, _strip_tags(phrase), pcm_rate, _drain(chunk_q))
                        await task                   # a failed phrase stops the reply here (caller voices the rest)
                        idx += 1
                        continue
                    task, phrase, _ = item
                    seg_pcm, seg_rate = await task
                    if seg_pcm:
                        await on_segment(seg_pcm, seg_rate, _strip_tags(phrase), idx)
                        idx += 1

            async def _drain(chunk_q: asyncio.Queue) -> AsyncIterator[bytes]:
                while True:
                    item = await chunk_q.get()
                    if item is None:
                        return
                    if isinstance(item, BaseException):
                        raise item
                    yield item

            async def run_stream(phrase: str, chunk_q: asyncio.Queue, gate: asyncio.Future | None) -> tuple[bytes, int]:
                buf = bytearray()
                try:
                    if gate is not None and not await gate:
                        chunk_q.put_nowait(None)
                        return b"", pcm_rate
                    async with sem:
                        async for chunk in voice.stream_http_pcm(phrase):
                            if not first_audio_at:
                                first_audio_at.append(time.perf_counter() - t0)
                            buf += chunk
                            chunk_q.put_nowait(chunk)
                    if not buf:
                        raise RuntimeError("Fish returned an empty audio segment")
                except BaseException as exc:
                    chunk_q.put_nowait(exc if isinstance(exc, Exception) else RuntimeError("Fish stream cancelled"))
                    raise
                chunk_q.put_nowait(None)
                return bytes(buf), pcm_rate

            def spawn(phrase: str) -> None:
                gate = gate_for(phrase)
                if streaming:
                    chunk_q: asyncio.Queue = asyncio.Queue()
                    task = asyncio.create_task(run_stream(phrase, chunk_q, gate))
                    tasks.append(task)
                    emit_q.put_nowait((task, phrase, chunk_q, gate))
                    return
                task = asyncio.create_task(run(phrase, gate))
                tasks.append(task)
                if on_segment is not None:
                    emit_q.put_nowait((task, phrase, gate))

            async def run(phrase: str, gate: asyncio.Future | None = None) -> tuple[bytes, int]:
                if gate is not None and not await gate:
                    return b"", DEFAULT_PCM_RATE
                async with sem:
                    res = await synth(phrase)
                    if not res[0]:
                        raise RuntimeError("Fish returned an empty audio segment")
                    if not first_audio_at:
                        first_audio_at.append(time.perf_counter() - t0)
                    return res

            llm_error: Exception | None = None
            try:
                if on_segment is not None or streaming:
                    emitter = asyncio.create_task(emit_in_order())
                try:
                    if transport == "http" and not streaming and not voice.cfg.get("fishHttpChunked", False):
                        async for d in deltas:
                            full.append(d)
                        text = speech("".join(full))
                        if text and _strip_tags(text):
                            spawn(text)
                    else:
                        async for d in deltas:
                            full.append(d)
                            for ph in chunker.feed(d):
                                spawn(ph)
                            if blocked[0]:
                                break                # the screen stopped this reply: stop reading the LLM
                        if not blocked[0]:
                            for ph in chunker.flush():
                                spawn(ph)
                        else:
                            aclose = getattr(deltas, "aclose", None)
                            if aclose is not None:
                                await aclose()
                except Exception as exc:
                    # The LLM stream broke. Phrases already handed to Fish are still delivered in order (nothing
                    # is cut mid-word, the caller's voiced / unvoiced bookkeeping stays exact); raised after them.
                    llm_error = exc
                if emitter is not None:
                    # The ordered emitter settles FIRST. A producer that fails puts its error at the end of its own
                    # chunk queue, so the emitter still plays the blocks that did arrive, lets the consumer record
                    # the partial phrase, and raises that error itself - in order. Gathering the producers first
                    # would cancel the emitter mid-phrase and lose exactly that bookkeeping.
                    emit_q.put_nowait(None)
                    await asyncio.wait_for(emitter, REMOTE_TTS_TIMEOUT + 120.0)   # playback of queued segments
                if gate_task is not None:
                    gate_q.put_nowait(None)
                    if blocked[0]:
                        await _cancel_all([t for t in tasks if not t.done()] + [gate_task])
                    else:
                        await asyncio.wait_for(gate_task, REMOTE_TTS_TIMEOUT)
                results = (await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=blocked[0]),
                                                  REMOTE_TTS_TIMEOUT) if tasks else [])
                results = [r for r in results if isinstance(r, tuple)]
                if llm_error is not None and not blocked[0]:
                    raise llm_error
            except BaseException:
                extra = [t for t in (emitter, gate_task) if t is not None]
                await _cancel_all(tasks + extra)     # never leave work running
                raise
            rate = max((r for _, r in results), default=DEFAULT_PCM_RATE)
            if not return_pcm:
                # Caller already consumed every segment via on_segment; skip redundant full-reply join!
                pcm = b""
                audio_bytes = sum(len(p) for p, _ in results if p)
            else:
                gap = b"\x00\x00" * int(rate * 0.06)     # 60 ms breath between phrases
                pcm = gap.join(_resample_pcm(p, r, rate) for p, r in results if p)
                audio_bytes = len(pcm)
        self.last_stats = {"transport": transport, "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                           "firstAudioMs": round(first_audio_at[0] * 1000.0, 1) if first_audio_at else None,
                           "audioBytes": audio_bytes if transport != "ws" else len(pcm),
                           "streamPcm": streaming_used[0], "blocked": blocked[0]}
        if phrase_gate is not None and blocked[0]:
            return " ".join(_strip_tags(p) for p in approved).strip(), pcm, rate
        return "".join(full), pcm, rate

    async def save_wav(self, pcm: bytes, rate: int, prefix: str = "tts") -> Path | None:
        if not pcm or self.audio_dir is None:
            return None
        path = self.audio_dir / f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        return await asyncio.to_thread(write_wav, path, pcm, rate)
