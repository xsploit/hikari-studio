"""Fish realtime streaming ASR for push-to-talk (the 0.75 s voice path in docs/VOICE_PIPELINE_BENCHMARK.md).

Protocol (benchmark.py `realtime()`, android FishAsrRealtimeClient.kt; docs.fish.audio asr-realtime):
  wss://api.fish.audio/v1/asr/realtime, headers Authorization + model: transcribe-stream-2. Every frame in both
  directions is one MessagePack map in a binary frame with a "type" field.

    -> config { protocol_version 1, audio { pcm_s16le, 16000, 1 }, turn_detection { mode: manual },
                results { drafts, diarize false, tag_audio_events false }, context { terms ["Hikari"] } }
    <- session_started
    -> audio { data: bin }          40 ms / 1280-byte blocks of 16 kHz s16le mono, sent while the key is held
    -> audio (120 ms of silence) + finalize        on release (push-to-talk commit)
    <- draft / committed { text, user_turn, reason } / error
    -> audio_done                    closes the session

Audio sent before `session_started` is buffered and flushed in order, so capture starts the moment the
button goes down. One writer task owns the socket, so every send is serialized.
"""
from __future__ import annotations

import asyncio
import io
import re
import time
from typing import Any, Callable, Iterable
import wave

from modules import server_keys
from modules.fish_tts_stream import mp_pack, mp_unpack

FISH_ASR_URL = "wss://api.fish.audio/v1/asr/realtime"
FISH_ASR_MODEL = "transcribe-stream-2"
SAMPLE_RATE = 16_000
BYTES_PER_SEC = SAMPLE_RATE * 2                 # s16le mono
BLOCK_BYTES = 1_280                             # 40 ms
TRAILING_SILENCE_MS = 120                       # sent after release, before `finalize` (benchmark endpoint_ms)
MAX_SESSION_BYTES = BYTES_PER_SEC * 120         # 2 minutes of held push-to-talk
OPEN_TIMEOUT = 6.0
COMMIT_TIMEOUT = 6.0
ASR_MODES = ("realtime", "batch", "parakeet")

_CUES_RE = re.compile(r"\[[^\]]*\]|<\|[^|]*\|>")


class FishAsrError(RuntimeError):
    pass


def clean_transcript(text: Any) -> str:
    """benchmark.py clean(): audio-event cues and special tokens out, whitespace collapsed."""
    return " ".join(_CUES_RE.sub("", str(text or "")).split())


def silence(ms: float) -> bytes:
    """`ms` of 16 kHz s16le mono digital silence (32 bytes per millisecond, always an even length)."""
    return bytes(int(max(0.0, ms)) * (BYTES_PER_SEC // 1000))


def config_message(mode: str = "manual", terms: Iterable[str] = ("Hikari",)) -> dict[str, Any]:
    turn: dict[str, Any] = {"mode": mode}
    if mode == "auto":
        turn["silence_timeout_ms"] = 3000
    return {
        "type": "config",
        "protocol_version": 1,
        "audio": {"format": "pcm_s16le", "sample_rate": SAMPLE_RATE, "channels": 1},
        "turn_detection": turn,
        "results": {"drafts": True, "diarize": False, "tag_audio_events": False},
        "context": {"terms": [str(t)[:32] for t in terms][:100]},
    }


def pcm_to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    """16-bit mono WAV for the batch /v1/asr fallback."""
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm[: len(pcm) & ~1])
    return out.getvalue()


def asr_mode(cfg: dict[str, Any]) -> str:
    m = str((cfg or {}).get("fishAsrMode") or "realtime").lower()
    return m if m in ASR_MODES else "realtime"


class FishAsrSession:
    """One push-to-talk turn on the Fish realtime ASR socket."""

    def __init__(self, key: str = "", url: str = FISH_ASR_URL, *, model: str = FISH_ASR_MODEL,
                 terms: Iterable[str] = ("Hikari",), on_draft: Callable[[str], Any] | None = None,
                 open_timeout: float = OPEN_TIMEOUT) -> None:
        self.url = url
        self.model = model
        self.terms = tuple(terms)
        self.on_draft = on_draft
        self.open_timeout = open_timeout
        self._key = server_keys.key_for_url(url, "fish", (key or "").strip())
        if not self._key and not server_keys.is_local_url(url):
            raise FishAsrError("Fish realtime ASR needs a Fish API key and the official api.fish.audio endpoint")
        self._out: asyncio.Queue[tuple[str, bytes] | None] = asyncio.Queue()
        self._carry = b""
        self._block = bytearray()
        self.sent_bytes = 0
        self.ready = asyncio.Event()
        self.ready_ms: float | None = None
        self.committed: asyncio.Future[str] | None = None
        self._finalized = False
        self._ws: Any = None
        self._task: asyncio.Task | None = None
        self._t0 = 0.0
        self.stats: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "FishAsrSession":
        loop = asyncio.get_running_loop()
        self.committed = loop.create_future()
        self._t0 = time.perf_counter()
        self._task = asyncio.create_task(self._run())
        return self

    async def wait_ready(self, timeout: float | None = None) -> float:
        """Block until `session_started` (raises the session's error if it failed first)."""
        assert self.committed is not None, "start() first"
        ready = asyncio.ensure_future(self.ready.wait())
        try:
            await asyncio.wait({ready, self.committed}, timeout=timeout or self.open_timeout,
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
        if self.ready.is_set():
            return float(self.ready_ms or 0.0)
        if self.committed.done() and self.committed.exception() is not None:
            raise self.committed.exception()  # type: ignore[misc]
        raise FishAsrError("Fish ASR did not start in time")

    @property
    def failed(self) -> bool:
        c = self.committed
        return bool(c is not None and c.done() and not c.cancelled() and c.exception() is not None)

    def send_audio(self, pcm: bytes) -> None:
        """Queue 16 kHz s16le mono audio (any length; an odd trailing byte waits for its partner)."""
        if self._finalized or not pcm:
            return
        if self.sent_bytes >= MAX_SESSION_BYTES:
            return
        buf = self._carry + bytes(pcm)
        even = len(buf) & ~1
        self._carry = buf[even:]
        self._block += buf[:even]
        while len(self._block) >= BLOCK_BYTES:
            self._push(bytes(self._block[:BLOCK_BYTES]))
            del self._block[:BLOCK_BYTES]

    def _push(self, block: bytes) -> None:
        self.sent_bytes += len(block)
        self._out.put_nowait(("audio", block))

    async def commit(self, trailing_ms: float = TRAILING_SILENCE_MS, timeout: float = COMMIT_TIMEOUT) -> str:
        """Release: flush the partial block + `trailing_ms` of silence, finalize, await the committed text."""
        assert self.committed is not None, "start() first"
        if not self._finalized:
            self._finalized = True
            self._carry = b""
            tail = bytes(self._block) + silence(trailing_ms)
            self._block.clear()
            for off in range(0, len(tail), BLOCK_BYTES):
                self._push(tail[off:off + BLOCK_BYTES])
            self._out.put_nowait(("finalize", b""))
            self.stats["releasedAt"] = time.perf_counter()
        try:
            text = await asyncio.wait_for(asyncio.shield(self.committed), timeout)
        except asyncio.TimeoutError:
            raise FishAsrError("Fish ASR did not commit a transcript in time") from None
        released = self.stats.get("releasedAt")
        if released:
            self.stats["commitMs"] = round((time.perf_counter() - released) * 1000.0, 1)
        return text

    async def close(self) -> None:
        self._finalized = True
        self._out.put_nowait(None)
        task = self._task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), 1.5)
            except (asyncio.TimeoutError, Exception):
                pass
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if self.committed is not None and not self.committed.done():
            self.committed.set_exception(FishAsrError("Fish ASR session closed"))
        if self.committed is not None and self.committed.done() and not self.committed.cancelled():
            self.committed.exception()            # mark retrieved: no "exception never retrieved" noise

    async def __aenter__(self) -> "FishAsrSession":
        return self.start()

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------ socket task
    def _fail(self, exc: BaseException) -> None:
        if self.committed is not None and not self.committed.done():
            self.committed.set_exception(exc if isinstance(exc, FishAsrError)
                                         else FishAsrError(f"Fish ASR connection failed ({exc.__class__.__name__})"))

    async def _run(self) -> None:
        import websockets
        headers = {"model": self.model}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        reader: asyncio.Task | None = None
        try:
            async with websockets.connect(self.url, additional_headers=headers, compression=None,
                                          open_timeout=self.open_timeout, close_timeout=1,
                                          max_size=1 << 20, proxy=None) as ws:
                self._ws = ws
                await ws.send(mp_pack(config_message("manual", self.terms)))
                first = mp_unpack(await asyncio.wait_for(ws.recv(), self.open_timeout))
                if not isinstance(first, dict) or first.get("type") != "session_started":
                    code = first.get("code") or first.get("error_type") if isinstance(first, dict) else None
                    raise FishAsrError(f"Fish ASR setup failed ({str(code or 'unavailable')[:40]})")
                self.ready_ms = round((time.perf_counter() - self._t0) * 1000.0, 1)
                self.stats["readyMs"] = self.ready_ms
                self.ready.set()
                reader = asyncio.create_task(self._read(ws))
                while True:
                    # Wake up for the next block OR for the reader ending. A reader that stopped on a fatal Fish
                    # error (or whose socket closed) gets no more audio queued by the caller: waiting on the queue
                    # alone would keep this upstream socket open until the mic is released.
                    getter = asyncio.ensure_future(self._out.get())
                    try:
                        await asyncio.wait({getter, reader}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        if not getter.done():
                            getter.cancel()
                    if not getter.done() or getter.cancelled():
                        break                             # reader is done: stop writing, the socket closes below
                    item = getter.result()
                    if item is None:
                        break
                    kind, data = item
                    if kind == "audio":
                        await ws.send(mp_pack({"type": "audio", "data": data}))
                    else:
                        await ws.send(mp_pack({"type": "finalize"}))
                    if reader.done():
                        break
                try:
                    await ws.send(mp_pack({"type": "audio_done"}))
                except Exception:
                    pass
        except BaseException as exc:
            self._fail(exc)
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            if reader is not None and not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            self._fail(FishAsrError("Fish ASR closed without a transcript"))

    async def _read(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, str):
                    continue
                try:
                    event = mp_unpack(raw)
                except Exception:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "draft":
                    text = clean_transcript(event.get("text"))
                    if text and self.on_draft is not None:
                        try:
                            res = self.on_draft(text)
                            if asyncio.iscoroutine(res):
                                await res
                        except Exception:
                            pass
                elif kind == "committed":
                    user_turn = event.get("user_turn", True) is not False and \
                        str(event.get("turn_kind") or "user") == "user"
                    text = clean_transcript(event.get("text"))
                    if user_turn and (text or self._finalized):
                        self.stats["reason"] = str(event.get("reason") or "")
                        if self.committed is not None and not self.committed.done():
                            self.committed.set_result(text)
                        return
                elif kind == "error":
                    if event.get("recoverable") is True:
                        continue
                    code = str(event.get("error_type") or event.get("code") or "error")[:40]
                    self._fail(FishAsrError(f"Fish ASR {code}"))
                    return
        except Exception as exc:
            self._fail(exc)
        finally:
            self._fail(FishAsrError("Fish ASR closed without a transcript"))


async def transcribe_realtime(pcm: bytes, key: str = "", url: str = FISH_ASR_URL, *,
                              trailing_ms: float = TRAILING_SILENCE_MS, **kw: Any) -> str:
    """Stream a finished 16 kHz clip through one realtime session (tests / tools)."""
    async with FishAsrSession(key, url, **kw) as session:
        session.send_audio(pcm)
        return await session.commit(trailing_ms)


async def transcribe_with_fallback(pcm: bytes, realtime: Callable[[bytes], Any],
                                   batch: Callable[[bytes], Any]) -> tuple[str, str]:
    """(text, "realtime" | "batch"): realtime first; any realtime failure re-sends the same audio as one WAV
    to the batch recognizer (`batch(wav_bytes)`)."""
    try:
        return str(await realtime(pcm) or ""), "realtime"
    except (FishAsrError, OSError, asyncio.TimeoutError):
        pass
    return str(await batch(pcm_to_wav(pcm)) or ""), "batch"
