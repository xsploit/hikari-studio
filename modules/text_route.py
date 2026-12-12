"""Selectable local text route for Hikari's SPOKEN lines (private chat, Twitch replies, commentary).

ai.spokenTextRoute = "hosted" (default)  -> nothing here is used; every turn goes to the hosted gateway as before.
ai.spokenTextRoute = "local"             -> the same messages go to a local OpenAI-compatible server (Basalt with
                                            Qwen4) on the loopback interface; the hosted gateway is the fallback.

Only the text of spoken lines moves. Voice (Fish), moderation, notes, vision, embeddings and the game Decider keep
using what they use today.

Rules
  * Loopback only, no key is ever sent.
  * Thinking is pinned OFF with the exact value validated for the running build (ai.localThinkingOff, "off" for the
    supplied preset; other Basalt builds may want "none"). A server that rejects the value (HTTP 400) or that
    thinks anyway (reasoning text / reasoning tokens / a leading <think>) latches this route off: the value is
    never dropped, never switched, and a thinking reply is never spoken.
  * A failure says WHERE it happened (RouteFailure.stage):
      before_output   nothing was handed to the caller          -> the caller may ask the hosted route, once
      after_output    text was already handed over              -> no automatic retry (it may already be audible)
    A cancelled turn (barge-in) is not a failure and never triggers a fallback.
  * One local slot: turns queue on a semaphore; a wait longer than ai.localSlotWaitSec is "queue_stall".
  * Three failures in a row pause the route for a minute (the hosted route carries the stream meanwhile).
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

import httpx

from modules import basalt_client, http_pool, server_keys
from modules.vercel_gateway import completion_token_limit

ROUTES = ("hosted", "local")
LANES = ("chat", "twitch", "commentary")
# Basalt's frontend.py maps both spellings to enable_thinking=False; keep the deployed default.
# https://github.com/jesdga95/basalt/blob/7f065b409ba365db6a44ad12d9b7e2fac203439d/serve/frontend.py
THINKING_OFF_VALUES = ("off", "none")
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:18304/v1"
DEFAULT_LOCAL_MODEL = "Qwen4-35B-A3B"
BREAKER_FAILURES = 3
BREAKER_COOLDOWN_SEC = 60.0
BASALT_PROBE_TTL_SEC = 2.0
THINK_PROBE_CHARS = 7                      # len("<think>")

LOCAL_ROUTE_DEFAULTS: dict[str, Any] = {
    "spokenTextRoute": "hosted",           # hosted | local
    "localTextBaseUrl": DEFAULT_LOCAL_BASE_URL,
    "localTextModel": DEFAULT_LOCAL_MODEL,
    "localThinkingOff": "off",             # the reasoning_effort value that turns thinking off on THIS build
    "localTextFallback": True,             # hosted route answers when the local one fails before any output
    "localTextLanes": list(LANES),
    "localFirstTextTimeoutSec": 8.0,       # request sent -> first text
    "localStallTimeoutSec": 6.0,           # gap between two stream events after the first text
    "localSlotWaitSec": 2.0,               # wait for the single local slot
    "localSessionPrefix": "hikari",        # x-session-id = <prefix>-<lane>: one stable prompt-cache session per lane
}


def sanitize_local_route_patch(out: dict[str, Any]) -> dict[str, Any]:
    """Validate the local-route fields of an `ai` patch in place (unknown values fall back to the safe default)."""
    if "spokenTextRoute" in out:
        v = str(out["spokenTextRoute"] or "").strip().lower()
        out["spokenTextRoute"] = v if v in ROUTES else "hosted"
    if "localTextBaseUrl" in out:
        v = str(out["localTextBaseUrl"] or "").strip().rstrip("/")[:200]
        out["localTextBaseUrl"] = v if server_keys.is_loopback_base(v) else DEFAULT_LOCAL_BASE_URL
    if "localTextModel" in out:
        out["localTextModel"] = str(out["localTextModel"] or "").strip()[:120] or DEFAULT_LOCAL_MODEL
    if "localThinkingOff" in out:
        v = str(out["localThinkingOff"] or "").strip().lower()
        out["localThinkingOff"] = v if v in THINKING_OFF_VALUES else "off"
    if "localTextFallback" in out:
        out["localTextFallback"] = out["localTextFallback"] is not False
    if "localTextLanes" in out:
        lanes = out["localTextLanes"] if isinstance(out["localTextLanes"], (list, tuple)) else []
        out["localTextLanes"] = [l for l in LANES if l in {str(x).strip().lower() for x in lanes}]
    for key, lo, hi in (("localFirstTextTimeoutSec", 1.0, 60.0), ("localStallTimeoutSec", 1.0, 60.0),
                        ("localSlotWaitSec", 0.0, 30.0)):
        if key in out:
            try:
                out[key] = max(lo, min(hi, float(out[key])))
            except (TypeError, ValueError):
                out[key] = LOCAL_ROUTE_DEFAULTS[key]
    if "localSessionPrefix" in out:
        v = "".join(c for c in str(out["localSessionPrefix"] or "") if c.isalnum() or c in "-_")[:40]
        out["localSessionPrefix"] = v or "hikari"
    return out


class RouteFailure(RuntimeError):
    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(f"local text route failed {stage}: {reason}")
        self.stage, self.reason = stage, reason


def _num(v: Any) -> float | int | None:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class LocalTextRoute:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._slot: asyncio.Semaphore | None = None
        self._slot_loop: Any = None
        self._background: asyncio.Task | None = None   # the background request holding (or waiting for) the slot
        self._basalt_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._basalt_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.latched = ""                  # why the route switched itself off ("" = not latched)
        self._fails = 0
        self._paused_until = 0.0
        self.last: dict[str, dict[str, Any]] = {}          # lane -> safe metrics of its last local attempt
        self.counts = {"ok": 0, "failed": 0, "fallback": 0, "barged": 0}
        self._sig = self._signature()

    # ------------------------------------------------------------ config
    def _signature(self) -> tuple:
        return (self.base_url, self.model, self.thinking_off)

    def update_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        sig = self._signature()
        if sig != self._sig:               # another server / model / validated value: an operator decision, so the
            self._sig = sig                # latch and the pause are cleared
            self.latched, self._fails, self._paused_until = "", 0, 0.0

    def reset(self) -> None:
        self.latched, self._fails, self._paused_until = "", 0, 0.0

    @property
    def selected(self) -> bool:
        return str(self.cfg.get("spokenTextRoute") or "hosted").lower() == "local"

    @property
    def base_url(self) -> str:
        return str(self.cfg.get("localTextBaseUrl") or DEFAULT_LOCAL_BASE_URL).rstrip("/")

    @property
    def model(self) -> str:
        return str(self.cfg.get("localTextModel") or DEFAULT_LOCAL_MODEL)

    @property
    def thinking_off(self) -> str:
        v = str(self.cfg.get("localThinkingOff") or "off").lower()
        return v if v in THINKING_OFF_VALUES else "off"

    @property
    def fallback(self) -> bool:
        return self.cfg.get("localTextFallback", True) is not False

    def _sec(self, key: str) -> float:
        try:
            return float(self.cfg.get(key, LOCAL_ROUTE_DEFAULTS[key]))
        except (TypeError, ValueError):
            return float(LOCAL_ROUTE_DEFAULTS[key])

    def blocked(self, lane: str) -> str:
        """"" when `lane` should try the local route now, else why not."""
        if not self.selected:
            return "not_selected"
        lanes = self.cfg.get("localTextLanes")
        if isinstance(lanes, (list, tuple)) and lane not in lanes:
            return "lane_off"
        if not server_keys.is_loopback_base(self.base_url):
            return "not_loopback"
        if self.latched:
            return f"latched:{self.latched}"
        if time.monotonic() < self._paused_until:
            return "paused"
        return ""

    def wants(self, lane: str) -> bool:
        return self.selected and self.blocked(lane) in ("",)

    # ------------------------------------------------------------ request
    def session_id(self, lane: str) -> str:
        return f"{str(self.cfg.get('localSessionPrefix') or 'hikari')}-{lane}"

    def request(self, messages: list[dict[str, Any]], lane: str, *, max_tokens: int | None = None,
                temperature: float | None = None) -> tuple[str, dict[str, str], dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": True,
            "temperature": float(temperature if temperature is not None else self.cfg.get("temperature", 0.82)),
            "reasoning_effort": self.thinking_off,
            "stream_options": {"include_usage": True},
        }
        tokens = completion_token_limit(self.cfg, max_tokens)
        if tokens is not None:
            payload["max_tokens"] = tokens
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
                   "x-session-id": self.session_id(lane)}          # no Authorization: loopback, no key
        return f"{self.base_url}/chat/completions", headers, payload

    def _slot_for_loop(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._slot is None or self._slot_loop is not loop:
            self._slot, self._slot_loop = asyncio.Semaphore(1), loop
        return self._slot

    def _fail(self, lane: str, m: dict[str, Any], stage: str, reason: str, *, latch: bool = False) -> RouteFailure:
        self.counts["failed"] += 1
        self._fails += 1
        if latch:
            self.latched = reason
            print(f"[Hikari Studio] Local text route switched OFF ({reason}); the hosted route is used until the "
                  "local server / model / thinking value is changed or the Studio restarts.", flush=True)
        elif self._fails >= BREAKER_FAILURES:
            self._paused_until = time.monotonic() + BREAKER_COOLDOWN_SEC
            self._fails = 0
            print(f"[Hikari Studio] Local text route paused {int(BREAKER_COOLDOWN_SEC)} s after repeated failures "
                  f"(last: {reason}).", flush=True)
        m.update(ok=False, stage=stage, reason=reason)
        self.last[lane] = m
        return RouteFailure(stage, reason)

    async def stream(self, messages: list[dict[str, Any]], lane: str, *, max_tokens: int | None = None,
                     temperature: float | None = None) -> AsyncIterator[str]:
        """Text deltas of one local reply. Raises RouteFailure (stage before_output / after_output)."""
        t0 = time.perf_counter()
        m: dict[str, Any] = {"route": "local", "lane": lane, "at": round(time.time(), 3), "ok": None,
                             "model": self.model, "session": self.session_id(lane)}
        why = self.blocked(lane)
        if why:
            m.update(ok=False, stage="before_output", reason=why)
            self.last[lane] = m
            raise RouteFailure("before_output", why)
        slot = self._slot_for_loop()
        if self._background is not None and not self._background.done():
            self._background.cancel()      # a spoken line always goes first: background work is retried later
        try:
            await asyncio.wait_for(slot.acquire(), max(0.01, self._sec("localSlotWaitSec")))
        except asyncio.TimeoutError:
            raise self._fail(lane, m, "before_output", "queue_stall") from None
        m["slotWaitMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
        endpoint, headers, payload = self.request(messages, lane, max_tokens=max_tokens, temperature=temperature)
        first_timeout, stall_timeout = self._sec("localFirstTextTimeoutSec"), self._sec("localStallTimeoutSec")
        handed = False                     # text was handed to the caller
        held = ""                          # first characters, kept back until they are known not to be <think>
        finished = False
        cm = None
        try:
            try:
                cm = http_pool.client().stream("POST", endpoint, headers=headers, json=payload,
                                               timeout=httpx.Timeout(None, connect=3.0))
                resp = await asyncio.wait_for(cm.__aenter__(), first_timeout)
                if resp.status_code >= 400:
                    await resp.aread()
                    # 400 = this build does not accept the pinned thinking value: never retried without it.
                    raise self._fail(lane, m, "before_output", f"http_{resp.status_code}",
                                     latch=resp.status_code == 400)
                lines = resp.aiter_lines().__aiter__()
                while True:
                    limit = stall_timeout if handed else max(0.05, first_timeout - (time.perf_counter() - t0))
                    try:
                        line = await asyncio.wait_for(lines.__anext__(), limit)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        raise self._fail(lane, m, "after_output" if handed else "before_output",
                                         "stall" if handed else "first_text_timeout") from None
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        finished = True
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("error"):
                        raise self._fail(lane, m, "after_output" if handed else "before_output", "stream_error")
                    self._note_usage(m, obj)
                    if (m.get("reasoningTokens") or 0) > 0 and not self.latched:
                        if not handed:
                            raise self._fail(lane, m, "before_output", "thinking_tokens", latch=True)
                        # counted at the end of a reply that was already handed over: that line stands, the
                        # route is switched off for the next one
                        self.latched = "thinking_tokens"
                        print("[Hikari Studio] Local text route switched OFF (thinking_tokens).", flush=True)
                    for ch in obj.get("choices") or []:
                        if not isinstance(ch, dict):
                            continue
                        delta = ch.get("delta") or {}
                        if delta.get("reasoning_content") or delta.get("reasoning"):
                            raise self._fail(lane, m, "after_output" if handed else "before_output",
                                             "thinking_text", latch=True)
                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            if "firstTextMs" not in m:
                                m["firstTextMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
                            if not handed:
                                held += text
                                probe = held.lstrip()
                                if len(probe) < THINK_PROBE_CHARS and not ch.get("finish_reason"):
                                    continue
                                if probe.lower().startswith("<think"):
                                    raise self._fail(lane, m, "before_output", "thinking_tag", latch=True)
                                handed, text, held = True, held, ""
                            yield text
                        reason = ch.get("finish_reason")
                        if reason == "error":
                            raise self._fail(lane, m, "after_output" if handed else "before_output", "stream_error")
                        if reason:
                            finished = True
                if not finished:
                    raise self._fail(lane, m, "after_output" if handed else "before_output", "no_terminal_event")
                if held:                   # a very short whole reply (under the probe length)
                    if held.lstrip().lower().startswith("<think"):
                        raise self._fail(lane, m, "before_output", "thinking_tag", latch=True)
                    handed = True
                    yield held
                if not handed:
                    raise self._fail(lane, m, "before_output", "empty_reply")
            except RouteFailure:
                raise
            except (asyncio.CancelledError, GeneratorExit):
                self.counts["barged"] += 1         # barge-in / caller stopped listening: not a failure
                m.update(ok=None, stage="cancelled", reason="cancelled")
                self.last[lane] = m
                raise
            except (httpx.HTTPError, OSError, asyncio.TimeoutError) as exc:
                raise self._fail(lane, m, "after_output" if handed else "before_output",
                                 exc.__class__.__name__) from None
            self._fails = 0
            self.counts["ok"] += 1
            m.update(ok=True, ms=round((time.perf_counter() - t0) * 1000.0, 1))
            self.last[lane] = m
        finally:
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass
            slot.release()

    @staticmethod
    def _note_usage(m: dict[str, Any], obj: dict[str, Any]) -> None:
        """Numbers only: token counts, cached tokens and the server's own timings. Never text."""
        usage = obj.get("usage")
        if isinstance(usage, dict):
            for src, dst in (("prompt_tokens", "promptTokens"), ("completion_tokens", "completionTokens")):
                if _num(usage.get(src)) is not None:
                    m[dst] = usage[src]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if _num(cached) is not None:
                m["cachedTokens"] = cached
            rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if _num(rt) is not None:
                m["reasoningTokens"] = rt
        timings = obj.get("timings")
        if isinstance(timings, dict):
            m["serverTimings"] = {str(k)[:40]: v for k, v in list(timings.items())[:16] if _num(v) is not None}

    async def complete(self, messages: list[dict[str, Any]], lane: str, *, max_tokens: int | None = None,
                       temperature: float | None = None) -> str:
        """A whole reply (Twitch replies, commentary). Nothing is spoken until it returns, so ANY failure here is
        'before output' for the caller: the hosted route may answer instead."""
        parts: list[str] = []
        try:
            async for d in self.stream(messages, lane, max_tokens=max_tokens, temperature=temperature):
                parts.append(d)
        except RouteFailure as exc:
            raise RouteFailure("before_output", exc.reason) from None
        text = "".join(parts).strip()
        if not text:
            raise RouteFailure("before_output", "empty_reply")
        return text

    async def background_complete(self, messages: list[dict[str, Any]], *, max_tokens: int = 1200,
                                  temperature: float = 0.1, timeout: float = 240.0) -> str:
        """One whole non-streamed reply for background work (memory consolidation), never spoken. Same server,
        model and thinking-off value as the spoken lanes, and the same single slot: it waits its turn there, so
        a spoken line never shares the model with it. Spoken-lane selection, lanes, latch and breaker do not
        apply. A spoken line that needs the slot cancels this request (RouteFailure 'preempted'). Raises
        RouteFailure. Never falls back to the hosted route."""
        if not server_keys.is_loopback_base(self.base_url):
            raise RouteFailure("before_output", "not_loopback")
        payload = {"model": self.model, "messages": messages, "stream": False, "temperature": float(temperature),
                   "max_tokens": int(max_tokens), "reasoning_effort": self.thinking_off}
        headers = {"Content-Type": "application/json", "x-session-id": self.session_id("memory")}
        slot = self._slot_for_loop()

        async def _call() -> httpx.Response:
            async with slot:
                return await http_pool.client().post(f"{self.base_url}/chat/completions", headers=headers,
                                                     json=payload, timeout=httpx.Timeout(timeout, connect=3.0))
        call = asyncio.ensure_future(_call())
        self._background = call
        try:
            resp = await call
        except asyncio.CancelledError:
            me = asyncio.current_task()
            if me is not None and me.cancelling():      # our own caller was cancelled: not a preemption
                raise
            raise RouteFailure("before_output", "preempted") from None
        except (httpx.HTTPError, OSError) as exc:
            raise RouteFailure("before_output", exc.__class__.__name__) from None
        finally:
            if self._background is call:
                self._background = None
        if resp.status_code >= 400:
            raise RouteFailure("before_output", f"http_{resp.status_code}")
        try:
            msg = ((resp.json().get("choices") or [{}])[0].get("message") or {})
        except (ValueError, AttributeError, IndexError):
            raise RouteFailure("before_output", "bad_json") from None
        text = msg.get("content") if isinstance(msg.get("content"), str) else ""
        if not text.strip():
            raise RouteFailure("before_output", "empty_reply")
        return text

    def _lane_status(self, lane: str) -> dict[str, str]:
        why = self.blocked(lane)
        if not why:
            route = "local"
        elif why in ("not_selected", "lane_off"):
            route = "hosted"
        else:
            route = "hosted_fallback" if self.fallback else "blocked"
        return {"route": route, "reason": why, "session": self.session_id(lane)}

    async def _refresh_basalt(self, base_url: str) -> dict[str, Any]:
        try:
            result = await basalt_client.probe(base_url)
            self._basalt_cache[base_url] = (time.monotonic() + BASALT_PROBE_TTL_SEC, result)
            return result
        finally:
            self._basalt_tasks.pop(base_url, None)

    async def _cached_basalt(self, base_url: str) -> dict[str, Any]:
        now = time.monotonic()
        for key, (expires, _) in list(self._basalt_cache.items()):
            if expires <= now:
                del self._basalt_cache[key]
        cached = self._basalt_cache.get(base_url)
        if cached is not None:
            return cached[1]
        task = self._basalt_tasks.get(base_url)
        if task is None:
            task = asyncio.create_task(self._refresh_basalt(base_url))
            self._basalt_tasks[base_url] = task
        # A disconnected dashboard must not cancel a probe another dashboard is waiting on.
        return await asyncio.shield(task)

    async def status_with_basalt(self) -> dict[str, Any]:
        """Add an on-demand probe to the usual snapshot while the local brain is selected."""
        base_url = self.base_url
        basalt = await self._cached_basalt(base_url) if self.selected else None
        status = self.status()
        if basalt is not None and self.selected and base_url == self.base_url:
            status["basalt"] = basalt
        return status

    def status(self) -> dict[str, Any]:
        lane_status = {lane: self._lane_status(lane) for lane in LANES}
        return {"selected": "local" if self.selected else "hosted", "baseUrl": self.base_url, "model": self.model,
                "thinkingOff": self.thinking_off, "fallback": self.fallback,
                "lanes": [lane for lane, state in lane_status.items() if state["route"] == "local"],
                "laneStatus": lane_status, "latched": self.latched,
                "pausedSec": max(0.0, round(self._paused_until - time.monotonic(), 1)),
                "counts": dict(self.counts), "last": {k: dict(v) for k, v in self.last.items()}}
