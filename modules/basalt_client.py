"""Read-only, text-free Basalt diagnostics for Studio's spoken brain."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any
from urllib.parse import urlsplit

import httpx

from modules import server_keys

PROBE_TIMEOUT_SEC = 1.25
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def is_loopback_base(url: str) -> bool:
    """An HTTP loopback base without URL credentials or query parameters."""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    return (server_keys.is_local_url(url) and parsed.scheme in ("http", "https")
            and port != 0 and parsed.username is None and parsed.password is None
            and not (parsed.query or parsed.fragment or "\\" in url or any(c.isspace() for c in url)))


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _label(value: Any) -> str | None:
    return value.strip()[:120] or None if isinstance(value, str) else None


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if 0 <= value <= 1e15 and math.isfinite(value) else None


async def _get(client: httpx.AsyncClient, url: str, *, allow_loading: bool = False) -> tuple[int | None, Any]:
    code = None
    try:
        async with asyncio.timeout(PROBE_TIMEOUT_SEC), client.stream("GET", url) as response:
            code = response.status_code
            if code != 200 and not (code == 503 and allow_loading):
                return code, None
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                    return code, None
                body.extend(chunk)
            return code, json.loads(body)
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RecursionError):
        return code, None


async def probe(base_url: str) -> dict[str, Any]:
    """Probe the configured endpoint without loading a model or taking a generation slot."""
    if not is_loopback_base(base_url):
        return {"reachable": False, "state": "invalid_endpoint", "models": []}

    base = base_url.rstrip("/")
    root = base.removesuffix("/v1")
    # Release source: serve/handler.py and serve/service.py (Basalt v0.7.1).
    # https://github.com/jesdga95/basalt/blob/7f065b409ba365db6a44ad12d9b7e2fac203439d/serve/handler.py
    # https://github.com/jesdga95/basalt/blob/48d946489dda05df1d5bcd75966e07339bf9bdeb/docs/running.md
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                 headers={"Accept": "application/json"}) as client:
        (health_code, health), (models_code, models), (metrics_code, metrics), (slots_code, slots) = await asyncio.gather(
            _get(client, f"{root}/health", allow_loading=True),
            _get(client, f"{base}/models"),
            _get(client, f"{root}/metrics"),
            _get(client, f"{root}/slots"),
        )
    reachable = any(code is not None for code in (health_code, models_code, metrics_code, slots_code))
    return _status(reachable, any(code in (401, 403) for code in (models_code, metrics_code, slots_code)),
                   _object(health), _object(models), _object(metrics), slots)


def _status(reachable: bool, auth_required: bool, health: dict, models: dict, metrics: dict,
            slots: Any) -> dict[str, Any]:
    live = _object(metrics.get("live"))
    engine = _object(metrics.get("engine"))
    load = _object(health.get("load"))
    rows = models.get("data")
    catalog = []
    seen = set()
    for entry in rows[:100] if isinstance(rows, list) else ():
        row = _object(entry)
        model_id = _label(row.get("id"))
        if model_id and model_id not in seen:
            seen.add(model_id)
            catalog.append({"id": model_id, "loaded": _object(row.get("status")).get("value") == "loaded"})

    loaded_model = _label(health.get("model")) if health.get("loaded") is True else None
    loaded_model = loaded_model or next((row["id"] for row in catalog if row["loaded"]), None)
    if not reachable:
        state = "unreachable"
    elif health.get("loading") is True or health.get("status") == "starting" or live.get("state") in ("starting", "loading"):
        state = "loading"
    elif live.get("state") == "asleep" or health.get("asleep") is True:
        state = "asleep"
    elif loaded_model or health.get("loaded") is True:
        state = "ready"
    elif health.get("loaded") is False or live.get("state") == "unloaded":
        state = "unloaded"
    else:
        state = "reachable"

    last = metrics.get("requests")
    last = _object(last[0]) if isinstance(last, list) and last else {}
    totals = _object(metrics.get("totals"))
    conversation = _object(metrics.get("conversation"))
    slot_stats = _object(live.get("slots"))
    slot_rows = [_object(row) for row in slots[:64]] if isinstance(slots, list) else None
    slot_count = _number(slot_stats.get("total"))
    active_slots = _number(slot_stats.get("active"))
    if slot_rows:
        if slot_count is None:
            slot_count = len(slot_rows)
        if active_slots is None:
            active_slots = sum(row.get("is_processing") is True for row in slot_rows)
    return {
        "reachable": reachable,
        "state": state,
        "authRequired": auth_required or health.get("api_key") is True,
        "model": _label(health.get("model")) or _label(engine.get("model")),
        "loadedModel": loaded_model,
        "models": catalog,
        "contextTokens": (_number(health.get("max_context")) or _number(engine.get("max_context")) or None),
        "loadPercent": _number(load.get("percent", health.get("percent"))),
        "engineVersion": _label(engine.get("version")),
        "slotCount": slot_count,
        "activeSlots": active_slots,
        "queued": _number(slot_stats.get("queue_depth", live.get("queued"))),
        "liveDecodeTps": _number(live.get("tok_s")),
        "livePrefillTps": _number(live.get("prefill_tok_s_mean")),
        "requests": _number(totals.get("requests")),
        "parkedConversations": _number(conversation.get("parked")),
        "lastRequest": {
            "decodeTps": _number(last.get("decode_tok_s")),
            "ttftSec": _number(last.get("ttft_s")),
            "promptTokens": _number(last.get("prompt_tokens")),
            "cachedTokens": _number(last.get("reused")),
        },
    }
