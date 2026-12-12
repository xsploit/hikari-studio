"""The one obs-websocket (v5) client: connect with the local OBS config, send a request, read the stream status.

Used by the ET Legacy game plugin (is the stream on air, the game source's screenshot) and by the Studio, whose mode
follows the OBS stream. A probe that gets no clear answer returns None: the caller keeps what it knew.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect


async def obs_request(ws: Any, request_type: str, request_id: str, request_data: dict | None = None) -> dict:
    payload: dict[str, Any] = {"requestType": request_type, "requestId": request_id}
    if request_data:
        payload["requestData"] = request_data
    await ws.send(json.dumps({"op": 6, "d": payload}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("op") == 7 and (msg.get("d") or {}).get("requestId") == request_id:
            return msg.get("d") or {}


async def obs_connect(config_path: Path | None = None) -> Any:
    path = config_path or (Path(os.environ["APPDATA"]) / "obs-studio/plugin_config/obs-websocket/config.json")
    config = json.loads(path.read_text(encoding="utf8"))
    ws = await connect(f'ws://127.0.0.1:{int(config["server_port"])}')
    hello = json.loads(await ws.recv())["d"]
    identify: dict[str, Any] = {"rpcVersion": 1, "eventSubscriptions": 0}
    if (auth := hello.get("authentication")):
        digest = hashlib.sha256((config["server_password"] + auth["salt"]).encode()).digest()
        secret = base64.b64encode(digest).decode()
        proof = hashlib.sha256((secret + auth["challenge"]).encode()).digest()
        identify["authentication"] = base64.b64encode(proof).decode()
    await ws.send(json.dumps({"op": 1, "d": identify}))
    if json.loads(await ws.recv()).get("op") != 2:
        await ws.close()
        return None
    return ws


async def obs_stream_status(timeout: float = 1.5) -> dict[str, bool] | None:
    """{"active", "reconnecting"} of the OBS stream output, or None when OBS could not be asked (not running,
    refused, timed out, or a reply without the status)."""
    try:
        async with asyncio.timeout(timeout):
            ws = await obs_connect()
            if ws is None:
                return None
            async with ws:
                data = (await obs_request(ws, "GetStreamStatus", "live")).get("responseData") or {}
                if "outputActive" not in data:
                    return None
                return {"active": bool(data["outputActive"]), "reconnecting": bool(data.get("outputReconnecting"))}
    except Exception:
        return None


async def obs_stream_on() -> bool | None:
    """The OBS stream is on: live, or reconnecting (still the same broadcast). None: unknown - not a stop."""
    status = await obs_stream_status()
    return None if status is None else status["active"] or status["reconnecting"]
