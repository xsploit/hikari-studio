"""Auto-discovering Plugin Manager for Hikari Studio.
Drop any .py file defining a StudioPlugin subclass into plugins/ and it registers cleanly.
Supports live enable/disable, per-plugin configurable settings, and hook introspection.
"""
from __future__ import annotations

import asyncio
import importlib.util
import math
from pathlib import Path
import time
from typing import Any, Awaitable

from .events import HookRegistry
from .game_events import effective_speak


class StudioPlugin:
    """Base class for all Hikari Studio plugins."""
    id: str = "unnamed"
    name: str = "Unnamed Plugin"
    version: str = "1.0.0"
    description: str = ""
    default_enabled: bool = True
    default_settings: dict[str, Any] = {}

    def __init__(self) -> None:
        self.enabled: bool = bool(self.default_enabled)
        self.settings: dict[str, Any] = dict(self.default_settings)

    def register(self, hooks: HookRegistry, ctx: Any) -> None:
        """Override to bind hooks via hooks.register(self.id, '<hook>', self.handler)."""
        raise NotImplementedError

    def on_settings_changed(self, patch: dict[str, Any]) -> None:
        self.settings.update(patch)

    def persisted_settings(self) -> dict[str, Any]:
        return dict(self.settings)


class GameIntegrationPlugin(StudioPlugin):
    """Minimal, game-agnostic base class for Hikari Studio game integrations.

    Provides first-class lifecycle and event-contract wiring as defined in
    ``docs/architecture/game-integrations.md``:
    - Disabled by default (``default_enabled = False``).
    - Auto-binds ``on_studio_start``, ``on_studio_stop``, and ``on_prompt_context``.
    - Supports both normal Studio startup/shutdown and live runtime enable/disable toggles.
    - Routes normalized ``core.game_events`` dicts through the ``on_game_event`` hook and
      ``studio.enqueue_commentary`` (never enqueuing ``speak == "silent"`` events as speech).
    - Defines uniform ``start``, ``stop``, ``decide``, and ``describe`` extension points.
    """

    is_abstract: bool = True
    default_enabled: bool = False
    DEFAULT_COMMENTARY_TTL_SEC: float = 45.0

    def __init__(self) -> None:
        super().__init__()
        self.studio: Any = None
        self.hooks: HookRegistry | None = None
        self._running: bool = False
        self._stop_needed: bool = False
        self._lifecycle_lock: asyncio.Lock | None = None
        self._lifecycle_tasks: set[asyncio.Task[Any]] = set()
        self.last_lifecycle_error: str = ""

    def _get_lifecycle_lock(self) -> asyncio.Lock:
        if self._lifecycle_lock is None:
            self._lifecycle_lock = asyncio.Lock()
        return self._lifecycle_lock

    def _observe_lifecycle_task(self, task: asyncio.Task[Any]) -> None:
        """Detach completed lifecycle tasks and surface any unexpected failures."""
        self._lifecycle_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.last_lifecycle_error = f"{exc.__class__.__name__}: {exc}"
            print(
                f"[Hikari Studio] Game integration '{self.id}' lifecycle error: {self.last_lifecycle_error}",
                flush=True,
            )

    def schedule_lifecycle(self, coro: Awaitable[Any]) -> asyncio.Task[Any] | None:
        """Schedule serialized lifecycle work (live toggle, restart) with failure observation."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if hasattr(coro, "close"):
                coro.close()  # type: ignore[union-attr]
            return None
        task = loop.create_task(coro)
        self._lifecycle_tasks.add(task)
        task.add_done_callback(self._observe_lifecycle_task)
        return task

    def register(self, hooks: HookRegistry, ctx: Any) -> None:
        """Bind Studio lifecycle and prompt-context hooks, then invoke ``on_register``."""
        self.studio = ctx
        self.hooks = hooks
        self._running = False
        self._stop_needed = False
        self._lifecycle_lock = None
        self._lifecycle_tasks.clear()
        self.last_lifecycle_error = ""
        hooks.register(self.id, "on_studio_start", self._on_studio_start)
        hooks.register(self.id, "on_studio_stop", self._on_studio_stop, run_when_disabled=True)
        hooks.register(self.id, "on_prompt_context", self._on_prompt_context)
        self.on_register(hooks, ctx)

    def on_register(self, hooks: HookRegistry, ctx: Any) -> None:
        """Optional hook for subclasses to initialize state or bind extra hooks."""

    def needs_restart(self) -> bool:
        """Return True when live settings require restarting an already-running integration."""
        return False

    def status(self) -> dict[str, Any]:
        """Return lightweight runtime status exposed via ``PluginManager.list_metadata()``."""
        return {
            "running": self._running,
            "lastError": self.last_lifecycle_error,
        }

    async def _reconcile_lifecycle(self) -> None:
        """Reconcile running state against ``enabled``, ``studio_started``, and ``needs_restart``."""
        async with self._get_lifecycle_lock():
            should_run = bool(
                self.enabled and self.hooks is not None and self.hooks.studio_started
            )
            if should_run and self._running and self.needs_restart():
                await self.stop()
                self._running = False
                self._stop_needed = False
            if should_run and not self._running:
                self._stop_needed = True
                try:
                    await self.start()
                except Exception as exc:
                    self._running = False
                    self.last_lifecycle_error = f"{exc.__class__.__name__}: {exc}"
                    raise
                self._running = True
                self.last_lifecycle_error = ""
            elif not should_run and (self._running or self._stop_needed):
                await self.stop()
                self._running = False
                self._stop_needed = False

    async def _on_studio_start(self, _ctx: Any = None, _data: Any = None) -> None:
        await self._reconcile_lifecycle()

    async def _on_studio_stop(self, _ctx: Any = None, _data: Any = None) -> None:
        current = asyncio.current_task()
        pending = [t for t in list(self._lifecycle_tasks) if t is not current and not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._reconcile_lifecycle()

    def on_enabled_changed(self) -> None:
        """Start or stop live when toggled after ``on_studio_start`` has already fired."""
        if self.hooks is None or not self.hooks.studio_started:
            return
        self.schedule_lifecycle(self._reconcile_lifecycle())

    async def _on_prompt_context(self, _ctx: Any = None, _data: Any = None) -> str:
        if not self.enabled:
            return ""
        result = self.describe()
        if asyncio.iscoroutine(result):
            result = await result
        return str(result or "")

    def emit_game_event(
        self,
        event: dict[str, Any],
        *,
        enqueue: bool = True,
        ttl_sec: float | None = None,
    ) -> bool:
        """Broadcast a normalized game event to ``on_game_event`` hooks and, unless silent,
        enqueue it on ``studio.enqueue_commentary`` with a monotonic ``expires_at`` deadline.

        Returns True iff commentary enqueued it.
        """
        payload = dict(event)
        if payload.get("expires_at") is None:
            ttl = self.DEFAULT_COMMENTARY_TTL_SEC if ttl_sec is None else float(ttl_sec)
            if math.isfinite(ttl) and ttl > 0.0:
                payload["expires_at"] = time.monotonic() + ttl
        if self.hooks is not None:
            self.hooks.emit_sync("on_game_event", self.studio, payload)
        if not enqueue or effective_speak(payload) == "silent":
            return False
        enqueue_fn = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue_fn):
            return False
        return bool(enqueue_fn(payload))

    async def start(self) -> None:
        """Start the game integration (open sockets, servers, or background loops)."""

    async def stop(self) -> None:
        """Stop the game integration and release sockets, tasks, and transient state."""

    def describe(self) -> str:
        """Return a short plain-language or JSON context fragment for Hikari's chat prompt."""
        return ""

    async def decide(self, *args: Any, **kwargs: Any) -> Any:
        """Choose a legal in-game action using Hikari's decision path."""
        raise NotImplementedError


class PluginManager:
    def __init__(self, plugins_dir: Path, hooks: HookRegistry) -> None:
        self.plugins_dir = plugins_dir
        self.hooks = hooks
        self.plugins: dict[str, StudioPlugin] = {}
        self.load_errors: dict[str, str] = {}

    def discover_and_load(self, ctx: Any, saved_states: dict[str, dict] | None = None) -> None:
        saved_states = saved_states or {}
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        for py_file in sorted(self.plugins_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            self._load_file(py_file, ctx, saved_states)

    def _load_file(self, py_file: Path, ctx: Any, saved_states: dict[str, dict]) -> None:
        mod_name = f"hikari_studio_plugin_{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, py_file)
            if spec is None or spec.loader is None:
                return
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for attr in vars(mod).values():
                if (
                    isinstance(attr, type)
                    and issubclass(attr, StudioPlugin)
                    and attr is not StudioPlugin
                    and not attr.__dict__.get("is_abstract", False)
                ):
                    inst = attr()
                    st = saved_states.get(inst.id, {})
                    if "enabled" in st:
                        inst.enabled = bool(st["enabled"])
                    if isinstance(st.get("settings"), dict):
                        inst.settings.update(st["settings"])
                    inst.register(self.hooks, ctx)
                    self.hooks.set_plugin_enabled(inst.id, inst.enabled)
                    self.plugins[inst.id] = inst
        except Exception as exc:
            self.load_errors[py_file.name] = f"{exc.__class__.__name__}: {exc}"

    def set_enabled(self, plugin_id: str, enabled: bool) -> bool:
        p = self.plugins.get(plugin_id)
        if not p:
            return False
        p.enabled = bool(enabled)
        self.hooks.set_plugin_enabled(plugin_id, p.enabled)
        callback = getattr(p, "on_enabled_changed", None)
        if callback is not None:
            callback()
        return True

    def update_plugin_settings(self, plugin_id: str, patch: dict[str, Any]) -> bool:
        p = self.plugins.get(plugin_id)
        if not p:
            return False
        p.on_settings_changed(patch)
        return True

    def serialize_states(self) -> dict[str, dict]:
        return {
            pid: {"enabled": p.enabled, "settings": dict(p.persisted_settings())}
            for pid, p in self.plugins.items()
        }

    def list_metadata(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in self.plugins.values():
            entry: dict[str, Any] = {
                "id": p.id,
                "name": p.name,
                "version": p.version,
                "description": p.description,
                "enabled": p.enabled,
                "settings": dict(p.settings),
            }
            status_fn = getattr(p, "status", None)
            if callable(status_fn):
                st = status_fn()
                if isinstance(st, dict):
                    entry["status"] = st
                    if st.get("lastError"):
                        entry["lastError"] = str(st["lastError"])
            out.append(entry)
        return out
