"""Auto-discovering Plugin Manager for Hikari Studio.
Drop any .py file defining a StudioPlugin subclass into plugins/ and it registers cleanly.
Supports live enable/disable, per-plugin configurable settings, and hook introspection.
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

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

    def __init__(self) -> None:
        super().__init__()
        self.studio: Any = None
        self.hooks: HookRegistry | None = None
        self._running: bool = False
        self._lifecycle_lock: asyncio.Lock | None = None
        self._lifecycle_tasks: set[asyncio.Task[Any]] = set()

    def _get_lifecycle_lock(self) -> asyncio.Lock:
        if self._lifecycle_lock is None:
            self._lifecycle_lock = asyncio.Lock()
        return self._lifecycle_lock

    def register(self, hooks: HookRegistry, ctx: Any) -> None:
        """Bind Studio lifecycle and prompt-context hooks, then invoke ``on_register``."""
        self.studio = ctx
        self.hooks = hooks
        self._running = False
        self._lifecycle_lock = None
        hooks.register(self.id, "on_studio_start", self._on_studio_start)
        hooks.register(self.id, "on_studio_stop", self._on_studio_stop)
        hooks.register(self.id, "on_prompt_context", self._on_prompt_context)
        self.on_register(hooks, ctx)

    def on_register(self, hooks: HookRegistry, ctx: Any) -> None:
        """Optional hook for subclasses to initialize state or bind extra hooks."""

    async def _on_studio_start(self, _ctx: Any = None, _data: Any = None) -> None:
        async with self._get_lifecycle_lock():
            if self.enabled and not self._running:
                await self.start()
                self._running = True

    async def _on_studio_stop(self, _ctx: Any = None, _data: Any = None) -> None:
        async with self._get_lifecycle_lock():
            if self._running:
                self._running = False
                await self.stop()

    def on_enabled_changed(self) -> None:
        """Start or stop live when toggled after ``on_studio_start`` has already fired."""
        if self.hooks is None or not self.hooks.studio_started:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        coro = self._on_studio_start() if self.enabled else self._on_studio_stop()
        task = loop.create_task(coro)
        self._lifecycle_tasks.add(task)
        task.add_done_callback(self._lifecycle_tasks.discard)

    async def _on_prompt_context(self, _ctx: Any = None, _data: Any = None) -> str:
        if not self.enabled:
            return ""
        result = self.describe()
        if asyncio.iscoroutine(result):
            result = await result
        return str(result or "")

    def emit_game_event(self, event: dict[str, Any], *, enqueue: bool = True) -> bool:
        """Broadcast a normalized game event to ``on_game_event`` hooks and, unless silent,
        enqueue it on ``studio.enqueue_commentary``. Returns True iff commentary enqueued it."""
        if self.hooks is not None:
            self.hooks.emit_sync("on_game_event", self.studio, event)
        if not enqueue or effective_speak(event) == "silent":
            return False
        enqueue_fn = getattr(self.studio, "enqueue_commentary", None)
        if not callable(enqueue_fn):
            return False
        return bool(enqueue_fn(event))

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
        return [
            {
                "id": p.id,
                "name": p.name,
                "version": p.version,
                "description": p.description,
                "enabled": p.enabled,
                "settings": dict(p.settings),
            }
            for p in self.plugins.values()
        ]
