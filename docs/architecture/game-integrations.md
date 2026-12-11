# Game integrations and the narrator

Hikari Studio is a VTuber product, and games are one kind of input to it. This page sets out where
game code belongs, so each new game reuses the same pieces instead of bolting on its own path.

## Layers

| Layer | Lives in | Knows about games? |
|---|---|---|
| Event contract | `core/game_events.py` | No. It defines `speak`, `urgency`, triggers, speech events and bits. |
| Narrator | `server.py` commentary queue, with decision logic in `modules/narrator_reactor.py` | No. It reads only the generic keys from the contract. |
| Generic game helpers | `modules/` (for example a combat tally tracker) | No. They take normalized inputs: killer, victim, cause, team. |
| Game integration | A `StudioPlugin` in `plugins/` (`etlegacy_game.py`, a Neuro SDK bridge, ...) | Yes. It turns raw game data into contract events. |
| Game-specific helpers | `modules/et_*.py`, `scripts/streaming/` (Lua, Omni-Bot) | Yes, for one game only. |

## Rules

1. **Integrations are plugins.** They come from the plugin manager and keep their settings in plugin settings, so those settings persist and show up in the plugins panel. They are disabled by default. A game should never need edits to `server.py`.
2. **Game vocabulary stops at the integration.** Engine codes, slot numbers, coordinates and map internals are turned into plain-language facts before an event leaves the plugin. Core code and the narrator never branch on a game's name or its event kinds.
3. **Info, not direction.** Events carry facts (`cause`, `killer`, `trigger`, `bits`) and lanes (`speak`, `urgency`). Hikari's own model chooses the words. Nothing scripts her lines.
4. **Narrator behaviour is a Studio feature.** Its settings live in core config, not in a game plugin, and apply to every game.
5. **Every new key is optional.** Events without the new keys behave exactly as before (`speak` defaults to `maybe`, `urgency` defaults to `low`).
6. **No new heavy dependencies.** Use what `requirements.txt` already has. Any optional extra must fall back cleanly when it isn't installed.

## Event contract

See the docstring in `core/game_events.py`. Build events with `make_event(...)` or `speech_event(...)`
and pass them to `studio.enqueue_commentary(event)` (or `GameIntegrationPlugin.emit_game_event(event)`).

## Core extension points

To keep game integrations first-class without duplicating boilerplate or modifying `server.py`, core
provides three small, game-agnostic extension points:

- **`on_game_event` hook (`core/events.py`)**: synchronous notification hook `(ctx, event)` fired whenever
  a game integration publishes a normalized `core.game_events` dict (including `speak == "silent"` events
  that are not enqueued for speech). Other plugins can observe game moments without coupling to a specific game.
- **`HookRegistry.studio_started` (`core/events.py`)**: read-only lifecycle flag set between `on_studio_start`
  and `on_studio_stop`, so `default_enabled = False` integrations enabled live at runtime know Studio is
  already running without starting prematurely during discovery.
- **`GameIntegrationPlugin` (`core/plugins.py`)**: abstract `StudioPlugin` base class (`is_abstract = True`,
  skipped by auto-discovery) with `default_enabled = False`, automatic `on_studio_start` / `on_studio_stop`
  (with `run_when_disabled=True` so shutdown awaits cleanup even if the plugin was disabled just before Studio
  stopped) / `on_prompt_context` wiring, lock-reconciled live toggle and `needs_restart()` handling with
  task-error observation, `status()` surfaced via `PluginManager.list_metadata()`, `emit_game_event(..., ttl_sec=...)`
  (which stamps a default monotonic `expires_at` deadline when none is provided so Studio's commentary drain
  accepts the event), and uniform `start()`, `stop()`, `describe()`, and `decide(...)` extension points.
