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

## Narrator reactor

`modules/narrator_reactor.py` decides whether an event prompts Hikari, how urgently, and from which comedic angle.
It reads only contract keys: the `speak` lane, `urgency` (rank first, then legacy `priority`, for the single queue
slot; `medium`+ skips the cooldown; `critical` cuts off her own narration but never a viewer reply), triggers,
`bits` and `reset_bits`. Its Studio settings live in the `narrator` config section (`reactorEnabled`,
`bannedPhrases`, `repeatSimilarity`, `kindCooldownSec`) and show in the AI panel. With `reactorEnabled` off the
narrator prompts and checks lines as before; the contract lanes (`silent`, `urgency`) are still honoured.

## Event contract

See the docstring in `core/game_events.py`. Build events with `make_event(...)` or `speech_event(...)`
and pass them to `studio.enqueue_commentary(event)`.
