# Hikari Studio stream operator tools (optional)

Tools for running Hikari in a local ET: Legacy match and capturing it with OBS on a schedule. You only need
them to run a game session. Hikari Studio itself doesn't depend on them.

| File | Role |
| --- | --- |
| `stream_scheduler.py` | Runs one OBS session: sets up the scene, starts output inside the time window, switches to a fallback scene while the game is down, and stops only output it started. |
| `game_watchdog.py` | Runs a loopback-only ET: Legacy server with Omni-Bot bots and Hikari, plus a spectator window for OBS. Writes the `game-ready.json` heartbeat. |
| `match_telemetry.lua` | Server Lua module that prints `HIKARI_EVENT` lines (map state, Hikari's position, spectator follow, round result). The watchdog installs it. |
| `omnibot/install_omnibot_adapters.py` | Puts Hikari's own Omni-Bot scripts into **your** Omni-Bot install. |
| `examples/*.example.json` | Starting configs. Copy them to a private folder and edit them there. |

## Safety model

- **Recording is the default.** `run`, `register` and `preflight` record locally unless you pass `--live`.
- **A real broadcast needs all of these:** the `--live` flag; `expected_service` set in the config; for Twitch,
  `expected_twitch_broadcaster_id` set to your numeric channel ID; OBS WebSocket turned on with
  authentication; and an OBS stream key that belongs to that channel. The scheduler checks the key in memory
  and refuses to start if the key belongs to another channel. Neither the key nor the WebSocket password is
  logged.
- The scheduler never adopts or stops a stream or recording that someone started by hand. It never changes
  the scene during a manual session.
- The game server binds to `127.0.0.1` with a random RCON password for each session.
- No credentials are stored here. The OBS WebSocket password is read at runtime from OBS's own
  `%APPDATA%\obs-studio\plugin_config\obs-websocket\config.json`. You can point `obs_config` at a different
  file.

## Prerequisites

Install these yourself. Nothing from the vendors is included here.

1. **Windows 10/11**, signed in. Scheduled runs use an interactive Task Scheduler task.
2. **Python 3.11+** with the repo requirements: `py -3.13 -m pip install -r requirements.txt`. The scheduler
   only needs `websockets`. The watchdog and installer use only the standard library.
3. **OBS Studio 28 or later** (tested on 33.0.3). Turn on its built-in WebSocket server (Tools → WebSocket
   Server Settings → Enable, with authentication). Create a profile, a scene collection, a live scene, an
   optional fallback scene, and the sources named in your config. For example, a Window Capture of the
   `HikariObserver` ET client named `ET Legacy - Game`, and a Browser Source named `Hikari - Avatar` that points
   at `http://127.0.0.1:8800/obs?voice=1`. Enable **Control audio via OBS** for that source and include it
   in the output mix for Hikari’s Twitch replies and commentary. Capture the game’s audio separately if
   you want private desktop audio outside that mix.
4. **ET: Legacy 2.83.x** (tested on 2.83.1), installed with the stock `etmain` paks. The default folder is
   `%ProgramFiles%\ETLegacy`. You can override it with `--et-install` or `ETLEGACY_PATH`. The rotation
   `goldrush → oasis → battery → radar → fueldump → railgun` only plays maps whose BSP is installed and whose
   Omni-Bot nav exists, and Gold Rush is required.
5. **Omni-Bot for ET** (64-bit `omnibot_et_x64.dll` build), unpacked in a folder you choose. It must include
   `et/nav/<map>.way` and `.gm` for the rotation maps. Then install Hikari's adapters:

   ```powershell
   py -3.13 scripts\streaming\omnibot\install_omnibot_adapters.py --omnibot-path C:\Games\omni-bot --check
   py -3.13 scripts\streaming\omnibot\install_omnibot_adapters.py --omnibot-path C:\Games\omni-bot
   ```

   This copies the project's own scripts (`hikari_game_plugin.gm`, `hikari_map_objectives.gm`,
   `hikari_capability_probe.gm`, `goals/goal_hikari_detour.gm`). It also makes small anchored edits to your
   stock files:
   - one `ExecScript("hikari_game_plugin.gm")` line in `et_autoexec.gm`
   - `hikari_bot.gm`, generated from your `def_bot.gm` with Hikari's skill lines
   - a Hikari-only artillery dodge in `goals/goal_watchforprojectile.gm`

   Every anchor must match exactly once, or nothing is written. Each edited stock file is backed up once as
   `*.hikari-backup`. `--uninstall` restores the backups and removes the Hikari files.

## Configure

Copy `examples/stream-config.example.json` to a private folder, for example
`%LOCALAPPDATA%\HikariStudio\stream\stream-config.json`. Logs, run journals, the heartbeat and the game homes
are all written next to the config, so keep it out of the repo.

| Key | Meaning |
| --- | --- |
| `profile`, `collection`, `scene` | OBS profile, scene collection and live scene (required) |
| `required_sources` | Sources that must be enabled in the live scene (required) |
| `ready_file` | Heartbeat file name. The watchdog writes `game-ready.json` in its working folder (required) |
| `fallback_scene` | Optional scene shown while the game or avatar has been down for `fallback_grace_seconds` (default 4) |
| `avatar_source`, `avatar_url` | Optional Browser Source and its loopback `http://127.0.0.1:<port>/obs?voice=1` URL |
| `studio_directory` | Optional. Start Hikari Studio (`server.py`) from here if its port is free. `{repo}` = this checkout |
| `watchdog` | Optional argv for the game watchdog. `{python}`, `{scripts}` and `{repo}` are expanded |
| `game_port`, `game_log` | Optional game port (default 27968) and telemetry log path. The built-in watchdog writes `match-server/legacy/etconsole.log` next to the config |
| `start` | ISO-8601 start time with an explicit offset, e.g. `2027-01-09T18:00:00-07:00` |
| `duration_seconds`, `prepare_seconds`, `startup_grace_seconds`, `ready_max_seconds` | Timing (defaults 21600 / 120 / 120 / 15) |
| `give_up_seconds` | Unattended streams: if the game, Studio, or her voice (Studio's `/api/health`: she keeps trying to speak and nothing airs) stays down this long while the scheduler owns the output, the stream is ended early (default 300; 0 = never). The reason is saved in the run journal (`gave_up`) and `scheduler-alert.json` |
| `notify_webhook` | Optional Discord webhook URL (`https://discord.com/api/webhooks/...`) that gets a message when a stream is ended early. Nothing is sent when it is missing |
| `expected_service`, `expected_twitch_broadcaster_id` | Required for `--live` (see Safety model) |
| `obs_exe`, `obs_config`, `launch_obs`, `task_name` | Optional overrides (OBS path, WebSocket config file, auto-launch OBS, task name prefix) |

Set the Omni-Bot folder in the `watchdog` argv, or set `HIKARI_OMNIBOT_PATH` and leave out `--omnibot-path`.
In Studio, enable **ET: Legacy Game** under **Settings → Advanced** and configure Twitch in **Settings → Voice**.
Choose **Spoken reply model → Local** there if you run a Basalt server. Gameplay can use Perplexity Decider
independently. Keep AI Gateway configured for public chat review and commentary, even when Basalt writes the
replies. The scheduler passes the game log and port to any Studio it starts. To reuse an already-running Studio,
start it with `HIKARI_GAME_LOG` and, when using a custom game port, `HIKARI_GAME_PORT` set.

Enable **Twitch operator commands** under **Settings → Voice → Twitch Chat**. Twitch identifies the broadcaster
automatically. Add trusted Twitch usernames in **Additional operators** if needed.

| Chat command | Effect |
| --- | --- |
| `!hikari status` | Log the current narrator and reply modes in Studio. |
| `!hikari narrator on\|off\|auto\|status` | Set commentary for this session. `on` bypasses the viewer cutoff while OBS is live. |
| `!hikari replies on\|off\|status` | Enable or pause Twitch replies for this session. |

Command feedback stays in Studio. A restart restores the saved defaults.

## Run

```powershell
$cfg = "$env:LOCALAPPDATA\HikariStudio\stream\stream-config.json"
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg check              # offline config check
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg check --live       # offline check for a broadcast
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg preflight --prepare
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg run                # local recording window
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg register           # scheduled local recording
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg register --live    # scheduled real broadcast
py -3.13 scripts\streaming\stream_scheduler.py --config $cfg stop [--live]      # cancel / stop that session
```

For a short rehearsal, copy `examples/rehearsal.example.json`, set `start` to a few minutes from now, and use
`run`. To try the game on its own without OBS, run:

```powershell
py -3.13 scripts\streaming\game_watchdog.py --omnibot-path C:\Games\omni-bot --state-dir $env:TEMP\hikari-game --no-observer --seconds 120
```

## Offline checks

```powershell
py -3.13 tests\test_stream_scheduler.py
py -3.13 tests\test_streaming_tools.py
```

These checks use a mock OBS, synthetic pk3/nav files and synthetic Omni-Bot stub files. They never start OBS,
the game or Studio, and they make no network calls.
