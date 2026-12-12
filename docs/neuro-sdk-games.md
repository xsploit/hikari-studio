# Public Neuro SDK–Compatible Games & Mods

Research survey of public games and mods speaking the [VedalAI Neuro SDK](https://github.com/VedalAI/neuro-sdk) WebSocket protocol (`NEURO_SDK_WS_URL`, default `ws://localhost:8000`), evaluated for use with Hikari Studio's `neuro_sdk_bridge` plugin.

> **Scope & verification note:** Entries below were verified directly against public GitHub repositories, READMEs, release tags, and source trees in the `VedalAI` organization and community GitHub search results (as of December 2026). Where exact action identifiers were not enumerated exhaustively in a repo's README or source tree, they are explicitly marked **uncertain / check source**.

---

## Top 3 Recommendations for Hikari to Try First

Ranked for **easiest setup** (no C++/C# compiler toolchain required) and **best stream entertainment value**:

1. **Inscryption (`VedalAI/neuro-inscryption`)** — *Official VedalAI mod with pre-built release (`v1.2.0`).*
   - **Setup:** Download the latest release zip and extract into your Steam Inscryption folder; defaults to `ws://localhost:8000`.
   - **Why it shines on stream:** Turn-based roguelike card game with atmospheric stakes (sacrifices, lane placement, bosses, map paths, items). Built specifically as a flagship showcase for the Neuro SDK, actively updated through late 2026.
2. **Outer Wilds — NeuroPilot (`Hawkbat/NeuroPilot`)** — *Community mod with pre-built release (`v1.5.2`) via Outer Wilds Mod Manager.*
   - **Setup:** Install zip through Outer Wilds Mod Manager and set `NEURO_SDK_WS_URL=ws://localhost:8000`.
   - **Why it shines on stream:** Co-op dynamic where Hikari controls the ship's autopilot, headlights, hatch, scout camera, *and* chaotic buttons like eject/spin/crash while the human player explores. High-comedy stream moments even if the AI makes questionable piloting choices.
3. **Balatro (`its-luq/Neuro-Sama-Balatro`)** — *Community Lua mod for Steamodded (no build step).*
   - **Setup:** Install Steamodded, drop repo into `%appdata%\Balatro\Mods`, and keep `ws://localhost:8000` in `config.lua`.
   - **Why it shines on stream:** Universally readable turn-based poker roguelike with rich shop, joker, and hand-building decisions. *(Caveat: community-maintained; README notes manual input can cause crashes and continuing mid-run is unsupported.)*

*(Bonus zero-cost smoke test before buying/modding a Steam game: **`CoolCat467/Checkers-Neuro-Client`** — free Python GUI Checkers game installable via `uv pip install`, ideal for a 2-minute live verification of Hikari Studio's bridge.)*

---

## Catalog of Games & Mods

### Official `VedalAI` Repositories (Neuro SDK Protocol)

#### 1. Inscryption
- **Repo:** <https://github.com/VedalAI/neuro-inscryption> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **Yes** — public pre-built release (`v1.2.0`), actively maintained (pushed Nov 2026). Requires owning *Inscryption* (Unity/BepInEx).
- **Exposed actions:** Full turn-based automation flows across combat and map screens (drawing from main/squirrel deck, choosing sacrifices, placing cards on lanes, using targeted/untargeted items, trading, ringing the combat bell, map node navigation, and event/deck choices). *(Exact internal action names are registered dynamically per `AutomationFlow`; inspect `NeuroInscryption/Automation/Game/` if needed — exact strings not enumerated here.)*
- **Install notes:** Download latest zip from GitHub Releases and extract into the Inscryption install folder. Start Hikari Studio with `neuro_sdk_bridge` enabled on `127.0.0.1:8000` (or set `NEURO_SDK_WS_URL`).

#### 2. Slay the Spire 2
- **Repo:** <https://github.com/VedalAI/neuro-sts2> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **Yes (build from source)** — no pre-built GitHub Release tag yet as of survey; requires owning *Slay the Spire 2* and compiling the C# mod (`neuro-sts2.dll`).
- **Exposed actions:** Context-sensitive turn-based card/combat/map/reward actions plus inspection queries (`query_info` verified in `NeuroIntegration/Actions/QueryActions.cs`; full dynamic action set constructed via `ConstructedAction.cs` — exact list **uncertain / check source**).
- **Install notes:** Build from source, copy produced `neuro-sts2.dll` (and companion files per repo README) into the game's mod directory, and set `NEURO_SDK_WS_URL=ws://127.0.0.1:8000`. Supports co-op multiplayer launch flags (`--multiplayer-host`, `--multiplayer-join-any`).

#### 3. Pokémon Platinum (`NeuroPlaysPlatinum`)
- **Repo:** <https://github.com/VedalAI/neuro-pokemon-platinum> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **Yes** — no compiled binary needed; requires **BizHawk 2.9+**, **Node.js 18+**, and a user-supplied Pokémon Platinum (U) ROM. Human plays overworld navigation; AI controls battles.
- **Exposed actions:** Verified directly in `neuro_controller/ActionDefinitions.lua`:
  - `use_move`, `switch_pokemon`, `use_heal_item`, `use_pp_item`, `use_pp_single`, `use_pp_all`, `use_status_item`, `use_ball`, `run`.
- **Install notes:** Place the Lua scripts (`NeuroPlaysPlatinum.lua`, `NeuroPlatinum.lua`) and `neuro-bridge.js` in the ROM directory, run `npm install && node neuro-bridge.js` (connects to `localhost:8000` by default), then load `NeuroPlaysPlatinum.lua` in BizHawk's Lua Console.

#### 4. Hollow Knight
- **Repo:** <https://github.com/VedalAI/neuro-hollow-knight> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **Yes (build from source)** — no pre-built release tag; requires owning *Hollow Knight*, **BepInEx 5**, and **.NET 8 SDK** to compile the F# mod (`HollowNeuro.fsproj`).
- **Exposed actions:** High-level navigation/gameplay actions registered from the F# plugin (`NeuroFSharp.fs` — exact action names **uncertain / check source**; real-time platforming/combat requires careful tuning per `neuro-sdk` README APM guidance).
- **Install notes:** Install BepInEx 5 into Hollow Knight, copy required game DLLs for building per repo README, compile with .NET 8 SDK, place output DLL into `BepInEx/plugins/`, set `NEURO_SDK_WS_URL=ws://localhost:8000`.

#### 5. Cyberpunk 2077
- **Repo:** <https://github.com/VedalAI/neuro-cyberpunk> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **Yes** — has pre-built releases (`v0.0.13`), or build from source on Windows x64 with RED4ext + VS 2022 + `xmake`. Requires owning *Cyberpunk 2077*.
- **Exposed actions:** RED4ext bindings exposing Neuro-sama interactions inside Cyberpunk 2077 (`NeuroSystem.cpp` / `NativeResponses.cpp` — exact registered action names **uncertain / check source**; heavy game footprint and RED4ext modding prerequisites).
- **Install notes:** Install RED4ext for Cyberpunk 2077, install packaged `NeuroInteractions.dll` release (or build with `xmake && xmake package` using `CP2077_PATH`), set `NEURO_SDK_WS_URL=ws://localhost:8000`.

#### 6. Buckshot Roulette *(Reference Source Only)*
- **Repo:** <https://github.com/VedalAI/neuro-buckshotroulette-reference> (listed in `VedalAI/neuro-sdk` README)
- **Playable by non-Vedal users?** **No (directly)** — README explicitly notes this is a reference repository without base-game scripts or binary patches (to avoid distributing copyrighted game assets). A developer would need to manually patch their own Godot export of *Buckshot Roulette*.
- **Exposed actions:** Turn-based shotgun/item/target decisions (Godot Neuro SDK `addons/neuro-sdk/` integration).
- **Install notes:** Reference code only; not a drop-in installable mod.

#### 7. Liar's Bar *(Deprecated / Broken)*
- **Repo:** <https://github.com/VedalAI/neuro-liarsbar>
- **Playable by non-Vedal users?** **No** — README explicitly warns the mod is deprecated and unusable after *Liar's Bar* migrated from Unity Mono to IL2CPP, and targets an outdated version of the Neuro SDK.
- **Exposed actions:** N/A (deprecated).
- **Install notes:** Do not install; kept by VedalAI only for archival reference.

---

### Community Neuro SDK Games & Mods

#### 8. Outer Wilds — NeuroPilot
- **Repo:** <https://github.com/Hawkbat/NeuroPilot>
- **Playable by non-Vedal users?** **Yes** — public pre-built releases (`v1.5.2`) for Outer Wilds Mod Manager. Requires owning *Outer Wilds*.
- **Exposed actions:** Verified from `NeuroPilot/Actions/*.cs` in repo:
  - Navigation & flight: `TakeOff`, `Travel`, `Land`, `Evade`, `Orient`, `AbortAutoPilot`, `GetDestinationLocations`, `Spin`, `Crash`, `Eject`.
  - Ship & scout controls: `ControlShipHatch`, `ControlShipHeadlights`, `LaunchScout`, `RetrieveScout`, `TakeScoutPhoto`, `TurnScoutCamera`, `SpinScout`, `SetScoutColor`.
  - Status & toggles: `ShipStatus`, `PlayerStatus`, `Status`, `IncreasedFrightsMode`.
  *(Exact snake_case wire names should be confirmed on connect; class names above come directly from `NeuroPilot/Actions/`.)*
- **Install notes:** Install Outer Wilds Mod Manager, choose `... -> Install From -> Zip File` with the downloaded release zip, set `NEURO_SDK_WS_URL=ws://localhost:8000` (or configure in-game and restart), launch via Mod Manager.

#### 9. Balatro (`Neuro-Sama-Balatro`)
- **Repo:** <https://github.com/its-luq/Neuro-Sama-Balatro>
- **Playable by non-Vedal users?** **Yes** — installable Steamodded Lua mod (no compilation). Requires owning *Balatro*.
- **Exposed actions:** Verified from `custom-actions/` in repo:
  - Run setup: `select_deck`, `select_stake`, `deck_type`.
  - Blinds & hands: `play_blind`, `skip_blind`, `reroll_blind`, `use_hand_cards`, `use_consumables`, `joker_interaction`, `get_poker_hand_info`, `modifier_information`.
  - Shop & packs: `buy_shop_card`, `buy_shop_booster`, `buy_shop_voucher`, `reroll_shop`, `exit_shop`, `pick_pack_card`, `pick_hand_pack_cards`, `skip_pack`.
  *(Exact wire action names map closely to file names in `custom-actions/`; check files if debugging.)*
- **Install notes:** Install [Steamodded](https://github.com/Steamodded/smods) (README tested with `1.0.0-beta-0711a`), clone/extract repo into `%appdata%\Balatro\Mods`, verify `ws://localhost:8000` in `config.lua`.

#### 10. Library of Ruina (`Neuro-Library-of-Ruina-integration`)
- **Repo:** <https://github.com/creperkiler2101/Neuro-Library-of-Ruina-integration>
- **Playable by non-Vedal users?** **Partially / WIP (build or manual BepInEx install)** — no release tags verified; early community WIP mod covering battle only (human handles menus, deck building, and invitations).
- **Exposed actions:** Per README: play cards, play EGO cards, select abnormality pages, select EGO cards, remove played card, end turn *(exact wire action names **uncertain / check source**)*.
- **Install notes:** BepInEx mod for *Library of Ruina* (.NET Framework 4.7.2, includes `NeuroSdk.dll`); consult repo source for build/install steps.

#### 11. Checkers (`Checkers-Neuro-Client`)
- **Repo:** <https://github.com/CoolCat467/Checkers-Neuro-Client> (paired with <https://github.com/CoolCat467/Checkers>)
- **Playable by non-Vedal users?** **Yes** — free, open-source Python Checkers GUI + Neuro API client using `CoolCat467/Neuro-API`.
- **Exposed actions:** Checkers board move selection actions *(exact wire action names **uncertain / check source**)*.
- **Install notes:** `uv pip install git+https://github.com/CoolCat467/Checkers-Neuro-Client.git`, launch `checkers_game` (Host Game), then run `checkers_neuro_client` pointed at Hikari Studio (`ws://localhost:8000`).

---

### Notable Non-Neuro-SDK `VedalAI` Repos (Not Directly Compatible)

Mentioned to prevent confusion when browsing `github.com/VedalAI`:
- **`VedalAI/neuro-millionaire`** (*Who Wants To Be A Millionaire?*): Uses an older **custom** WebSocket schema (`Command: "client"`, `Command: "launched"`), *not* the standard Neuro SDK protocol.
- **`VedalAI/neuro-amongus`** (*Among Us*): Pre-SDK gRPC/protobuf plugin, *not* the Neuro SDK WebSocket protocol.
- **`VedalAI/swarm-control`** (*Subnautica: Swarm Control*): Public repo without a Neuro SDK integration README; integration status **uncertain**.
- **Community MCP/non-SDK mods** (e.g., `Gennadiyev/STS2MCP`, Balatro MCP, `JimenezLi/Neuro21-Minecraft-Mod`): Use MCP/HTTP or custom protocols rather than the Neuro SDK WebSocket spec, so they do not connect directly to `neuro_sdk_bridge`.

---

## Sources

1. Official Neuro SDK repository & README (Example Projects & Community lists): <https://github.com/VedalAI/neuro-sdk>
2. Official Neuro API Specification (`API/SPECIFICATION.md`) & Proposals (`API/PROPOSALS.md`): <https://github.com/VedalAI/neuro-sdk/tree/main/API>
3. VedalAI public GitHub organization repositories: <https://github.com/VedalAI>
   - <https://github.com/VedalAI/neuro-inscryption>
   - <https://github.com/VedalAI/neuro-sts2>
   - <https://github.com/VedalAI/neuro-pokemon-platinum>
   - <https://github.com/VedalAI/neuro-hollow-knight>
   - <https://github.com/VedalAI/neuro-cyberpunk>
   - <https://github.com/VedalAI/neuro-buckshotroulette-reference>
   - <https://github.com/VedalAI/neuro-liarsbar>
4. Community Neuro SDK game integrations found via GitHub & web search:
   - <https://github.com/Hawkbat/NeuroPilot>
   - <https://github.com/its-luq/Neuro-Sama-Balatro>
   - <https://github.com/creperkiler2101/Neuro-Library-of-Ruina-integration>
   - <https://github.com/CoolCat467/Checkers-Neuro-Client>
