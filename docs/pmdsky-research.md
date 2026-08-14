# PMD Explorers of Sky — Research Notes

Research briefs for the pmd-agent project (melonDS libretro core, framebuffer capture,
controller injection, planned RAM instrumentation via libretro memory maps). Verified US
ROM in hand.

**Key asset:** `UsernameFodder/pmdsky-debug` — machine-readable YAML symbol tables + C
headers with exact memory layouts, per-region (EU/NA/JP) runtime RAM addresses. It
explicitly documents the live-memory use case ("if you are watching live memory while
the game is running, you can use the symbol tables to find where a particular piece of
data is in RAM"). A Python wrapper exists: `SkyTemple/pmdsky-debug-py`.
`pmdsky-debug` is more completely symboled than the WIP `pret/pmd-sky` src/, and the
two share naming conventions.

> All addresses below are **NA (US) runtime RAM addresses** — matches our ROM.
> Fixed-point belly format: `{s16 integer part, s16 thousandths}`.

---

## 1. Optimization targets (reward/optimization signals)

### 1a. Stairs interaction screen

- **(a) Mechanics:** Stairs are **not** gated on defeating enemies — they spawn at floor
  generation (`GetStairsSpawnPosition`). Four variants: normal stairs, warp zone (fixed
  floors), rescue point, and **hidden stairs** (`hidden_stairs_pos` = (-1,-1) when none;
  never on final floor). Stepping on the tile auto-triggers `InitStairsMenu` → a **modal
  menu** (`StairsMenu` blocks until closed; `StairsMenuLoop` runs per-frame). Four 4-item
  menu variants: `STAIRS_MENU_ITEMS_NORMAL/WARP_ZONE/RESCUE_POINT/HIDDEN_STAIRS`
  (NA 0x2389E70–0x2389ED0; items are `{string_id, result_value}`).
- **(b) Signal:** RAM — `DUNGEON_PTR` @ **0x2353538** → `dungeon.gen_info` @ +0x40C4 →
  `dungeon_generation_info.stairs_pos` @ **+0x8C20** (hidden @ +0x8C24). Visual — stairs
  tile on top screen; modal popup with per-type subheading (`StairsSubheadingCallback`)
  on the bottom screen.
- **(c) Detection:** Poll `stairs_pos` vs leader position each frame; when they coincide,
  a menu will open (confirm via bottom-screen framebuffer change or a new window slot in
  `WINDOW_LIST` @ **0x22A88DC**).

### 1b. New dialogue

- **(a) Mechanics:** Story/cutscene dialogue uses the arm9 window system: text box on the
  **bottom screen**, **portrait** drawn from `kaomado.kao` via `portrait_params`
  (emotion/layout/flip), and the **speaker's name is inserted into the text via a string
  preprocessor** — `preprocessor_args.speaker_id` @ **0x4C** ("optional argument used to
  insert the name of a Pokémon when they're talking through a window; requires its
  respective flag"). A-button advances; next-page indicator (arrow/triangle) bottom-right;
  some cutscene messages auto-advance (per-message flag — exact flag not documented).
- **(b) Signal:** RAM — `MESSAGE_LOG_INFO` @ **0x23537CC** (runtime struct for the dungeon
  message popup; paired with `LogMessageByIdWithPopup*` +
  `SetMessageLogPreprocessorArgsSpeakerId`). Text box API: `CreateTextBox` /
  `IsTextBoxActive` (arm9, NA 0x202FB9C) and `WINDOW_LIST` @ 0x22A88DC. Visual — textbox
  region of bottom screen; speaker name tag + portrait left of the box.
- **(c) Detection:** For dialogue *start*, watch `WINDOW_LIST` for a new active textbox
  window (or framebuffer diff of the textbox rect on the bottom screen). For *speaker
  identity*, best path is RAM: the prepared `preprocessor_args.speaker_id` (set right
  before the message is shown); mapping id→name requires the MESSAGE string table (not
  resolved here — **unknown**). Fallback: crop and template-match the name/portrait region.

### 1c. Hunger / Belly

- **(a) Mechanics:** Belly drops **0.1 per turn** (`BELLY_LOST_PER_TURN` @ **0x2310A70**,
  raw 0x199A ≈ 0.1 binary-fixed), applied in the end-of-turn effects function @
  0x230FC24 — i.e. ~1 belly per 10 actions (any action, incl. movement). Extra drain
  inside walls (`BELLY_DRAIN_IN_WALLS` @ 0x2352768). At **0**: leader → `famished` flag
  (pokemon_info @ **0x150**, "set if is_team_leader and belly is empty") → **Starving:
  −1 HP per action** until faint; non-leaders become immobile. Belly-0 warning messages
  via `dungeon.leader_hunger_message_tracker` @ **0x799** (counts 0–9; unique messages at
  1,2,3). **No HUD belly meter** — belly only visible in the dungeon menu status window
  (`DrawDungeonMenuStatusWindow`). Food: Apple **+50** (+max belly if full), Big Apple
  **+100**, Gummies 18×18 restore table (`GUMMI_BELLY_RESTORE_TABLE` @ 0x20A2538),
  Hunger Seed **+10** (decomp: "Restores 10 hunger"; also IQ boost for Bonsly).
- **(b) Signal:** RAM — leader `pokemon_info.belly` @ **0x146**, `belly_thousandths` @
  0x148, `max_belly` @ 0x14A (struct in `dungeon_mode.h`). Visual — only the hunger
  messages (bottom-screen popup).
- **(c) Detection:** Read belly via leader entity → pokemon_info (+0x146); the agent can
  track depletion rate and act *before* the game's message-only warnings (game only warns
  at 0 — pre-0 thresholds are **unknown**/not documented). Reward on avoiding famished;
  detect food use via belly jump + `LogMessage` popup.

**Unknowns:** exact stairs-menu option labels (string IDs unresolved); any pre-0 hunger
warning thresholds; speaker-id→name mapping (needs MESSAGE folder); precise
portrait/name pixel layout.

---

## 2. pmd-sky decomp as a ROM-build path (future track)

**Status note:** The decomp is WIP ("volatile state") but the ROM is **fully buildable and
byte-for-byte identical to retail** for US/EU/JP. Non-decompiled code still assembles from
`asm/*.inc` files, so `make` always produces a complete working ROM; `*-nonmatching`
targets exist with `COMPARE=0`.

### Toolchain & self-containment
- **Compiler/SDK:** Metrowerks MWCC `2.0/sp2p2` (`mwccarm.exe`) + NitroSDK `4.2`
  (`makelcf.exe`, LCF/response templates). Both fetched automatically by
  `make install_toolchain` (needs `wget`+`p7zip`) **from pret's own `workflows` branch** —
  you never extract assets from the retail ROM.
- **Linux deps:** `make`, `git`, build-essential, `binutils-arm-none-eabi`, `wine`,
  `python3`, `libpng-dev`, `pkg-config`, `libpugixml-dev`. A Nix flake (`flake.nix`)
  provides the same set.
- **No donor ROM required** — self-contained from repo sources + downloaded toolchain.
  Correctness is checked against committed `rom.sha1` files, not a baserom.
- **Devcontainer:** yes (`.devcontainer/`). `ubuntu:22.04` **x86_64**, with gcc‑10
  multilib, binutils-arm-none-eabi, p7zip, libpng-dev, libpugixml-dev, **WineHQ stable**
  and `xvfb` (runs `xvfb-run wineboot`). ⚠️ x86_64-only — will *not* run natively under
  Apple‑Silicon Docker without emulation.

### Wine on Apple Silicon
macOS is supported on ARM64 *only with Rosetta 2 installed* plus **`wine-crossover`**
(`brew tap gcenx/wine`), which bundles `wine32on64` (WoW64) to run the 32‑bit x86
`mwccarm.exe`. Works in practice across pret projects but is the fiddly, slower path.

### x86_64 Debian box (yuckbox) — strictly better
Debian x86_64 matches CI exactly: native **WineHQ stable** (32‑bit Windows runs directly,
no Rosetta/crossover). Minimal setup = INSTALL.md Linux path: `apt install` the 8 deps,
`make install_toolchain`, `make` (US) / `make eu` / `make jp`. Headless: `xvfb-run
wineboot` once (as the devcontainer does) or `WINEDLLOVERRIDES="mscoree=d;mshtml=d"`.

### CI build time
The `build.yml` workflow has **no timeout** and builds US→EU→JP sequentially at
`make -j`. Recent runs on `ubuntu-22.04`: **~10–18 min** full workflow (typical
~10–12). Only 2 open issues, none about toolchain/build failures.

### Symbol artifacts for RAM instrumentation — YES
Builds emit `.nef`, **`.elf`** (via `NTRMERGE`) and **`.xMAP`** (Mwerks linker map), all
symbol-bearing. CI copies `build/pmdsky.*/*.xMAP` into a committed **`xmap` branch** per
push, and `.github/calcrom` parses both ELF and Mwerks xMAP. These symbol maps are
directly usable for address/symbol resolution during RAM instrumentation. (The
`pmdsky-debug` symbol tables above are the complementary, richer resource.)

**Bottom line:** Solid future path — self-contained, no donor ROM, byte-identical output,
and a ready-made x86_64 devcontainer/CI recipe reproducible natively on the always-on
x86_64 Debian box. Apple‑Silicon Mac is feasible but the highest-friction host.

---

## Sources

- pmdsky-debug: https://github.com/UsernameFodder/pmdsky-debug
- pmdsky-debug-py (Python symbols): https://github.com/SkyTemple/pmdsky-debug-py
- pret/pmd-sky: https://github.com/pret/pmd-sky (INSTALL.md, README.md, .github/workflows/build.yml)
- Mystery Dungeon Wiki: https://mysterydungeonwiki.com/wiki/Explorers_of_Sky:Apple
- IGN EoS basics: https://www.ign.com/wikis/pokemon-mystery-dungeon-explorers-of-sky/Basics_part_2
