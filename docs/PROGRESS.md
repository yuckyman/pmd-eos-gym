# PMD-Agent — Progress & Status

**Goal:** an RL agent that plays Pokémon Mystery Dungeon: Explorers of Sky (US),
trained to run on budget hardware (~$30–50, Raspberry Pi class): no GPU, no
pixel-CNN-heavy pipelines. **Methodology-first:** go broad and shallow until the
right approach is proven, then deepen.

**Commands and workflows:** see [README.md](../README.md).

---

## 1. Stack (verified working)

```
macOS/M4 -- Docker (ubuntu:24.04, native arm64) --------------------------+
   ...or native macOS for the dev/watch path ------------------------------+
                                                                            |
   melonDS DS 1.2.0 libretro core (roms/pmdsky.us.nds, sha1 verified)      |
   libretro.py 0.8.2  ->  src/emulator/{core,input,memory}.py               |
   +------------------------------------------------------------------------+
```

| Layer | Role |
|-------|------|
| `src/emulator/` | `Emulator` session, framebuffer, `GamepadDriver`, `MemoryReader`. |
| `src/environment/` | `game_state.py` (RAM dungeon state), `pmd.py` (pixel env, milestones). |
| `src/rl/` | `dungeon_env.py` base, task envs, `render.py` (RGB stream), trainers. |
| `src/agents/` | `FrontierExplorer`, `skills.py` context selector, baselines. |
| `dev/` | `pmd_watch.py`, `play.py`, `kitty.py`, `herdr_graphics.py`, battery helpers. |

**Entrypoints:** `run_train`, `run_maze`, `run_explore`, `probe`, `verify_state`,
`dev/play.py`, `dev/pmd_watch.py`. Legacy `run_combat` / `run_loot` / `run_rl`
delegate to `run_train`.

**Session model:** no auto-boot on startup. RL, probe, and verify load
`tests/scr/*.state` or call `boot:N`. Full play from intro uses battery
`roms/saves/pmdsky.us.srm` via `dev/play.py --battery` or `probe boot:1800`.

---

## 2. Milestones

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Load ROM, receive framebuffer, save PNG (artificial retina) | ✅ |
| 2 | Inject controller input → observe changed frame | ✅ |
| 3 | Savestates exact (round-trip diff 0.0) + pixel-exact determinism | ✅ |
| 4 | `PMDSkyEnv` (reset/step/render/save/load, dual-screen obs) 15/15 tests | ✅ |
| 5 | RandomAgent — sensorimotor loop proven (~250 emu-fps, 4× realtime) | ✅ |
| 6 | RAM reader + dungeon entry (scripted the full intro route) | ✅ |
| 7 | Reach-stairs tabular Q on one floor: **100% reach, ~13 steps avg** (random 22%) | ✅ |
| 8 | Attack/move system (X×4 macro, moves+PP) | ✅ |
| 9 | Fog-of-war maze generalization (`run_maze`, linear Q, floor 2 eval) | 🎯 ongoing |
| 10 | **Combat micro-task** (env + `run_train --task combat`) | ✅ |
| 11 | **Loot micro-task** (adjacent POKÉ pickup) | ✅ |
| 12 | **Canonical `DungeonEnv` + unified `run_train`** | ✅ |
| 13 | **Watch path: raw RGB stream** (Ghostty default; PNG `live_frame` removed) | ✅ |
| 14 | **Frontier explore + BFS** (`run_explore`, learned frontier) | ✅ |
| 15 | **Destiny Tower** (`play_1786981745.state`, dungeon 104) F1→F2 | ✅ proven |
| 16 | **Online combat Q during explore** + surround/heal/endless modes | 🎯 ongoing |

---

## 3. Verified RAM addresses (NA/US) — from pmdsky-debug

- `DUNGEON_PTR` @ `0x2353538` (null outside dungeons)
- leader entity = `DUNGEON_PTR+0xC4` (current_active_entity; null ~10f after
  each action — settle before reading)
- `entity.info` @ `entity+0xB4` → monster struct:
  - `hp` +0x10, `belly` +0x146, `max_belly` +0x14A, `famished` +0x150,
    `moves[4]` +0x124 (id+PP)
- `tile_ptrs[32][56]` @ `DUNGEON_PTR+0xD2E4` → floor grid:
  - terrain 0=wall/1=floor/2=water-lava/3=chasm (2 bits), `f_stairs` bit 9
  - visibility @ +0x2: bit0 revealed, bit1 visited (fog-of-war!)
  - room @ +0x7
- entity table @ `DUNGEON_PTR+0x12B28`: `item_ptrs[64]` (+0xA0; **stale after
  pickup**), `trap_ptrs[64]` (+0x1A0), `active_monster_ptrs[20]` (+0x50)
- live floor item = `tile.object` @ tile+0x10, `entity.type == 3` (ITEM)
- `MONEY_CARRIED` @ `0x22A4BB8`; `BAG_ITEMS` @ `0x22A3824` (50 × 6B, f_exists bit0)
- stairs target ~ `gen_info` (+0x40C4) `stairs_pos` (+0x8C20)
- `leader_hunger_message_tracker` @ +0x799 (warnings at belly 19/9/0)
- Destiny Tower: dungeon id @ `DUNGEON_PTR+0x748` (=104), floor @ +0x749,
  total floors @ +0x2CAF4 (=100)

---

## 4. RL results

### 4a. Tabular Q, fixed floor (`exp_0300` / floor 1)

- Converges by ~ep 20; final reach 100%, avg_steps 13 (random 22%).
- **Overfit**: memorizes the path to fixed stair tile (19,7) — action dist
  LEFT-heavy. Does not generalize to new floors (see maze experiment).

`--task stairs` is the **legacy combined wanderer** — do not extend. Prefer
`run_explore` (heuristic) + `run_maze` (fog RL) or Destiny Tower training.

### 4b. Combat micro-task (`env_combat.py`, `run_train --task combat`,
    `dev/make_combat_state.py`)

Savestates built WITHOUT RAM teleports (teleports desync combat targeting —
Tackle hits nothing). Combat state: exp_0300 → walk DOWN 1 provokes the
Water/Rock enemy (id 249, hp 12) at (21,12); it chases and closes onto the
leader's facing over ~5 leader actions; save at that aligned moment.

| config | win% | dmg_dealt | leader HP lost | dmg/turn |
|--------|------|-----------|----------------|----------|
| random | 80% / 40%* | 11.8 / 10.4 | 2.0 / 0.4 | 0.48 / 0.25 |
| no-op  | 0%          | 0 | 0 | 0 |
| Tackle-spam m1 | 100% | 12 | 0 | 6.0 / 3.0 |
| **Q (greedy)** | **100%** | **12** | **0** | **6.0 / 4.0** |

(* aligned state / approach state, enemy 3 tiles away). Tabular Q is now 14
actions (d-pad, MOVE1–4 **only while PP>0**, turns, **A** regular attack, no-op)
and 9216 states (old 576 × 4-bit PP mask). Old `combat_q.npy` shape is ignored.
Explore fights with `CombatPolicy` (A / bump until a matching Q exists) — it
does not mash MOVE1.

Verify: `PYTHONPATH=src python3 -m verify_state combat`

### 4c. Loot micro-task (`env_loot.py`, `run_train --task loot`)

Savestate: walk-to-meet from exp_0300, no teleports. Leader (21,24) facing
LEFT; POKÉ (id 183, qty 11 → 37 money) adjacent DOWN at (21,25). A second
POKÉ at (2,20) is unreachable in 20 steps. Pickup is auto on entering the
tile. Live floor signal is tile.object (item_ptrs stays stale). 8f hold
does not register on a fresh load; 16f+12f does.

| config | win% | money | steps |
|--------|------|-------|-------|
| random | 40% | 14.8 | 13 |
| no-op  | 0% | 0 | 20 |
| always-DOWN | 100% | 37 | 1 |
| **Q (greedy)** | **100%** | **37** | **1** |

Tabular Q (5 actions, 288-state discretization) matches the trivial
walk-on baseline and beats random/no-op. Same hole as aligned combat:
the optimal action is obvious (DOWN). Next loot state needs a skip-worthy
item or a value choice.

Verify: `PYTHONPATH=src python3 -m verify_state loot`

### 4d. Learned frontier explore (`run_explore`)

On `exp_0300`: frontier until stairs revealed, then BFS beeline — **100%**
reach in ~142–166 steps (see `RL_SKILL_PLAN.md` evidence table).

On Destiny Tower F1 (`tests/scr/play_1786981745.state`): savestate validated
(dungeon_id=104, floor 1/100, leader (30,25), hidden RAM stairs (5,11) —
policy only sees revealed minimap `f_stairs`).

**Architecture (Mar 2026):**

| Piece | Role |
|-------|------|
| `agents/frontier_learning.py` | 8-feature linear Q over frontier candidates; ε=0.10; TD on novelty/steps; terminal +100 stairs / −100 faint; `tests/rl/frontier_weights.npy` |
| `agents/heuristic.py` | `FrontierExplorer`: combat → BFS to revealed stairs → learned frontier + plain BFS; sticky combat target when surrounded |
| `agents/combat.py` | `CombatPolicy`: 14-action tabular Q, PP-masked; online TD every swing during explore; `tests/rl/combat_q.npy` |
| `run_explore.py` | Main loop: `step_one_tile()` (release d-pad on first RAM tile change), floor-clear checkpoints, optional heal/endless |
| `rl/learning_view.py` | Second SDL process: live frontier weights + active combat Q row (`--learning-window`) |
| `emulator/sdl_view.py` | Default watch; `screen=bottom` for endless mode (dungeon screen only, integer-scaled fullscreen) |

**Verified results (Destiny Tower, `play_1786981745.state`):**

| Run | Steps | Notes |
|-----|-------|-------|
| Headless learned crawl | **171** | F1→F2; stairs revealed ~step 158 |
| SDL + learning window | **288** | `crawl_reversals=3`; user-confirmed SUCCESS floor 1→2 |

**Bugs fixed on the way:**

- Weighted Dijkstra / nearest-frontier pacing (35→37→35 loops) → learned frontier + committed BFS + heading-based no-reverse
- Fixed 16-frame d-pad hold crossing two tiles → `step_one_tile()` releases on first tile transition
- Stale `combat_q.npy` picking movement/no-op for 300+ turns when adjacent → mask Q to attack actions only when `enemy_adjacent`
- Three-enemy surround spin → `target_in_front(enemy_xy)` (not nearest-enemy RAM), bump-attack into foe, sticky `_combat_target`
- Deterministic repeat deaths → optional `--heal` (A+B wait): attract penalty −20, lure-kill bonus +80, dual-kill tiebreaker (lure > target > nearest y/x)

**CLI (explore):**

```bash
# watch + learning dashboard
PYTHONPATH=src python3 -u -m run_explore tests/scr/play_1786981745.state \
  --max-steps 2500 --speed 2 --learning-window

# keep climbing (no floor cap)
PYTHONPATH=src python3 -u -m run_explore tests/scr/play_1786981745.state \
  --until-floor 0 --max-steps 0 --speed 2

# overnight training: respawn on faint, bottom screen only, weights saved each death
PYTHONPATH=src python3 -u -m run_explore tests/scr/play_1786981745.state \
  --endless --heal --speed 2
```

Flags: `--heal` / `--heal-eps` / `--heal-below`; `--until-floor N` (0 = ∞);
`--endless` (implies ∞ floors/steps, disables learning window, bottom-screen SDL).

### 4e. Maze generalization (`run_maze`, `env_maze.py`, `linear_q.py`)

Train tile-coded linear Q on floor 1 (`exp_0300.state`); eval on held-out
`floor_2.state`. Movement-only action space, fog-of-war obs, relative stairs
features. Tabular and clipped linear Q both failed greedy generalization
(0% on F1/F2) while frontier gets 100% — see `RL_SKILL_PLAN.md` §2. Long runs
and learner comparison ongoing (`--learner linear|tabular`, `--budget-min`).

---

## 5. Watch / render stack

**Default:** SDL2 window (`src/emulator/sdl_view.py`) blits the libretro
software framebuffer each DS frame (vsync, nearest integer scale). No kitty,
no pty. Headless until you attach a view (`run_explore`, `--render`, `play.py`).

`--endless` on `run_explore` crops to the **bottom DS screen** (dungeon view)
and scales it to fill the display.

| Backend | When |
|---------|------|
| **SDL** | Default. System `libSDL2` (Metal / GLES / KMSDRM). Pi: `apt install libsdl2-2.0-0`. |
| **Ghostty** | Opt-in: `--engine ghostty` (kitty graphics, spawns `pmd-*` from Cursor). |
| **herdr** | Opt-in: `--engine herdr --pane wE:p21`. |
| **blocks** | `pmd_watch` ANSI fallback. |

**Unified play:** `dev/play.py` — emulator + SDL window + keys in that window.

**Passive tail:** `pmd_watch --follow tests/rl/*.log` (no emulator lock).

**Removed** (errors if used): `PMD_LIVE_VIEW`, `--live-view`, `--follow-frame`,
`--live-file`, `probe live`, PNG `tests/rl/live_frame.png` round-trip.

Only one emulator-driving process (`tests/rl/agent.lock`).

---

## 6. Next steps

1. **Destiny Tower depth** — `--endless` runs to measure faint rate vs floor
   after surround/heal fixes; tune `--heal-eps` and combat Q warm-up.
2. **Maze linear Q** — longer `--budget-min` runs; confirm whether tile-coded Q
   beats tabular on greedy eval for F2.
3. **Loot hole** — adjacent POKÉ is done (Q = always-DOWN). Next state: berry /
   skip-worthy item, or two items with different value.
4. **Off-column combat** — enemy on a diagonal so Tackle-spam is not free;
   extend `make_combat_state.py` warmup variants.
5. **Context selector** — wire `agents/skills.py` into a combined dungeon loop
   (nav explore / nav BFS / combat / loot from RAM signals).
6. **Pi deploy** — long-run `--endless` training on target hardware once watch
   + lock workflow is stable without macOS Ghostty spawn.

---

## 7. Reference docs

| Doc | Contents |
|-----|----------|
| [RL_SKILL_PLAN.md](RL_SKILL_PLAN.md) | Skill hierarchy, evidence table, snag log |
| [pmdsky-research.md](pmdsky-research.md) | Verified game data |
| [attack-moves.md](attack-moves.md) | Move macro timings |
| [watch-fps.md](watch-fps.md) | Display performance notes |
