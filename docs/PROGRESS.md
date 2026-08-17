# PMD-Agent — Progress & Status

**Goal:** an RL agent that plays Pokémon Mystery Dungeon: Explorers of Sky (US),
trained to run on budget hardware (~$30–50, Raspberry Pi class): no GPU, no
pixel-CNN-heavy pipelines. **Methodology-first:** go broad and shallow until the
right approach is proven, then deepen.

---

## 1. Stack (verified working)

```
macOS/M4 -- Docker (ubuntu:24.04, native arm64) --------------------------+
   ...or native macOS for the dev/watch path ------------------------------+
                                                                            |
   melonDS DS 1.2.0 libretro core (roms/pmdsky.us.nds, sha1 verified)      |
   libretro.py 0.8.2  ->  src/emulator/{core,video...,input,memory}.py      |
   +------------------------------------------------------------------------+
```

- **src/emulator/** — `Emulator` (core+session+framebuffer), `GamepadDriver`
  (buttons + touch), `MemoryReader` (reads DS main RAM via libretro).
- **src/environment/** — `PMDSkyEnv` (gym-ish interface), `game_state.py`
  (RAM-state extraction).
- **src/rl/** — `env.py` (ReachStairsEnv), `render.py` (RenderMode:
  none/bare/minimal/full; streams frames to a herdr pane + metadata log).
- **src/agents/** — RandomAgent, baselines.
- **docker-compose.yml** — `agent` service; project dirs bind-mounted.
- **dev/** — watchers (`watch_herdr.py` herdr-graphics stream, `watch_hi.py`
  kitty raw, `observe_env.py` visible env), capture scripts, `herdr_graphics.py`.

## 2. Milestones

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Load ROM, receive framebuffer, save PNG (artificial retina) | ✅ |
| 2 | Inject controller input → observe changed frame | ✅ |
| 3 | Savestates exact (round-trip diff 0.0) + pixel-exact determinism | ✅ |
| 4 | `PMDSkyEnv` (reset/step/render/save/load, dual-screen obs) 15/15 tests | ✅ |
| 5 | RandomAgent — sensorimotor loop proven (~250 emu-fps, 4× realtime) | ✅ |
| 6 | RAM reader + dungeon entry (scripted the full intro route) | ✅ |
| 7 | Reach-stairs Q-learning: **100% reach, ~13 steps avg vs random 22%** | ✅ |
| 8 | Attack/move system (X×4 macro, moves+PP) | ✅ |
| 9 | Generalization: fog-of-war maze, multi-floor train/eval | 🎯 next |
| 10 | **Combat micro-task** (env+runner, aligned & approach) | ✅ |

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
- entity table @ `DUNGEON_PTR+0x12B28`: `item_ptrs[64]` (+0xA0), `trap_ptrs[64]`
  (+0x1A0), `active_monster_ptrs[20]` (+0x50)
- stairs target ~ `gen_info` (+0x40C4) `stairs_pos` (+0x8C20)
- `leader_hunger_message_tracker` @ +0x799 (warnings at belly 19/9/0)

## 4. RL results (tabular Q, floor 1)

- Converges by ~ep 20; final reach 100%, avg_steps 13 (random 22%).
- **Overfit**: memorizes the path to fixed stair tile (19,7) — action dist
  LEFT-heavy (stairs are left+down). Generalization to new floors is the
  open problem (next milestone).

## 4b. Combat micro-task results (RL_SKILL_PLAN §4; src/rl/env_combat.py,
    src/run_combat.py, dev/make_combat_state.py)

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

(* aligned state / approach state, enemy 3 tiles away). Tabular Q (13
actions, 576-state discretization) converges in <30 episodes; greedy beats
random on win rate, damage/turn and HP preserved, and matches the trivial
Tackle-spam baseline. Kill credit fix: settle-loop kill count now feeds the
reward (was dropped — kills looked free).

## 5. Herdr workspace panes

- agent 01 (main), emulation (game stream), agent-decisions (RL log),
  rl-environment, anki (user's — do not touch)
- herdr 0.8.0; live game rendering via the **socket** `pane.graphics.stream`
  (raw kitty escapes don't pass through herdr; the config flag
  `experimental.kitty_graphics=true` + socket API is the supported path).

## 6. Next steps

1. **Loot micro-task** (delegated to combat-research wE:p22 in parallel):
   item pickup macro + value-tier RAM research; build env after it lands.
2. Generalize reach-stairs with **fog-of-war** (revealed-tile observation) across
   multiple dungeon floors; held-out evaluation.
3. Richer reward function from game mechanics (belly/food, EXP/defeats, floor
   advance).
4. Algorithm sweep: linear FA / tile-coding → small DQN on the (32,56) map grid
   ("learn the weights", minimal labeling).
5. Combat context selector: fight when enemy adjacent / nav when not (the
   frontier block/unblock loop in run_maze already hints at the handoff).
