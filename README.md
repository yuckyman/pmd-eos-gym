# rl-mystery-dungeon

An agent learns to play *Pokemon Mystery Dungeon: Explorers of Sky* (US)
from start to finish.

The system emulates the game on low-cost hardware. It reads the game state
from memory. It trains the agent with a form of reinforcement learning.

The target hardware is a computer that costs from 30 to 50 dollars.
An example is a Raspberry Pi with a monitor.

This document is the main guide for the project. It describes the design,
the method, and the roadmap. Keep this document current.

---

## 1. Purpose

The agent plays the whole game without user input. It completes missions.
It clears dungeons. It talks to characters. It buys items in town.

The final goal is to finish the campaign.

---

## 2. Key Terms

Use these terms with one meaning only.

| Term | Meaning |
|------|---------|
| Agent | The computer program that plays the game. |
| Floor | One level of the dungeon. |
| Stairs | The object that moves the agent to the next floor. |
| Framebuffer | The memory that stores the current game image. |
| Savestate | A saved copy of the whole game memory. |
| Policy | The rule that the agent uses to choose an action. |
| Reward | The number the agent receives after each action. |
| Episode | One complete attempt at a task. |
| Epsilon | The chance that the agent acts randomly. |
| Skill | One task that the agent can do. |
| Macro | A fixed sequence of buttons for one menu action. |
| Dungeon skill | The skill to find the stairs and clear a floor. |
| Combat skill | The skill to fight an enemy. |
| Loot skill | The skill to pick up a useful item. |
| Overworld skill | The skill to talk and to move in town. |

---

## 3. Directory Structure

| Path | Purpose |
|------|---------|
| `docker/` | The image definition. |
| `roms/` | The game file. Do not commit this file. |
| `src/emulator/` | Emulator session, input, memory, framebuffer. |
| `src/environment/` | RAM state reader (`game_state.py`), pixel env (`pmd.py`). |
| `src/rl/` | `DungeonEnv` base, task envs, trainers, `render.py` (RGB stream). |
| `src/agents/` | Heuristic explorers (frontier) and baselines. |
| `dev/` | `pmd_watch`, `play`, `kitty`/`herdr_graphics`, battery save helpers. |
| `tests/scr/` | Savestates (`.state`) and capture PNGs. |
| `tests/rl/` | Training logs, Q checkpoints, `agent.lock`. |
| `docs/` | Research, progress, attack-move timings. |

**Canonical entrypoints**

| Tool | Role |
|------|------|
| `python3 -m run_train --task …` | Train RL (stairs, combat, loot; maze delegates to `run_maze`). |
| `python3 -m run_maze` | Fog-of-war maze generalization (linear Q, eval on floor 2). |
| `python3 -m run_explore` | Learned frontier selection → BFS to stairs (SDL window). |
| `python3 -m probe …` | Scripted boot/tap/save/load for savestate authoring. |
| `python3 -m verify_state …` | Check savestate contracts (loot, combat). |
| `dev/play.py` | Interactive play (SDL window + keys). |
| `dev/pmd_watch.py` | Legacy terminal video, or passive `--follow` log tail. |

Use `PYTHONPATH=src:dev` when a command imports from `dev/` (`play`, `pmd_watch`,
`--engine ghostty|herdr`). `PYTHONPATH=src` is enough for `run_explore`,
`probe`, `verify_state`, and `--render` SDL.

---

## 4. Requirements

Use these items before you run the project:

- Docker Desktop (or Homebrew on macOS).
- Git.
- Python version 3.12 or newer.
- The original game file. Put it in `roms/pmdsky.us.nds`.
- **Watch window:** system SDL2 (`brew install sdl2` / `sudo apt install libsdl2-2.0-0`). Training without `--render` does not need it.

Check the install on macOS:

```
docker --version
git --version
python3 --version
```

---

## 5. Setup

Build the Docker image. Run this command inside a new terminal:

```
docker build -t pmd-agent:dev -f docker/Dockerfile .
```

Or run on the macOS host (needs `dev/core-macos/melondsds_libretro.dylib`):

```
cd ~/Cursor/pmdeos-agent
PYTHONPATH=src:dev python3 -m run_train --task loot --render
```

**Two ways to start a session**

| Source | Use when |
|--------|----------|
| `tests/scr/*.state` | RL, verify, explore — load exact mid-dungeon RAM. |
| Battery `.srm` | Full play from intro — `roms/saves/pmdsky.us.srm` (128KB working copy). |

Dungeon RL and verification load `.state` files directly (no auto-boot on startup).
Intro or menu authoring: `probe boot:1800 …` or `dev/play.py --battery --boot 1800`.
First emulator op must be `boot:` or `load:` — the stack does not boot the ROM
until you ask.

---

## 6. How to Watch the Agent

Video is an **SDL window** that blits the libretro framebuffer (vsync, nearest
scale). The agent does not need pixels. No window unless you watch.

**Watch while training:**

```
PYTHONPATH=src python3 -m run_train --task loot --render
PYTHONPATH=src python3 -m run_train --task stairs --state tests/scr/play_1786981745.state --render
```

Kitty / herdr (opt-in):

```
PYTHONPATH=src:dev python3 -m run_train --task loot --render --engine ghostty
PYTHONPATH=src:dev python3 -m run_train --task loot --render --engine herdr --pane wE:p21
```

**Learned frontier explore**:

```
PYTHONPATH=src python3 -m run_explore
PYTHONPATH=src python3 -m run_explore tests/scr/play_1786981745.state
PYTHONPATH=src python3 -m run_explore tests/scr/play_1786981745.state --learning-window

# keep climbing (no floor/step cap)
PYTHONPATH=src python3 -u -m run_explore tests/scr/play_1786981745.state \
  --until-floor 0 --max-steps 0 --speed 2

# overnight: respawn on faint, bottom screen only
PYTHONPATH=src python3 -u -m run_explore tests/scr/play_1786981745.state \
  --endless --heal --speed 2
```

`--learning-window` opens a second SDL dashboard (frontier weights + combat Q row).

| Flag | Meaning |
|------|---------|
| `--until-floor N` | stop after reaching floor N (`0` = never stop for stairs) |
| `--max-steps N` | leader actions before stop (`0` = unlimited) |
| `--speed S` | DS realtime pace (`2` = half speed, good for watching) |
| `--learning-window` | second SDL dashboard (disabled by `--endless`) |
| `--heal` | allow A+B wait between steps (HP regen; may attract foes) |
| `--heal-eps` / `--heal-below` | random wait chance / injured HP threshold |
| `--endless` | faint → save weights → reload savestate; bottom-screen SDL; ∞ floors/steps |

The learning dashboard live-plots the eight frontier linear-Q weights and the
active combat state's 14 Q action values (update count, reward, TD error,
epsilon, state visits).

**Follow a training log** (passive; no emulator lock):

```
PYTHONPATH=src:dev python3 dev/pmd_watch.py --follow tests/rl/maze_run.log
PYTHONPATH=src:dev python3 dev/pmd_watch.py --follow tests/rl/explore.log
```

### Manual play

```
PYTHONPATH=src python3 dev/play.py --battery --boot 1800
PYTHONPATH=src python3 dev/play.py --state exp_0300
```

Controls in the SDL window: arrows, z=A x=B c=X v=Y, enter=START, tab=SELECT,
q=quit. Ghostty path: `--engine ghostty`. Split (curses, no video): `--split`.

### Lock and deprecated paths

Only one process may **drive** the emulator (`tests/rl/agent.lock`).
`pmd_watch --follow` is passive (no lock).

**Removed** (will error if used): `PMD_LIVE_VIEW`, `--live-view`, `--follow-frame`,
`--live-file`, `probe live`, PNG `tests/rl/live_frame.png` publish path.
Use `--render` on trainers (SDL window) or `dev/play.py`.

---

## 7. How to Run RL

### `run_train` (loot, combat, stairs)

```
PYTHONPATH=src python3 -m run_train --task loot
PYTHONPATH=src python3 -m run_train --task combat --episodes 60
PYTHONPATH=src python3 -m run_train --task stairs --render
PYTHONPATH=src python3 -m run_train --task stairs \
  --state tests/scr/play_1786981745.state --episodes 120 --render
```

| Task | Env | Default savestate | Notes |
|------|-----|-------------------|-------|
| `loot` | adjacent POKÉ pickup | `tests/scr/loot_ready.state` | tabular Q micro-task |
| `combat` | fight adjacent enemy | `tests/scr/combat_ready.state` | tabular Q micro-task |
| `stairs` | reach stairs | `tests/scr/exp_0300.state` | legacy combined wanderer — prefer maze or Destiny Tower states |
| `maze` | fog-of-war stairs | `tests/scr/floor_1.state` | delegates to `run_maze` (see below) |

Common flags:

| Flag | Meaning |
|------|---------|
| `--render` | open an SDL window (libretro blit). Kitty: `--engine ghostty` |
| `--engine auto\|sdl\|ghostty\|herdr` | watch backend (`auto` → SDL) |
| `--pane wE:p21` | herdr pane (only with `--engine herdr`) |
| `--episodes N` | episode count (default per task in `rl/tasks.py`) |
| `--budget-min M` | wall-clock cap in minutes (micro tasks) |
| `--seed N` | RNG seed |
| `--checkpoint` / `--resume` | Q table checkpoint (micro tasks) |
| `--speed S` | emulator speed: `0` = uncapped (default), `1` = DS realtime (stairs) |
| `--max-steps N` | per-episode step cap (stairs default 200) |
| `--baselines N` | random baseline episodes before Q (stairs default 3) |

Verify savestate contracts before micro-task training:

```
PYTHONPATH=src python3 -m verify_state loot
PYTHONPATH=src python3 -m verify_state combat
```

### `run_maze` (generalization experiment)

Train tile-coded linear Q on floor 1; evaluate on held-out floor 2 layout.
Uses fog-of-war observations and relative stairs features. Training state is
`tests/scr/exp_0300.state` (not `floor_1.state`, which starts on the stairs).

```
PYTHONPATH=src python3 -m run_maze --episodes 60 --budget-min 25 --render
PYTHONPATH=src:dev python3 -m run_maze --episodes 150 --budget-min 25 \
  --render --engine herdr --pane wE:p21 --eval-eps 5 --learner linear
```

Maze flags: `--max-steps`, `--eval-eps`, `--actions movement|full`,
`--learner tabular|linear` (default `linear`).

Long-run example (background):

```
cd ~/Cursor/pmdeos-agent
nohup env PYTHONPATH=src:dev python3 -m run_maze --episodes 150 --budget-min 25 \
  --render --eval-eps 5 > /tmp/run_maze.out 2>&1 &
```

### Outputs and legacy wrappers

Logs and checkpoints land in `tests/rl/` (`*_run.log`, `*_q.npy`, `maze_train.csv`).

`run_combat`, `run_loot`, and `run_rl` still work but delegate to `run_train`.

Only one emulator-driving process at a time (`tests/rl/agent.lock`).

---

## 8. Metrics

The program records these numbers during each run:

| Metric | Meaning |
|--------|---------|
| `reach%` | The success rate to find the stairs. |
| `avg_steps` | The mean number of steps to find the stairs. |
| `explored%` | The share of the floor that the agent saw. |
| `total_hp_lost` | The total damage that the agent received. |
| `total_hunger_gained` | The total belly points that the agent spent. |
| `modal_exits` | How many times the agent left a menu. |
| `failed_moves` | How many times the agent used a move with no result. |
| `avg_reward` | The mean reward per episode. |

The program writes these numbers to the run log.

---

## 9. Policy Design

### 9.1 The Base Learner

The agent uses a linear function over tile-coded features. The value of an
action is a dot product of a weight and a feature vector.

The coded tiles are:

- The leader position. Nearby positions share weights.
- The stairs position relative to the leader. This value works on any floor.
- The flag that says the stairs are revealed.
- The share of the floor that the agent explored.

A later version can use a small neural network. The change is small.
The environment and the rewards stay the same.

### 9.2 Tile-Coding

Tile-coding covers the state with many offset grids. Each grid is a tiling.
Each state activates one tile in each tiling. The agent updates the weights
of the active tiles.

This gives local generalization. A path learned in one area helps a nearby
area. A concept learned on one floor transfers to another floor.

Ask: why not a plain table?

Answer: a plain table needs almost every state. A dungeon floor has too many
states. The agent cannot visit them all. A linear function shares weights and
uses fewer visits.

### 9.3 Multi-Floor Training

The agent trains on several floors. Each episode starts on a new floor.
The stairs move to a new place on each floor.

This stops the agent from learning one direction. It learns the rule:
"when I see the stairs, I move toward them."

### 9.4 The Skill Hierarchy

The agent has a set of skills. A high-level policy chooses the skill.
Each skill is a separate low-level policy.

The skills are:

| Skill | Task |
|-------|------|
| Dungeon skill | Find the stairs and clear a floor. |
| Combat skill | Fight an enemy. |
| Loot skill | Pick up a useful item. |
| Overworld skill | Talk to a character and move in town. |

The agent uses the skill that fits the place:

- In the dungeon, the overworld skill is useless.
- In town, the dungeon skill is useless.

The agent reads the location from memory. It selects the correct skill.

### 9.5 Combat Policy

The combat skill has rules. The agent learns these rules.

- Protect the leader health. Do not take avoidable damage.
- Attack an enemy before the enemy attacks.
- Keep the teammate alive.
- Use a move that has Power Points.
- Use the move that fits the target.

The reward supports these rules. A move that misses gives a penalty.
A defeated enemy gives a reward.

### 9.6 Loot Policy

The loot skill has a sense of value. The agent learns what to pick up.

- Fruit and berries have high value. They restore hunger.
- Money has high value.
- Sticks and stones have low value.

The agent learns the value from the reward. It does not need a label
for each item.

### 9.7 The Overworld and Dialogue Channel

The agent has a second observation channel for the overworld.

This channel shows:

- The dialogue text.
- The menu options.
- The location.
- The mission list.
- The money.

The agent uses macros to do overworld actions. A macro is a fixed button
sequence. Examples:

- Advance the dialogue text.
- Select menu option two.
- Open the mission board.
- Accept a mission.

The agent learns the strategic choice. The macro does the mechanical work.

---

## 10. Important Files

- `src/rl/dungeon_env.py` — canonical savestate-backed env base (macros, lifecycle).
- `src/emulator/sdl_view.py` — SDL2 blit window (system libSDL2).
- `src/emulator/video.py` — numpy unpack of the libretro software framebuffer.
- `src/rl/render.py` — optional kitty/herdr RGB stream.
- `src/rl/tasks.py` — task registry and default savestates.
- `src/rl/emulator_macros.py` — shared tap timings, load/save state, explore gap.
- `src/probe.py` — scripted boot/tap/save/load (`boot:`, `load:`, `save:`, `explore:`).
- `dev/play.py` — interactive play (SDL window) and savestate authoring.
- `dev/kitty.py` — kitty graphics (`transmit_rgb`, `drain_graphics_acks`).
- `docs/PROGRESS.md` — progress and verified RAM addresses.
- `docs/RL_SKILL_PLAN.md` — skill hierarchy plan (combat, loot, context selector).
- `docs/pmdsky-research.md` — verified game data.
- `docs/attack-moves.md` — move macro timings.
- `docs/watch-fps.md` — display performance notes (`PMD_RENDER_HZ` throttle).

---

## 11. Roadmap

### Stage 1 — Complete
- The emulator receives the game frames.
- The program injects controller input.
- The savestates are exact and reproducible.
- The agent reaches the stairs on one floor.

### Stage 2 — Complete (maze generalization experiment ongoing)
- Tile-coded linear Q replaces the plain table for maze training.
- Fog-of-war observation and relative stairs features.
- Train on floor 1; eval on held-out floor 2.

### Stage 3 — Combat and loot micro-tasks complete
- Tabular Q on combat and loot savestates (`run_train --task combat|loot`).
- Next: harder combat/loot states, then combine skills in the dungeon.

### Stage 4 — Skill hierarchy (in progress)
- Destiny Tower RL from play savestates (`play_*.state`, e.g. F1 training start).
- Frontier explore baseline (`run_explore`) and stairs Q (`run_train --task stairs`).
- Context selector: nav vs combat vs loot from RAM signals.
- Off-column combat and skip-worthy loot states.

### Stage 5 — The Overworld
- Add the overworld and dialogue observation channel.
- Add the overworld macros.
- Add the overworld skill.
- Move between the town and the dungeons.

### Stage 6 — Deploy
- Run the agent on a Raspberry Pi with a monitor.
- Start the run with no input.
- Watch the agent play end to end.

### Stage 7 — The Campaign
- Beat the whole campaign.
- Handle every mission and every dungeon.
- Measure the finish rate and the time.
