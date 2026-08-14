# rl-mystery-dungeon

An agent learns to play *Pokemon Mystery Dungeon: Explorers of Sky* (US).

The system emulates the game on low-cost hardware. It reads the game state
from memory. It trains the agent with a form of reinforcement learning.

The target hardware is a computer that costs from 30 to 50 dollars.
An example is a Raspberry Pi with a monitor.

This document is the main guide for the project.

---

## 1. Purpose

The agent explores a dungeon and finds the stairs. It must learn to do this
on a floor that it has never seen before.

The simulator has three parts:

1. The emulator runs the game without a screen.
2. The reader gets the game state from memory.
3. The learner chooses an action and updates its policy.

The user watches the game live in a terminal.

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
| Episode | One complete attempt to find the stairs. |
| Epsilon | The chance that the agent acts randomly. |

---

## 3. Directory Structure

Show the directory structure.

| Path | Purpose |
|------|---------|
| `docker/` | The image definition. |
| `roms/` | The game file. Do not commit this file. |
| `src/emulator/` | The code that controls the emulator. |
| `src/environment/` | The code that reads the game state. |
| `src/rl/` | The reinforcement-learning code. |
| `src/agents/` | The agent policies and the explorer. |
| `dev/` | The viewer and capture tools. |
| `tests/` | The tests and the savestates. |
| `docs/` | The research and progress notes. |
| `backup/` | The archive of old savestates. |

---

## 4. Requirements

Use these items before you run the project:

- Docker Desktop (or Homebrew on macOS).
- Git.
- Python version 3.12 or newer.
- The original game file. Put it in `roms/pmdsky.us.nds`.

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

Or run the project on the macOS host directly. Use these commands:

```
cd ~/Cursor/pmdeos-agent
PYTHONPATH=src:dev python3 -m run_rl ...
```

The savestates live in `tests/scr/`. The emulator loads one of these states.

---

## 6. How to Watch the Agent

The viewer is `dev/pmd_watch.py`. It shows the game image and the agent log.

Show the game in a herdr pane:

```
PYTHONPATH=src:dev python3 dev/pmd_watch.py --pane wE:p21 --state exp_0300 --explore 30
```

Show the game full screen:

```
PYTHONPATH=src:dev python3 dev/pmd_watch.py --fullscreen --state exp_0300 --explore 30
```

Follow the log of a running agent:

```
PYTHONPATH=src:dev python3 dev/pmd_watch.py --follow tests/rl/maze_run.log
```

The viewer has these engines:

- `herdr` — the preferred engine. It streams the image to a herdr pane.
- `ghostty` — for a normal terminal window.
- `blocks` — a text fallback.

The user can set the pane width with the `--columns` option.

---

## 7. How to Run the RL Experiment

Run the generalization experiment:

```
cd ~/Cursor/pmdeos-agent
nohup env PMD_VIEW_MARGIN_COLS_LEFT=50 PMD_VIEW_MARGIN_COLS_RIGHT=10% PMD_VIEW_HALIGN=right PYTHONPATH=src:dev python3 -m run_maze --episodes 150 --budget-min 25 --render --pane wE:p21 --eval-eps 5 > /tmp/run_maze.out 2>&1 &
```

The program:

1. Runs the baselines (random and frontier).
2. Trains the agent on one floor.
3. Evaluates the agent on a new floor.
4. Writes the results to `tests/rl/maze_run.log`.

The user watches the training in the display pane.

Only one agent runs at a time. A lock file enforces this rule.
If a second process starts, it refuses and exits.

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

## 9. Important Files

- `PLAN.md` — the original project plan.
- `docs/PROGRESS.md` — the progress and the RAM addresses.
- `docs/pmdsky-research.md` — the verified game data.
- `docs/attack-moves.md` — the move system.
- `docs/watch-fps.md` — the display performance study.

---

## 10. Roadmap

### Stage 1 — Complete
- The emulator receives the game frames.
- The program injects controller input.
- The savestates are exact and reproducible.
- The agent reaches the stairs on one floor.

### Stage 2 — In Progress
- The agent learns to explore with fog of war.
- The agent trains on multiple floors.
- The agent learns a general policy for any dungeon floor.

### Stage 3 — Next
- The agent uses attacks and saves Power Points.
- The agent manages hunger and health.
- The agent uses items and avoids traps.

### Stage 4 — Deploy
- The agent runs on a Raspberry Pi with a monitor.
- The user starts the run with no input.
- The agent plays the game end to end.

### Stage 5 — Future
- Compare agent types: fixed policy, learned policy, and vision policy.
- Add the option for a larger neural network.
- Measure the effect of each reward term.
