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

- `PLAN.md` — the original project plan.
- `docs/PROGRESS.md` — the progress and the RAM addresses.
- `docs/pmdsky-research.md` — the verified game data.
- `docs/attack-moves.md` — the move system.
- `docs/watch-fps.md` — the display performance study.

---

## 11. Roadmap

### Stage 1 — Complete
- The emulator receives the game frames.
- The program injects controller input.
- The savestates are exact and reproducible.
- The agent reaches the stairs on one floor.

### Stage 2 — In Progress
- Change the learner from a table to a linear function.
- Use tile-coded features.
- Train on several floors.
- Evaluate on a floor that the agent never saw.

### Stage 3 — Skills in the Dungeon
- Add the combat skill.
- Add the loot skill.
- Combine the dungeon, combat, and loot skills.
- Reward correct skill use in each context.

### Stage 4 — The Overworld
- Add the overworld and dialogue observation channel.
- Add the overworld macros.
- Add the overworld skill.
- Move between the town and the dungeons.

### Stage 5 — The Skill Hierarchy
- Add the high-level policy that chooses the skill.
- Use the location to select the correct skill.
- Complete missions from start to finish.

### Stage 6 — Deploy
- Run the agent on a Raspberry Pi with a monitor.
- Start the run with no input.
- Watch the agent play end to end.

### Stage 7 — The Campaign
- Beat the whole campaign.
- Handle every mission and every dungeon.
- Measure the finish rate and the time.
