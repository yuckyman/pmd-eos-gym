"""RL task registry — one place for savestates, env classes, and defaults."""

from __future__ import annotations

from rl.env import ReachStairsEnv
from rl.env_combat import CombatEnv
from rl.env_loot import LootEnv
from rl.env_maze import MazeEnv
from rl.paths import scr

TASKS = {
    "stairs": {
        "title": "legacy combined wanderer (do not extend)",
        "env_cls": ReachStairsEnv,
        "default_state": scr("exp_0300.state"),
        "default_episodes": 120,
        "kind": "stairs",
    },
    "maze": {
        "title": "fog-of-war maze / generalization",
        "env_cls": MazeEnv,
        "default_state": scr("floor_1.state"),
        "default_episodes": 60,
        "kind": "maze",
    },
    "combat": {
        "title": "combat micro-task",
        "env_cls": CombatEnv,
        "default_state": scr("combat_ready.state"),
        "default_episodes": 120,
        "kind": "micro",
    },
    "loot": {
        "title": "loot micro-task",
        "env_cls": LootEnv,
        "default_state": scr("loot_ready.state"),
        "default_episodes": 80,
        "kind": "micro",
    },
}

VERIFY = {
    "loot": scr("loot_ready.state"),
    "combat": scr("combat_ready.state"),
}
