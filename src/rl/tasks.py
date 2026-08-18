"""RL task registry — savestates and env factories."""

from __future__ import annotations

from environment.pmd_env import PmdEnv
from environment.wrappers import CombatTask, LootTask, MazeTask
from rl.paths import pick_core, pick_rom, scr


def make_pmd(state_path: str, rom_path: str | None = None, core_path: str | None = None) -> PmdEnv:
    return PmdEnv(
        state_path=state_path,
        rom_path=rom_path or pick_rom(),
        core_path=core_path or pick_core(),
    )


def make_combat_env(state_path: str, rom_path: str = "", core_path: str = "", **_kw):
    return CombatTask(make_pmd(state_path, rom_path or None, core_path or None))


def make_loot_env(state_path: str, rom_path: str = "", core_path: str = "", **_kw):
    return LootTask(make_pmd(state_path, rom_path or None, core_path or None))


def make_maze_env(state_path: str, rom_path: str = "", core_path: str = "", **_kw):
    """Optional gym factory. Maze training lives in ``run_maze``, not ``run_train``."""
    return MazeTask(make_pmd(state_path, rom_path or None, core_path or None))


TASKS = {
    "combat": {
        "title": "combat micro-task",
        "env_cls": make_combat_env,
        "default_state": scr("combat_ready.state"),
        "default_episodes": 120,
        "kind": "micro",
    },
    "loot": {
        "title": "loot micro-task",
        "env_cls": make_loot_env,
        "default_state": scr("loot_ready.state"),
        "default_episodes": 80,
        "kind": "micro",
    },
}

VERIFY = {
    "loot": scr("loot_ready.state"),
    "combat": scr("combat_ready.state"),
}
