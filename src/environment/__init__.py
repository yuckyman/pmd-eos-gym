"""pmd-agent environment: Gymnasium PmdEnv + task wrappers."""

from __future__ import annotations

import gymnasium as gym

from .actions import ACTION_NAMES, N_ACTIONS, decode_action, encode_action
from .pmd_env import PmdEnv
from .wrappers import CombatTask, LootTask, MazeTask

try:
    gym.register(
        id="PmdDungeon-v0",
        entry_point="environment.pmd_env:PmdEnv",
    )
except Exception:
    pass

__all__ = [
    "ACTION_NAMES",
    "N_ACTIONS",
    "PmdEnv",
    "CombatTask",
    "LootTask",
    "MazeTask",
    "decode_action",
    "encode_action",
]
