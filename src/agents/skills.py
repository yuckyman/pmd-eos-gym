"""Context selector for the dungeon skill hierarchy.

Interrupt order (same as a player looking at the screen):

  1. combat — enemy on an adjacent tile
  2. loot   — item on this tile or adjacent (grab / skip / later: use)
  3. nav_bfs — stairs visible on the minimap → shortest path, not RL
  4. nav_explore — fog left, stairs unknown → frontier heuristic for now,
     RL later (behavior-clone the frontier, then fine-tune)

Stairs knowledge is *only* the revealed minimap square, never ``stairs_pos``.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from agents.heuristic import stairs_revealed


class Skill(str, Enum):
    COMBAT = "combat"
    LOOT = "loot"
    NAV_BFS = "nav_bfs"
    NAV_EXPLORE = "nav_explore"


def select_skill(
    grid: np.ndarray,
    *,
    enemy_adjacent: bool = False,
    item_on_tile: bool = False,
    item_adjacent: bool = False,
) -> Skill:
    if enemy_adjacent:
        return Skill.COMBAT
    if item_on_tile or item_adjacent:
        return Skill.LOOT
    if stairs_revealed(grid):
        return Skill.NAV_BFS
    return Skill.NAV_EXPLORE
