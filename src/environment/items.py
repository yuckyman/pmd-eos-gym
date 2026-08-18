"""Bag inventory, item verb legality, and context-sensitive top-k ranking.

Verb masks are bootstrapped (orbs are not food). Which of the K items to use
is the learner's job. Item *menu* macros live in ``environment.actuators``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.actions import K_ITEMS

# Flip once bag-menu timings are verified on a live savestate (docs/bag-menu.md).
# Until then ITEM_* actions stay in Discrete(34) but action_mask is 0.
ITEM_MACROS_READY = False

BAG_SLOTS = 50
# bag row: exists, id, qty, can_eat, can_use, can_throw
BAG_FEATURES = 6
HEAL_HP_FRAC = 0.70

# Explorers of Sky item_id ranges (NA/US), from pmdsky-debug item_id enum.
# Eat: apples, berries, seeds (edible), gums, etc.
_EAT_RANGES = (
    (82, 140),   # food, berries, seeds
    (141, 160),  # gums / drinks
)
# Use: wonder orbs, glasses, some devices. TMs are 360+ and out of early DT.
_USE_RANGES = (
    (278, 360),  # wonder orbs
    (200, 230),  # glasses / scarfs that have a Use in some cases — conservative
)
# Thrown projectiles (sticks, rocks, spikes). Everything throwable anyway;
# this set is prioritized in combat ranking.
_THROW_RANGES = (
    (1, 20),
    (82, 140),  # seeds are also thrown
)


def _in_ranges(item_id: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(lo <= item_id <= hi for lo, hi in ranges)


def item_verbs(item_id: int) -> tuple[bool, bool, bool]:
    """(can_eat, can_use, can_throw) for an Explorers of Sky item id."""
    if item_id <= 0:
        return False, False, False
    eat = _in_ranges(item_id, _EAT_RANGES)
    use = _in_ranges(item_id, _USE_RANGES)
    throw = True  # the game lets you throw almost anything
    return eat, use, throw


@dataclass
class BagSlot:
    index: int
    item_id: int
    qty: int
    can_eat: bool
    can_use: bool
    can_throw: bool

    def row(self) -> np.ndarray:
        return np.asarray(
            [
                1.0,
                float(self.item_id),
                float(self.qty),
                float(self.can_eat),
                float(self.can_use),
                float(self.can_throw),
            ],
            dtype=np.float32,
        )


def empty_bag_row() -> np.ndarray:
    return np.zeros(BAG_FEATURES, dtype=np.float32)


def rank_topk(
    slots: list[BagSlot],
    *,
    hp: int | None,
    max_hp: int | None,
    enemy_adjacent: bool,
    k: int = K_ITEMS,
) -> list[int]:
    """Return up to ``k`` bag indices (into ``slots``) in priority order."""
    if not slots:
        return []
    injured = False
    if hp is not None and max_hp is not None and max_hp > 0:
        injured = hp < max_hp * HEAL_HP_FRAC

    def key(s: BagSlot) -> tuple:
        if injured and s.can_eat:
            pri = 0
        elif enemy_adjacent and (s.can_throw or s.can_use):
            pri = 1
        else:
            pri = 2
        return (pri, s.index)

    ranked = sorted(range(len(slots)), key=lambda i: key(slots[i]))
    return ranked[:k]
