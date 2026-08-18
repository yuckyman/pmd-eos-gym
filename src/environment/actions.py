"""Canonical PMD dungeon action ids.

Gymnasium ``action_space`` is Discrete(N_ACTIONS). Internally each id decodes
to a small tuple so actuators stay readable:

    (kind, dir, slot, verb)
    kind: walk | turn | move | attack | wait | item
    dir:  0..7  (see DIR_NAMES)
    slot: move index 0..3 or top-k bag index 0..K-1
    verb: eat | use | throw  (item only)
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

K_ITEMS = 4
N_DIRS = 8

WALK_BASE = 0
TURN_BASE = 8
MOVE_BASE = 16
ATTACK = 20
WAIT = 21
ITEM_EAT_BASE = 22
ITEM_USE_BASE = 26
ITEM_THROW_BASE = 30
N_ACTIONS = 34

DIR_DOWN = 0
DIR_DOWN_RIGHT = 1
DIR_RIGHT = 2
DIR_UP_RIGHT = 3
DIR_UP = 4
DIR_UP_LEFT = 5
DIR_LEFT = 6
DIR_DOWN_LEFT = 7

DIR_NAMES = (
    "DOWN",
    "DOWN_RIGHT",
    "RIGHT",
    "UP_RIGHT",
    "UP",
    "UP_LEFT",
    "LEFT",
    "DOWN_LEFT",
)

# d-pad buttons held for each of the 8 directions (R is added by the walk actuator).
DIR_BUTTONS: tuple[tuple[str, ...], ...] = (
    ("DOWN",),
    ("DOWN", "RIGHT"),
    ("RIGHT",),
    ("UP", "RIGHT"),
    ("UP",),
    ("UP", "LEFT"),
    ("LEFT",),
    ("DOWN", "LEFT"),
)

# tile delta (dx, dy) per dir index. y grows down on the dungeon grid.
DIR_STEP_8: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)


class Action(NamedTuple):
    kind: str
    dir: int | None = None
    slot: int | None = None
    verb: str | None = None


def decode_action(i: int) -> Action:
    a = int(i)
    if WALK_BASE <= a < TURN_BASE:
        return Action("walk", dir=a - WALK_BASE)
    if TURN_BASE <= a < MOVE_BASE:
        return Action("turn", dir=a - TURN_BASE)
    if MOVE_BASE <= a < ATTACK:
        return Action("move", slot=a - MOVE_BASE)
    if a == ATTACK:
        return Action("attack")
    if a == WAIT:
        return Action("wait")
    if ITEM_EAT_BASE <= a < ITEM_USE_BASE:
        return Action("item", slot=a - ITEM_EAT_BASE, verb="eat")
    if ITEM_USE_BASE <= a < ITEM_THROW_BASE:
        return Action("item", slot=a - ITEM_USE_BASE, verb="use")
    if ITEM_THROW_BASE <= a < N_ACTIONS:
        return Action("item", slot=a - ITEM_THROW_BASE, verb="throw")
    raise ValueError(f"action id {i} out of range 0..{N_ACTIONS - 1}")


def encode_action(
    kind: str,
    dir: int | None = None,
    slot: int | None = None,
    verb: str | None = None,
) -> int:
    if kind == "walk":
        if dir is None or not (0 <= dir < N_DIRS):
            raise ValueError("walk needs dir 0..7")
        return WALK_BASE + dir
    if kind == "turn":
        if dir is None or not (0 <= dir < N_DIRS):
            raise ValueError("turn needs dir 0..7")
        return TURN_BASE + dir
    if kind == "move":
        if slot is None or not (0 <= slot < 4):
            raise ValueError("move needs slot 0..3")
        return MOVE_BASE + slot
    if kind == "attack":
        return ATTACK
    if kind == "wait":
        return WAIT
    if kind == "item":
        if slot is None or not (0 <= slot < K_ITEMS):
            raise ValueError("item needs slot 0..K-1")
        if verb == "eat":
            return ITEM_EAT_BASE + slot
        if verb == "use":
            return ITEM_USE_BASE + slot
        if verb == "throw":
            return ITEM_THROW_BASE + slot
        raise ValueError("item needs verb eat|use|throw")
    raise ValueError(f"unknown kind {kind!r}")


def dir_from_delta(dx: int, dy: int) -> int | None:
    """Map a one-tile (dx, dy) step to a dir index, or None if not a neighbor."""
    if dx == 0 and dy == 0:
        return None
    if abs(dx) > 1 or abs(dy) > 1:
        return None
    sx = int(np.sign(dx))
    sy = int(np.sign(dy))
    for i, (ox, oy) in enumerate(DIR_STEP_8):
        if (ox, oy) == (sx, sy):
            return i
    return None


def action_name(i: int) -> str:
    act = decode_action(i)
    if act.kind == "walk":
        return f"WALK_{DIR_NAMES[act.dir or 0]}"
    if act.kind == "turn":
        return f"TURN_{DIR_NAMES[act.dir or 0]}"
    if act.kind == "move":
        return f"MOVE{int(act.slot or 0) + 1}"
    if act.kind == "attack":
        return "ATTACK"
    if act.kind == "wait":
        return "WAIT"
    if act.kind == "item":
        return f"ITEM_{str(act.verb).upper()}_{act.slot}"
    return f"?{i}"


ACTION_NAMES: tuple[str, ...] = tuple(action_name(i) for i in range(N_ACTIONS))
