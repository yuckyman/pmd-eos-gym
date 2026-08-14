"""RandomAgent (plan section 12): the baseline that proves the infrastructure.

If a uniformly-random agent can drive the game at all — frames advance, inputs
register, nothing crashes — the sensorimotor loop is proven. It's supposed to
be stupid; that's the point.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

DEFAULT_ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")


class RandomAgent:
    """Chooses a uniformly random action each timestep."""

    def __init__(
        self,
        actions: Sequence[str] | None = None,
        seed: int | None = None,
    ) -> None:
        self.actions: tuple[str, ...] = tuple(actions or DEFAULT_ACTIONS)
        self._rng = random.Random(seed)

    def act(self, observation) -> str:
        """Return the next action. ``observation`` is accepted for interface
        parity with future agents (heuristic/VLM) but intentionally ignored."""
        return self._rng.choice(self.actions)

    def __repr__(self) -> str:
        return f"RandomAgent(actions={self.actions!r}, seed={self._rng.getstate() is not None})"
