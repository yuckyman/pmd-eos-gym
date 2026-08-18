"""Tiny online learner for choosing among fog-frontier routes.

The learner decides *which revealed frontier to commit to*.  A deterministic
BFS still executes that decision.  This keeps the learned problem small and
floor-independent instead of relearning how to press a d-pad.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    "bias",
    "near",
    "exit",
    "heading",
    "no_reverse",
    "unvisited_path",
    "dark_degree",
    "few_failures",
)
N_FEATURES = len(FEATURE_NAMES)

# Useful before the first sample: favor a doorway, keep heading, avoid reverse.
INITIAL_WEIGHTS = np.asarray((0.0, 0.7, 2.5, 1.8, 2.5, 0.8, 1.0, 1.5))

ALPHA = 0.04
GAMMA = 0.97
STAIRS_REWARD = 100.0
FAINT_REWARD = -100.0
STEP_COST = -0.03


class LearnedFrontierPolicy:
    """Linear semi-gradient Q over variable frontier candidates."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        *,
        path: str | Path = "tests/rl/frontier_weights.npy",
        epsilon: float = 0.0,
        learn: bool = False,
        seed: int = 0,
    ) -> None:
        self.weights = (
            np.asarray(weights, dtype=np.float64).copy()
            if weights is not None
            else INITIAL_WEIGHTS.copy()
        )
        if self.weights.shape != (N_FEATURES,):
            raise ValueError(f"frontier weights shape {self.weights.shape}, want {(N_FEATURES,)}")
        self.path = Path(path)
        self.epsilon = float(epsilon)
        self.learn_enabled = bool(learn)
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self._saved_updates = 0
        self.decisions = 0
        self._active_features: np.ndarray | None = None
        self._reward = 0.0
        self._discount = 1.0
        self._last_observation: tuple[int, int, int] | None = None
        self.last_delta = 0.0
        self.last_return = 0.0

    @classmethod
    def load(
        cls,
        path: str | Path = "tests/rl/frontier_weights.npy",
        *,
        epsilon: float = 0.1,
        seed: int = 0,
    ) -> "LearnedFrontierPolicy":
        p = Path(path)
        if not p.is_file():
            return cls(path=p, epsilon=epsilon, learn=True, seed=seed)
        try:
            raw = np.load(p, allow_pickle=True)
            blob = raw[()] if raw.shape == () else None
            weights = blob["weights"] if isinstance(blob, dict) else raw
            if getattr(weights, "shape", None) != (N_FEATURES,):
                raise ValueError(f"shape={getattr(weights, 'shape', None)}")
        except Exception as exc:
            print(f"[frontier] ignoring {p}: {exc}", flush=True)
            return cls(path=p, epsilon=epsilon, learn=True, seed=seed)
        print(
            f"[frontier] loaded {p} weights="
            + ",".join(f"{n}:{v:.2f}" for n, v in zip(FEATURE_NAMES, weights)),
            flush=True,
        )
        return cls(weights, path=p, epsilon=epsilon, learn=True, seed=seed)

    def score(self, features: np.ndarray) -> float:
        return float(np.dot(self.weights, features))

    def observe(self, pos: tuple[int, int], revealed: int, visited: int) -> None:
        """Accumulate crawl reward once per changed map/position observation."""
        key = (pos[0], pos[1], revealed)
        if key == self._last_observation:
            return
        previous = self._last_observation
        self._last_observation = key
        if self._active_features is None:
            return
        novelty = 0 if previous is None else max(0, revealed - previous[2])
        reward = float(novelty) + STEP_COST
        # Native f_visited is deliberately observed, not synthesized into a
        # per-tile cost. It affects candidate features at the next decision.
        _ = visited
        self._reward += self._discount * reward
        self._discount *= GAMMA

    def choose(
        self,
        candidates: list[tuple[tuple[int, int], np.ndarray]],
    ) -> tuple[int, int]:
        """Close the previous decision, then epsilon-greedily choose a frontier."""
        if not candidates:
            raise ValueError("choose needs at least one frontier")
        scores = np.asarray([self.score(phi) for _, phi in candidates])
        self._finish(float(np.max(scores)))
        if self.learn_enabled and self.rng.random() < self.epsilon:
            idx = int(self.rng.integers(len(candidates)))
        else:
            idx = int(np.argmax(scores))
        goal, phi = candidates[idx]
        self._active_features = phi.copy()
        self._reward = 0.0
        self._discount = 1.0
        self.decisions += 1
        return goal

    def finish_episode(self, outcome: str) -> None:
        terminal = STAIRS_REWARD if outcome == "stairs" else FAINT_REWARD
        if outcome not in ("stairs", "faint"):
            terminal = 0.0
        self._reward += self._discount * terminal
        self._finish(0.0)
        self.save(outcome)
        self._last_observation = None

    def _finish(self, next_value: float) -> None:
        if self._active_features is None:
            return
        prediction = self.score(self._active_features)
        target = self._reward + self._discount * next_value
        delta = float(np.clip(target - prediction, -100.0, 100.0))
        self.last_delta = delta
        self.last_return = float(target)
        if self.learn_enabled:
            norm = max(1.0, float(np.dot(self._active_features, self._active_features)))
            self.weights += ALPHA * delta * self._active_features / norm
            self.updates += 1
        self._active_features = None
        self._reward = 0.0
        self._discount = 1.0

    def snapshot(self) -> dict:
        return {
            "feature_names": list(FEATURE_NAMES),
            "weights": self.weights.tolist(),
            "initial_weights": INITIAL_WEIGHTS.tolist(),
            "updates": self.updates,
            "decisions": self.decisions,
            "epsilon": self.epsilon,
            "last_delta": self.last_delta,
            "last_return": self.last_return,
        }

    def save(self, reason: str = "") -> None:
        if (
            not self.learn_enabled
            or self.updates == 0
            or self.updates == self._saved_updates
        ):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(
            self.path,
            {
                "weights": self.weights,
                "features": FEATURE_NAMES,
                "updates": self.updates,
            },
        )
        self._saved_updates = self.updates
        print(
            f"[frontier] saved {self.path} updates={self.updates} ({reason})",
            flush=True,
        )
