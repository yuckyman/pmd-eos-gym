"""Tile-coded linear Q-learning — the generalization upgrade over a Q-table.

Q(s, a) = theta[a] . features(s), where features are tile-coding indicators.
Tile-coding covers the state with several offset grids (tilings); each state
activates one tile per tiling. Nearby states share tiles => weight sharing =>
local generalization AND cross-floor transfer of the "move toward the revealed
stairs" concept (the relative-stairs features are floor-independent).

Purely numpy, Pi-runnable. This replaces the TabularQ learner in run_maze.
"""

from __future__ import annotations

import numpy as np

LR = 0.3
GAMMA = 0.95
EPS_START = 0.4
EPS_END = 0.05
EPS_DECAY = 0.99

GRID_W, GRID_H = 56, 32   # cols, rows of the dungeon grid
N_TILINGS = 4             # number of offset tilings
POS_TILE = 7              # position tile size (cells) per tiling
DIST_TILE = 2             # stairs-relative tile size (grid cells)
FRAC_BUCKETS = 5          # explored-fraction buckets
REVEALED_BITS = 2         # (position tiling, stairs-revealed) -> combine

# per-tiling feature layout:
#   [pos_x * pos_y tiles] + [stairs-revealed bit] + [dx tiles] + [dy tiles] + [frac bucket]
def _tile_feature_dims() -> tuple[int, int]:
    """Return (per-tiling feature count, total feature count)."""
    x_tiles = (GRID_W + POS_TILE - 1) // POS_TILE   # per tiling, x dimension
    y_tiles = (GRID_H + POS_TILE - 1) // POS_TILE
    pos_feats = x_tiles * y_tiles
    dx_tiles = 2 * (GRID_W // DIST_TILE) + 1        # dx in [-max, max]
    dy_tiles = 2 * (GRID_H // DIST_TILE) + 1
    per_tiling = pos_feats + REVEALED_BITS + dx_tiles + dy_tiles + FRAC_BUCKETS
    return per_tiling, per_tiling * N_TILINGS


_PER_TILING, N_FEATURES = _tile_feature_dims()


class TileCodedQ:
    def __init__(self, n_actions: int) -> None:
        self.n_actions = n_actions
        self.theta: list[np.ndarray] = [np.zeros(N_FEATURES) for _ in range(n_actions)]
        self.eps = EPS_START
        self._cache: dict[int, np.ndarray] = {}

    # -- feature builder -------------------------------------------------

    def features(self, state) -> np.ndarray:
        """Sketch / dict-like state -> sparse-indicator feature vector.

        ``state`` carries: leader_x, leader_y, stairs_x, stairs_y,
        stairs_revealed (bool), explored_frac (0..1).
        """
        key = (state.leader_x, state.leader_y, state.stairs_revealed,
               state.dx, state.dy, state.frac_bucket)
        if key in self._cache:
            return self._cache[key]
        v = np.zeros(N_FEATURES)
        for t in range(N_TILINGS):
            base = t * _PER_TILING
            # offset this tiling (semi-random but fixed)
            ox, oy = (t * 5) % POS_TILE, (t * 3) % POS_TILE
            px = min((state.leader_x + ox) // POS_TILE, (GRID_W + POS_TILE - 1) // POS_TILE - 1)
            py = min((state.leader_y + oy) // POS_TILE, (GRID_H + POS_TILE - 1) // POS_TILE - 1)
            x_tiles = (GRID_W + POS_TILE - 1) // POS_TILE
            pos_idx = base + py * x_tiles + px
            v[pos_idx] += 1.0
            # stairs-revealed bit folded in after position tiles
            off = base + ((GRID_W + POS_TILE - 1) // POS_TILE) * ((GRID_H + POS_TILE - 1) // POS_TILE)
            v[off + int(state.stairs_revealed)] += 1.0
            # stairs-relative dx/dy
            dx_tiles = 2 * (GRID_W // DIST_TILE) + 1
            dy_tiles = 2 * (GRID_H // DIST_TILE) + 1
            off2 = off + REVEALED_BITS
            v[off2 + (state.dx + GRID_W // DIST_TILE)] += 1.0
            v[off2 + dx_tiles + (state.dy + GRID_H // DIST_TILE)] += 1.0
            # explored-fraction bucket (after position + revealed + dx + dy)
            v[off2 + dx_tiles + dy_tiles + state.frac_bucket] += 1.0
        self._cache[key] = v
        return v

    # -- learning --------------------------------------------------------

    def choose(self, st, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(self.n_actions))
        feat = self.features(st)
        return int(np.argmax([self.theta[a].dot(feat) for a in range(self.n_actions)]))

    def update(self, st, a, r, st1, done: bool) -> None:
        f0 = self.features(st)
        if done:
            target = r
        else:
            f1 = self.features(st1)
            nxt = max(self.theta[a2].dot(f1) for a2 in range(self.n_actions))
            target = r + GAMMA * nxt
        pred = self.theta[a].dot(f0)
        self.theta[a] += LR * (target - pred) * f0

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * EPS_DECAY)
