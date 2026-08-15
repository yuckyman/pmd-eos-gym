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
Q_CLIP = 2000.0   # bound Q-values to stop max-Q overestimation divergence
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

    def state_key(self, state):
        return (state.leader_x, state.leader_y, state.stairs_revealed,
                state.dx, state.dy, state.frac_bucket)

    def active(self, state) -> np.ndarray:
        """SPARSE + CACHED: the ~N_TILINGS*5 active feature indices for a state.

        We never materialize the dense 1096-dim vector. Q(s,a) and updates only
        touch the active indices, so everything is ~20-element ops. The index
        list depends only on the state -> cache it (states are revisited a lot).
        """
        key = self.state_key(state)
        if key in self._cache:
            return self._cache[key]
        xs = GRID_W + POS_TILE - 1
        x_tiles = xs // POS_TILE
        ys = GRID_H + POS_TILE - 1
        y_tiles = ys // POS_TILE
        pos_feats = x_tiles * y_tiles
        dx_tiles = 2 * (GRID_W // DIST_TILE) + 1
        dy_tiles = 2 * (GRID_H // DIST_TILE) + 1
        idxs = np.empty(N_TILINGS * 5, dtype=np.int64)
        for t in range(N_TILINGS):
            base = t * _PER_TILING
            ox, oy = (t * 5) % POS_TILE, (t * 3) % POS_TILE
            px = min((state.leader_x + ox) // POS_TILE, x_tiles - 1)
            py = min((state.leader_y + oy) // POS_TILE, y_tiles - 1)
            j = t * 5
            idxs[j]   = base + py * x_tiles + px
            idxs[j+1] = base + pos_feats + int(state.stairs_revealed)
            off2 = base + pos_feats + REVEALED_BITS
            idxs[j+2] = off2 + (state.dx + GRID_W // DIST_TILE)
            idxs[j+3] = off2 + dx_tiles + (state.dy + GRID_H // DIST_TILE)
            idxs[j+4] = off2 + dx_tiles + dy_tiles + state.frac_bucket
        self._cache[key] = idxs
        return idxs

    # -- learning --------------------------------------------------------

    def q(self, st, a: int) -> float:
        return float(np.sum(self.theta[a][self.active(st)]))

    def choose(self, st, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(self.n_actions))
        act = self.active(st)
        vals = [float(np.sum(self.theta[a][act])) for a in range(self.n_actions)]
        return int(np.argmax(vals))

    def update(self, st, a, r, st1, done: bool) -> None:
        act = self.active(st)
        qa = float(np.sum(self.theta[a][act]))
        if done:
            target = r
        else:
            s1 = self.active(st1)
            nxt = max(float(np.sum(self.theta[a2][s1])) for a2 in range(self.n_actions))
            nxt = np.clip(nxt, -Q_CLIP, Q_CLIP)   # bound the bootstrap
            target = r + GAMMA * nxt
        delta = np.clip(target - qa, -Q_CLIP, Q_CLIP)
        # sparse in-place update: only the active weights change
        self.theta[a][act] += LR * delta

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * EPS_DECAY)
