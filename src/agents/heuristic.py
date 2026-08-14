"""FrontierExplorer: a heuristic maze explorer using only the fog-of-war map.

It sees exactly what the in-game map shows (revealed tiles only, unrevealed =
unknown) and expands the explored frontier by BFS-ing over REVEALED walkable
tiles toward the nearest tile that borders unexplored space. This reveals the
whole maze and finds the stairs — reliably, without random-exploration getting
stuck. It's also the natural BASELINE for a learned explorer.

Grid convention: map_grid[y][x], rows=32 (y), cols=56 (x). Leader pos is (x, y).
"""

from __future__ import annotations

from collections import deque

import numpy as np

WALKABLE = 1       # TERRAIN_NORMAL
REV = 2            # fog map channel: revealed
UNKNOWN = None


class FrontierExplorer:
    def __init__(self, rows: int = 32, cols: int = 56) -> None:
        self.rows = rows
        self.cols = cols

    def next_move(self, grid: np.ndarray, leader: tuple[int, int]) -> tuple[int, int] | None:
        """Return the next cell (x, y) to move to, or None if no move available.

        BFS over revealed walkable tiles from the leader to the nearest
        'frontier' cell (revealed walkable tile with an unrevealed walkable
        neighbor). Returns the first adjacent cell on that path.
        """
        ly, lx = leader[1], leader[0]
        if not (0 <= lx < self.cols and 0 <= ly < self.rows):
            return None
        start = (ly, lx)

        def walkable(y, x):
            if not (0 <= y < self.rows and 0 <= x < self.cols):
                return False
            return int(grid[y, x, 0]) == WALKABLE

        def revealed_walkable(y, x):
            return walkable(y, x) and bool(grid[y, x, REV])

        # find any frontier cell reachable over revealed walkable tiles
        targets = []
        for y in range(self.rows):
            for x in range(self.cols):
                if not revealed_walkable(y, x):
                    continue
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    ny, nx = y + dy, x + dx
                    if walkable(ny, nx) and not bool(grid[ny, nx, REV]):
                        targets.append((y, x))
                        break
        if not targets:
            # fully explored: if the stairs is revealed, BFS toward it
            stair = None
            for y in range(self.rows):
                for x in range(self.cols):
                    if int(grid[y, x, 1]) == 1:  # f_stairs
                        stair = (y, x)
                        break
                if stair:
                    break
            if not stair or not bool(grid[stair[0], stair[1], REV]):
                return None
            targets = [stair]
        target_set = set(targets)

        # BFS from start over revealed walkable tiles
        parent = {start: None}
        q = deque([start])
        found = None
        while q:
            cur = q.popleft()
            if cur in target_set:
                found = cur
                break
            cy, cx = cur
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = cy + dy, cx + dx
                if revealed_walkable(ny, nx) and (ny, nx) not in parent:
                    parent[(ny, nx)] = cur
                    q.append((ny, nx))
        if found is None:
            return None
        # walk back to the first step from start
        step = found
        while parent[step] != start:
            step = parent[step]
        return (step[1], step[0])  # (x, y)
