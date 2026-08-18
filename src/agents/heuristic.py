"""Frontier explorer + stairs beeline, using only the fog-of-war map.

Human-legal stairs: the blue minimap square. That's ``f_stairs`` on a
*revealed* tile — never ``gen_info.stairs_pos`` (that is known through walls).

Once that square exists, navigation is BFS over revealed walkable tiles.
Until then, a tiny linear learner chooses a fog frontier and plain BFS commits
to it.  Learning selects strategy; it does not relearn path execution.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from agents.frontier_learning import LearnedFrontierPolicy

WALKABLE = 1
STAIRS = 1
REV = 2
VISITED = 3
HAS_ENEMY = 6
HAS_ALLY = 7
_DIRS = (
    (0, 1), (1, 0), (0, -1), (-1, 0),
    (1, 1), (1, -1), (-1, -1), (-1, 1),
)  # 8-connected; cardinals first so equal-length BFS stays on-axis
# after this many bumps a dest is treated as a wall for the rest of the episode
GIVE_UP = 2


def revealed_stairs_xy(grid: np.ndarray) -> tuple[int, int] | None:
    """Minimap stairs: ``(x, y)`` if a revealed tile has ``f_stairs``, else None."""
    ys, xs = np.nonzero((grid[:, :, STAIRS] == 1) & (grid[:, :, REV] == 1))
    if xs.size == 0:
        return None
    return int(xs[0]), int(ys[0])


def stairs_revealed(grid: np.ndarray) -> bool:
    return revealed_stairs_xy(grid) is not None


class FrontierExplorer:
    def __init__(
        self,
        rows: int = 32,
        cols: int = 56,
        *,
        learn: bool = False,
        epsilon: float = 0.0,
        weights_path: str | Path = "tests/rl/frontier_weights.npy",
        seed: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.last_skill = "explore"  # "bfs" | "explore" | "combat"
        # dest (x,y) -> bump count. growing cost; GIVE_UP ⇒ treat as blocked.
        self._cell_fail: dict[tuple[int, int], int] = {}
        # (sx,sy,tx,ty) -> bumps. prefers other dirs from the same tile.
        self._edge_fail: dict[tuple[int, int, int, int], int] = {}
        # Committed explore target in (y, x). Replan only when it disappears.
        self._goal: tuple[int, int] | None = None
        self._came_from: tuple[int, int] | None = None
        self._at: tuple[int, int] | None = None
        self._combat_target: tuple[int, int] | None = None
        self.policy = (
            LearnedFrontierPolicy.load(weights_path, epsilon=epsilon, seed=seed)
            if learn
            else LearnedFrontierPolicy(
                path=weights_path, epsilon=epsilon, learn=False, seed=seed,
            )
        )

    @property
    def goal_xy(self) -> tuple[int, int] | None:
        """Sticky explore target as ``(x, y)``, or None."""
        if self._goal is None:
            return None
        gy, gx = self._goal
        return (gx, gy)

    def note_visit(self, pos: tuple[int, int]) -> None:
        """Record heading. Standing still during combat is not a crawl step."""
        if pos == self._at:
            return
        if self._at is not None:
            self._came_from = self._at
        self._at = pos

    def reset_floor(self) -> None:
        """Clear map-local memory while preserving learned weights."""
        self._cell_fail.clear()
        self._edge_fail.clear()
        self._goal = None
        self._came_from = None
        self._at = None
        self._combat_target = None

    def finish_episode(self, outcome: str) -> None:
        self.policy.finish_episode(outcome)

    def reverses_heading(self, dest: tuple[int, int]) -> bool:
        """Whether an adjacent ``(x, y)`` destination opposes the last action."""
        return self._reverses_heading((dest[1], dest[0]))

    def note_fail(self, src: tuple[int, int], dest: tuple[int, int]) -> None:
        self._cell_fail[dest] = self._cell_fail.get(dest, 0) + 1
        key = (src[0], src[1], dest[0], dest[1])
        self._edge_fail[key] = self._edge_fail.get(key, 0) + 1

    def note_clear(self, dest: tuple[int, int]) -> None:
        """Dest became enterable (e.g. enemy fainted)."""
        self._cell_fail.pop(dest, None)
        if dest == self._combat_target:
            self._combat_target = None
        drop = [k for k in self._edge_fail if k[2:] == dest]
        for k in drop:
            del self._edge_fail[k]

    def next_move(self, grid: np.ndarray, leader: tuple[int, int]) -> tuple[int, int] | None:
        """Return the next cell ``(x, y)`` to step onto, or None."""
        ly, lx = leader[1], leader[0]
        if not (0 <= lx < self.cols and 0 <= ly < self.rows):
            return None
        start = (ly, lx)

        def in_bounds(y: int, x: int) -> bool:
            return 0 <= y < self.rows and 0 <= x < self.cols

        def walkable(y: int, x: int) -> bool:
            return in_bounds(y, x) and int(grid[y, x, 0]) == WALKABLE

        def occupied(y: int, x: int) -> bool:
            # Enemies block standing. Partner (HAS_ALLY) is walkable — PMD
            # swaps places. Leader must never be occupancy (map_grid skips
            # them; still ignore HAS_ALLY here so a stale grid can't stall).
            return bool(grid[y, x, HAS_ENEMY])

        def blocked_cell(x: int, y: int) -> bool:
            return self._cell_fail.get((x, y), 0) >= GIVE_UP

        def revealed_walkable(y: int, x: int) -> bool:
            return (
                walkable(y, x)
                and bool(grid[y, x, REV])
                and not occupied(y, x)
                and not blocked_cell(x, y)
            )

        def is_room_tile(y: int, x: int) -> bool:
            """Walkable and part of a 2×2 open block (a room, not a 1-wide hall)."""
            if not walkable(y, x):
                return False
            for dy in (-1, 0):
                for dx in (-1, 0):
                    if all(
                        walkable(y + dy + oy, x + dx + ox)
                        for oy in (0, 1) for ox in (0, 1)
                    ):
                        return True
            return False

        def is_corridor(y: int, x: int) -> bool:
            return walkable(y, x) and not is_room_tile(y, x)

        def is_exit(y: int, x: int) -> bool:
            if is_corridor(y, x):
                return True
            for dy, dx in _DIRS:
                if is_corridor(y + dy, x + dx):
                    return True
            return False

        def fog_edge(y: int, x: int) -> bool:
            """Revealed floor that touches unrevealed floor (minimap fog)."""
            if not walkable(y, x) or not bool(grid[y, x, REV]):
                return False
            for dy, dx in _DIRS:
                ny, nx = y + dy, x + dx
                if walkable(ny, nx) and not bool(grid[ny, nx, REV]):
                    return True
            return False

        def adjacent_combat() -> tuple[int, int] | None:
            """Step into an orthogonally adjacent enemy (regular attack)."""
            adj: list[tuple[int, int]] = []
            for dy, dx in _DIRS:
                ny, nx = ly + dy, lx + dx
                if not in_bounds(ny, nx):
                    continue
                if occupied(ny, nx):
                    adj.append((nx, ny))
            if not adj:
                self._combat_target = None
                return None
            if self._combat_target in adj:
                return self._combat_target
            self._combat_target = min(adj)
            return self._combat_target

        def explore_goals() -> set[tuple[int, int]]:
            goals: set[tuple[int, int]] = set()
            for y in range(self.rows):
                for x in range(self.cols):
                    if not fog_edge(y, x):
                        continue
                    if occupied(y, x) or blocked_cell(x, y):
                        for dy, dx in _DIRS:
                            ny, nx = y + dy, x + dx
                            if revealed_walkable(ny, nx):
                                goals.add((ny, nx))
                    else:
                        goals.add((y, x))
            return goals

        revealed_count = int(np.count_nonzero(grid[:, :, REV]))
        visited_count = int(np.count_nonzero(grid[:, :, VISITED]))
        self.policy.observe(leader, revealed_count, visited_count)

        fight = adjacent_combat()
        if fight is not None:
            self.last_skill = "combat"
            return fight

        stair = revealed_stairs_xy(grid)
        if stair is not None:
            self.last_skill = "bfs"
            ty, tx = stair[1], stair[0]
            if start == (ty, tx):
                return None
            path = self._bfs_path(start, (ty, tx), revealed_walkable)
            return self._path_step(path)

        self.last_skill = "explore"
        # Occupied fog-edge tiles are still frontiers — the unexplored room is
        # behind the monster. Nav graph skips occupied cells; goals are the
        # unoccupied approach tiles (and free fog-edge floor).
        goals = explore_goals()
        if not goals:
            self._goal = None
            return self._approach_blocking_enemy(grid, start, revealed_walkable)
        if start in goals:
            # Punching into fog is only for halls. In a room, the wall fog is
            # bait — walk to the closest corridor/exit instead.
            exits = {g for g in goals if is_exit(*g)}
            if is_corridor(*start) or not exits:
                step = self._step_into_unknown(start, walkable, grid, lx, ly)
                if step is not None:
                    # keep sticky heading — clearing here is how we moonwalk
                    return step
            goals.discard(start)
            if not goals:
                self._goal = None
                return None
        path = None
        if self._goal in goals:
            path = self._bfs_path(start, self._goal, revealed_walkable)
        if path is None:
            selected = self._choose_goal(
                grid, start, goals, is_exit, revealed_walkable,
            )
            if selected is None:
                self._goal = None
                return self._approach_blocking_enemy(
                    grid, start, revealed_walkable,
                )
            self._goal, path = selected
        return self._path_step(path)

    def _choose_goal(self, grid, start, goals, is_exit, revealed_walkable):
        """Learn which frontier to commit to; reject reversals when another exists."""
        options: list[tuple[tuple[int, int], np.ndarray, list[tuple[int, int]]]] = []
        for goal in sorted(goals):
            path = self._bfs_path(start, goal, revealed_walkable)
            if path is None or len(path) < 2:
                continue
            options.append((goal, self._features(grid, path, is_exit), path))
        if not options:
            return None

        # A learned score may choose among sensible routes, but it may not pace:
        # traversing the edge we just came from is legal only when every route does.
        if self._came_from is not None:
            forward = [
                option for option in options
                if not self._reverses_heading(option[2][1])
            ]
            if forward:
                options = forward

        choices = [(goal, phi) for goal, phi, _path in options]
        goal = self.policy.choose(choices)
        path = next(path for g, _phi, path in options if g == goal)
        return goal, path

    def _features(self, grid, path, is_exit) -> np.ndarray:
        goal = path[-1]
        gy, gx = goal
        distance = len(path) - 1
        first_y, first_x = path[1]
        reverse = self._reverses_heading((first_y, first_x))
        heading = 0.0
        if self._came_from is not None and self._at is not None:
            hx = np.sign(self._at[0] - self._came_from[0])
            hy = np.sign(self._at[1] - self._came_from[1])
            sx = np.sign(first_x - self._at[0])
            sy = np.sign(first_y - self._at[1])
            heading = float((sx, sy) == (hx, hy))
        unvisited = np.mean(
            [not bool(grid[y, x, VISITED]) for y, x in path[1:]],
        )
        dark = 0
        for dy, dx in _DIRS:
            ny, nx = gy + dy, gx + dx
            if (
                0 <= ny < self.rows and 0 <= nx < self.cols
                and int(grid[ny, nx, 0]) == WALKABLE
                and not bool(grid[ny, nx, REV])
            ):
                dark += 1
        fails = self._cell_fail.get((gx, gy), 0)
        return np.asarray(
            (
                1.0,
                -distance / max(self.rows, self.cols),
                float(is_exit(gy, gx)),
                heading,
                float(not reverse),
                float(unvisited),
                dark / 8.0,
                -float(fails),
            ),
            dtype=np.float64,
        )

    def _reverses_heading(self, step_yx: tuple[int, int]) -> bool:
        """True when a one-tile plan opposes the last (possibly multi-tile) action."""
        if self._came_from is None or self._at is None:
            return False
        y, x = step_yx
        hx = np.sign(self._at[0] - self._came_from[0])
        hy = np.sign(self._at[1] - self._came_from[1])
        sx = np.sign(x - self._at[0])
        sy = np.sign(y - self._at[1])
        return bool(hx * sx + hy * sy < 0)

    def _step_into_unknown(
        self, start, walkable, grid, lx: int, ly: int,
    ) -> tuple[int, int] | None:
        cy, cx = start
        cands: list[tuple[int, int, int, int, int, int]] = []
        hx = hy = 0
        if self._came_from is not None:
            hx = int(np.sign(lx - self._came_from[0]))
            hy = int(np.sign(ly - self._came_from[1]))
        for i, (dy, dx) in enumerate(_DIRS):
            ny, nx = cy + dy, cx + dx
            if not (walkable(ny, nx) and not bool(grid[ny, nx, REV])):
                continue
            if self._cell_fail.get((nx, ny), 0) >= GIVE_UP:
                continue
            fails = self._edge_fail.get((lx, ly, nx, ny), 0)
            reverse = int(hx * dx + hy * dy < 0)
            continues = int((dx, dy) == (hx, hy))
            cands.append((reverse, fails, -continues, i, nx, ny))
        if not cands:
            return None
        cands.sort()
        _reverse, fails, _continues, _i, nx, ny = cands[0]
        if fails >= GIVE_UP:
            return None
        return (nx, ny)

    def _bfs_path(self, start, goal, revealed_walkable):
        """Uniform path over the known map. No synthetic visit costs or replanning."""
        queue = deque([start])
        parent = {start: None}
        while queue:
            cy, cx = queue.popleft()
            if (cy, cx) == goal:
                path = [(cy, cx)]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            for dy, dx in _DIRS:
                node = (cy + dy, cx + dx)
                if node in parent or not revealed_walkable(*node):
                    continue
                parent[node] = (cy, cx)
                queue.append(node)
        return None

    def _approach_blocking_enemy(self, grid, start, revealed_walkable):
        """If monsters cut the known graph, walk to one and let combat clear it."""
        paths = []
        for y in range(self.rows):
            for x in range(self.cols):
                if not bool(grid[y, x, HAS_ENEMY]):
                    continue
                for dy, dx in _DIRS:
                    approach = (y + dy, x + dx)
                    if not revealed_walkable(*approach):
                        continue
                    path = self._bfs_path(start, approach, revealed_walkable)
                    if path is not None and len(path) >= 2:
                        paths.append(path)
        if not paths:
            return None
        path = min(paths, key=len)
        y, x = path[-1]
        self._goal = (y, x)
        return self._path_step(path)

    @staticmethod
    def _path_step(path) -> tuple[int, int] | None:
        if path is None or len(path) < 2:
            return None
        y, x = path[1]
        return (x, y)

    def debug_snapshot(self, grid: np.ndarray, leader: tuple[int, int]) -> str:
        """Why ``next_move`` is None — fog edges, occupancy, ascii around leader."""
        ly, lx = leader[1], leader[0]
        fog, enemies, allies, dark = [], [], [], []
        for y in range(self.rows):
            for x in range(self.cols):
                walk = int(grid[y, x, 0]) == WALKABLE
                rev = bool(grid[y, x, REV])
                if grid[y, x, HAS_ENEMY]:
                    enemies.append((x, y))
                if grid[y, x, HAS_ALLY]:
                    allies.append((x, y))
                if walk and not rev:
                    dark.append((x, y))
                if walk and rev:
                    for dy, dx in _DIRS:
                        ny, nx = y + dy, x + dx
                        if (
                            0 <= ny < self.rows
                            and 0 <= nx < self.cols
                            and int(grid[ny, nx, 0]) == WALKABLE
                            and not bool(grid[ny, nx, REV])
                        ):
                            fog.append((x, y))
                            break
        y0, y1 = max(0, ly - 8), min(self.rows, ly + 9)
        x0, x1 = max(0, lx - 14), min(self.cols, lx + 15)
        rows = []
        for y in range(y0, y1):
            line = []
            for x in range(x0, x1):
                if (x, y) == (lx, ly):
                    line.append("@")
                elif grid[y, x, HAS_ENEMY]:
                    line.append("E")
                elif grid[y, x, HAS_ALLY]:
                    line.append("A")
                elif int(grid[y, x, 0]) != WALKABLE:
                    line.append("#")
                elif not bool(grid[y, x, REV]):
                    line.append("?")
                elif (x, y) in fog:
                    line.append("F")
                else:
                    line.append(".")
            rows.append("".join(line))
        return (
            f"leader={leader} fog_edge={fog[:24]} n_fog={len(fog)} "
            f"enemies={enemies} allies={allies} dark_walk={len(dark)} "
            f"fails={dict(self._cell_fail)}\n" + "\n".join(rows)
        )
