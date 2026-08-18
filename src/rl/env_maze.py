"""MazeEnv: fog-of-war maze exploration + stair-finding RL task."""

from __future__ import annotations

import numpy as np

from agents.heuristic import revealed_stairs_xy
from environment.game_state import DUNGEON_PTR_ADDR, TILE_COLS, TILE_ROWS
from rl.dungeon_env import MOVE_SETTLE, DungeonEnv

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "MOVE1", "MOVE2", "MOVE3", "MOVE4")
MOVE_ACTION_BASE = 4
_DIR_BTN = (
    ("DOWN", (0, 1)),
    ("RIGHT", (1, 0)),
    ("UP", (0, -1)),
    ("LEFT", (-1, 0)),
)

EXPLORE_REWARD = 1.0
STAIRS_REWARD = 100.0
STEP_PENALTY = -0.1
MODAL_THRESHOLD = 4
MODAL_PENALTY = -2.0
MISS_PENALTY = -3.0
UNSTICK_MAX_A_PRESSES = 12


class MazeEnv(DungeonEnv):
    """Fog-of-war maze explorer: 4 or 8 movement/move actions."""

    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = 16,
        max_steps: int = 600,
        actions: str = "full",
    ) -> None:
        super().__init__(
            state_path,
            rom_path=rom_path,
            core_path=core_path,
            action_repeat=action_repeat,
        )
        self.n_actions = 4 if actions == "movement" else 8
        self.max_steps = max_steps
        self._grid_cache: np.ndarray | None = None

    def _episode_init(self) -> None:
        self._stuck = 0
        self._modal_exits = 0
        self._failed_moves = 0
        self._prev_revealed = 0
        self.revealed = 0
        self.total_walkable = 0
        self._grid_cache = None

    def _after_load(self) -> None:
        self._unstick()
        self._step_off_stairs()
        grid = self._reader.map_grid()
        self._grid_cache = grid
        self.total_walkable = int(np.sum(grid[:, :, 0] == 1))
        self.revealed = self._revealed_walkable_count(grid)
        self._prev_revealed = self.revealed

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        g = self._emu.gamepad
        if action < MOVE_ACTION_BASE:
            btn = ACTIONS[action]
            before = self._reader.read_state()
            before_xy = (before.leader_x, before.leader_y)
            g.press(btn)
            self._emu.run_frames(self.action_repeat)
            g.release_all()
            self._emu.run_frames(self.settle_frames)
            s = self._reader.read_state()
            moved = (s.leader_x, s.leader_y) != before_xy
            if not moved:
                self._emu.run_frames(24)
                s = self._reader.read_state()
                moved = (s.leader_x, s.leader_y) != before_xy
            modal_penalty = 0.0
            if moved:
                self._stuck = 0
            else:
                self._stuck += 1
                if self._stuck >= MODAL_THRESHOLD:
                    self._stuck = 0
                    self._modal_exits += 1
                    g.press("B")
                    self._emu.run_frames(8)
                    g.release_all()
                    self._emu.run_frames(self.settle_frames)
                    modal_penalty = MODAL_PENALTY
        else:
            sb = self._reader.read_state()
            pp_before = sum(sb.move_pps)
            hp_before = sum(e[1] for e in self._reader.enemies())
            self.use_move(action - MOVE_ACTION_BASE)
            self._emu.run_frames(MOVE_SETTLE)
            moved = True
            s = self._reader.read_state()
            pp_after = sum(s.move_pps)
            hp_after = sum(e[1] for e in self._reader.enemies())
            miss = bool(pp_after < pp_before and hp_after >= hp_before)
            modal_penalty = MISS_PENALTY if miss else 0.0
            if miss:
                self._failed_moves += 1
        self.steps += 1

        grid = self._reader.map_grid()
        self._grid_cache = grid
        self.revealed = self._revealed_walkable_count(grid)
        novelty = max(0, self.revealed - self._prev_revealed)
        self._prev_revealed = self.revealed

        on_stairs = bool(s.valid and s.stairs_dist == 0)
        done = bool(
            on_stairs or s.stepped_on_stairs or s.end_floor or self.steps >= self.max_steps
        )
        reward = EXPLORE_REWARD * novelty + (STAIRS_REWARD if on_stairs else 0.0) + modal_penalty
        if not done:
            reward += STEP_PENALTY
        info = {
            "steps": self.steps,
            "modal_exits": self._modal_exits,
            "failed_moves": self._failed_moves,
            "state": s,
            "moved": moved,
            "novelty": novelty,
            "revealed": self.revealed,
            "total_walkable": self.total_walkable,
            "explored_frac": (
                self.revealed / self.total_walkable if self.total_walkable else 0.0
            ),
            "on_stairs": on_stairs,
        }
        self._maybe_publish()
        return self._observe(grid, s), reward, done, info

    def _unstick(self) -> None:
        self.tap_b()
        for _ in range(UNSTICK_MAX_A_PRESSES):
            self.tap("A", hold=8, gap=20)
            dp = self.memory.ptr(DUNGEON_PTR_ADDR)
            if dp and self.memory.ptr(dp + 0xC4):
                return

    def _step_off_stairs(self) -> None:
        s = self._reader.read_state()
        if not (s.valid and s.stairs_dist == 0):
            return
        grid = self._reader.map_grid()
        lx, ly = s.leader_x, s.leader_y
        g = self._emu.gamepad
        for btn, (dx, dy) in _DIR_BTN:
            nx, ny = lx + dx, ly + dy
            if 0 <= nx < TILE_COLS and 0 <= ny < TILE_ROWS:
                if int(grid[ny, nx, 0]) == 1 and not int(grid[ny, nx, 1]):
                    g.press(btn)
                    self._emu.run_frames(self.action_repeat)
                    g.release_all()
                    self._emu.run_frames(self.settle_frames)
                    return

    def _revealed_walkable_count(self, grid: np.ndarray | None = None) -> int:
        if grid is None:
            grid = self._reader.map_grid()
        return int(np.sum((grid[:, :, 0] == 1) & (grid[:, :, 2] == 1)))

    def _observe(self, grid: np.ndarray | None = None, s=None) -> np.ndarray:
        if grid is None:
            grid = self._grid_cache or self._reader.map_grid()
        if s is None:
            s = self._reader.read_state()
        fog_terrain = np.where(grid[:, :, 2] == 1, grid[:, :, 0], 0.0)
        fog_stairs = grid[:, :, 1].copy()  # already 0 on unrevealed tiles
        stairs_rev = 1.0 if revealed_stairs_xy(grid) is not None else 0.0
        scalars = np.asarray(
            [
                float(s.leader_x),
                float(s.leader_y),
                float(s.belly if s.belly is not None else -1),
                float(s.hp if s.hp is not None else -1),
                stairs_rev,
                *[float(p) for p in s.move_pps],
            ],
            dtype=np.float32,
        )
        return np.concatenate([fog_terrain.ravel(), fog_stairs.ravel(), scalars]).astype(
            np.float32
        )
