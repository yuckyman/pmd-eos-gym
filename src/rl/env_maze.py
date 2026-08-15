"""MazeEnv: fog-of-war maze exploration + stair-finding RL task.

The leader explores a dungeon floor under FOG-OF-WAR: the observation only shows
tiles the leader has already revealed (like the in-game map — unrevealed tiles
are zeros). Reward: +1.0 per NEWLY revealed walkable tile (novelty), +100 on
reaching the stairs, -0.1 per step. done = on-stairs (or max_steps).

Savestate note (empirically verified): the provided floor savestates are NOT
immediately playable.
  - floor_1.state: the leader stands ON the stairs with the stairs-menu open ->
    reset does a B x3 kick (close the modal), then steps off the stairs onto the
    first walkable non-stairs neighbor so the episode starts at dist=1.
  - floor_2.state: the leader is in the post-floor-transition state where
    current_active_entity is null (the leader never takes its turn) until the
    entrance dialogue is dismissed -> reset presses A (up to 12x, waiting for
    current_active_entity to become non-null) before handing control to the agent.
  Both kicks are deterministic (same savestate + same inputs => same start).
"""

from __future__ import annotations

import numpy as np

from emulator import Emulator
from environment.game_state import (
    DUNGEON_PTR_ADDR,
    TILE_COLS,
    TILE_ROWS,
    GameStateReader,
)

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "MOVE1", "MOVE2", "MOVE3", "MOVE4")
MOVE_ACTION_BASE = 4
MOVES_COUNT = 4
# button -> (dx, dy) tile offset (grid is [y][x], leader pos is (x, y))
_DIR_BTN = (("DOWN", (0, 1)), ("RIGHT", (1, 0)), ("UP", (0, -1)), ("LEFT", (-1, 0)))
_BTN_DX = {"UP": 0, "DOWN": 0, "LEFT": -1, "RIGHT": 1}
_BTN_DY = {"UP": -1, "DOWN": 1, "LEFT": 0, "RIGHT": 0}

EXPLORE_REWARD = 1.0  # per newly revealed walkable tile
STAIRS_REWARD = 100.0
STEP_PENALTY = -0.1
MODAL_THRESHOLD = 4   # consecutive non-moves before we assume a menu/modal
MODAL_PENALTY = -2.0  # stuck in a menu is unproductive -> penalize
MISS_PENALTY = -3.0    # move used (PP spent) but no enemy damaged -> wasted
MOVE_RANGE_HINT = 4    # enemies within this many tiles count as 'in range'
SETTLE_FRAMES = 12  # current_active_entity is null for ~10f after an action
UNSTICK_B_PRESSES = 3
UNSTICK_MAX_A_PRESSES = 12
# 'use move' macro timings (verified against exp_0300 / floor savestates):
# X (main menu) -> X (Moves modal, D-pad selects) -> X (specific-move modal)
# -> X (use). Cursor persists between uses; wraps past the last existing move.
MOVE_HOLD = 5
MOVE_GAP = 30
MOVE_SETTLE = 100
MOVES_COUNT = 4


class MazeEnv:
    """Gym-ish maze explorer: 4 movement actions, fog-of-war observation."""

    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = 16,
        max_steps: int = 600,
        actions: str = "full",
    ) -> None:
        self.state_path = state_path
        self.n_actions = 4 if actions == "movement" else 8
        self.action_repeat = action_repeat
        self.max_steps = max_steps
        self._rom = rom_path
        self._core = core_path
        self._emu: Emulator | None = None
        self._reader: GameStateReader | None = None
        self._m = None  # MemoryReader (set with the reader)
        self.steps = 0
        self._prev_revealed = 0
        self.revealed = 0  # current episode's revealed-walkable count
        self.total_walkable = 0  # static per floor (terrain==1 count)
        self._move_cursor = 0  # Moves-modal cursor (see use_move)

    # -- lifecycle -----------------------------------------------------

    def reset(self) -> np.ndarray:
        if self._emu is None:
            emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
            emu.__enter__()
            self._emu = emu
        with open(self.state_path, "rb") as fh:
            self._emu.load_state(fh.read())
        self._emu.run_frames(8)  # >=5 frames before the leader is ready
        self._reader = GameStateReader(self._emu.memory)
        self._m = self._emu.memory
        self.steps = 0
        self._stuck = 0
        self._modal_exits = 0
        self._failed_moves = 0
        self._move_cursor = 0  # fresh savestate => menu cursor back at move 1
        self._unstick()
        self._step_off_stairs()
        grid = self._reader.map_grid()
        self.total_walkable = int(np.sum(grid[:, :, 0] == 1))
        self.revealed = self._revealed_walkable_count(grid)
        self._prev_revealed = self.revealed
        return self._observe(grid)

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        g = self._emu.gamepad
        if action < MOVE_ACTION_BASE:
            btn = ACTIONS[action]
            before = (self._reader.read_state().leader_x, self._reader.read_state().leader_y)
            g.press(btn)
            self._emu.run_frames(self.action_repeat)
            g.release_all()
            self._emu.run_frames(SETTLE_FRAMES)
            moved = True  # refined below
            s = self._reader.read_state()
            moved = (s.leader_x, s.leader_y) != before
            if not moved:
                # already_acted freeze guard: a press that doesn't register can
                # leave the leader stuck (already_acted=1). Give the turn extra
                # settle frames so it completes, then re-check.
                self._emu.run_frames(24)
                s = self._reader.read_state()
                moved = (s.leader_x, s.leader_y) != before
            modal_penalty = 0.0
            if moved:
                self._stuck = 0
            else:
                self._stuck += 1
                if self._stuck >= MODAL_THRESHOLD:
                    # Leader frozen => almost certainly inside a menu/modal (e.g. the
                    # X move-switching menu). Exit it with B and penalize — time in
                    # menus is unproductive for exploring the dungeon.
                    self._stuck = 0
                    self._modal_exits += 1
                    g.press("B"); self._emu.run_frames(8); g.release_all()
                    self._emu.run_frames(SETTLE_FRAMES)
                    modal_penalty = MODAL_PENALTY
        else:
            # move action: detect a FAILED move = PP spent but no enemy damaged
            sb = self._reader.read_state()
            pp_before = sum(sb.move_pps)
            hp_before = sum(e[1] for e in self._reader.enemies())
            self.use_move(action - MOVE_ACTION_BASE)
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
        self.revealed = self._revealed_walkable_count(grid)
        novelty = max(0, self.revealed - self._prev_revealed)
        self._prev_revealed = self.revealed

        on_stairs = bool(s.valid and s.stairs_dist == 0)
        done = bool(on_stairs or s.stepped_on_stairs or s.end_floor
                    or self.steps >= self.max_steps)
        reward = (EXPLORE_REWARD * novelty + (STAIRS_REWARD if on_stairs else 0.0)
                  + modal_penalty)
        if not done:
            reward += STEP_PENALTY  # STEP_PENALTY is -0.1
        obs = self._observe(grid, s)
        info = {
            "steps": self.steps,
            "modal_exits": self._modal_exits,
            "failed_moves": self._failed_moves,
            "state": s,
            "moved": moved,
            "novelty": novelty,
            "revealed": self.revealed,
            "total_walkable": self.total_walkable,
            "explored_frac": (self.revealed / self.total_walkable
                              if self.total_walkable else 0.0),
            "on_stairs": on_stairs,
        }
        return obs, reward, done, info

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None

    def frame(self):
        """Current framebuffer as a PIL image (optional, for later rendering)."""
        return self._emu.frame_image() if self._emu else None

    # -- reset helpers ---------------------------------------------------

    def _unstick(self) -> None:
        """Make the leader controllable at episode start.

        B x3 closes any open modal (floor_1's stairs menu); then A is pressed
        (up to UNSTICK_MAX_A_PRESSES) to dismiss the post-transition entrance
        dialogue (floor_2) until current_active_entity becomes non-null, i.e.
        the leader is taking its turn.
        """
        g = self._emu.gamepad

        def tap(btn: str, hold: int = 8, gap: int = 15) -> None:
            g.press(btn)
            self._emu.run_frames(hold)
            g.release_all()
            self._emu.run_frames(gap)

        for _ in range(UNSTICK_B_PRESSES):
            tap("B")
        for _ in range(UNSTICK_MAX_A_PRESSES):
            tap("A", hold=8, gap=20)
            dp = self._m.ptr(DUNGEON_PTR_ADDR)
            if dp and self._m.ptr(dp + 0xC4):
                return

    def _step_off_stairs(self) -> None:
        """If the leader starts ON the stairs (floor_1), step onto the first
        walkable non-stairs neighbor so the episode isn't instantly done."""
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
                    self._emu.run_frames(SETTLE_FRAMES)
                    return

    def use_move(self, n: int) -> None:
        """Use move index n (0..3) via the X x4 menu macro (no shortcut).

        Verified: X opens main menu -> Moves modal -> specific-move modal ->
        use; D-pad DOWN on the Moves modal selects the next move; the cursor
        persists across uses and wraps past the last existing move, so the
        env tracks it and presses (n - cursor) mod n_existing DOWNs.
        """
        s = self._reader.read_state()
        n_existing = sum(1 for mid in s.move_ids if mid != 0)
        if n_existing == 0 or n >= n_existing:
            return  # no such move: no-op
        g = self._emu.gamepad

        def tap(btn: str) -> None:
            g.press(btn)
            self._emu.run_frames(MOVE_HOLD)
            g.release_all()
            self._emu.run_frames(MOVE_GAP)

        ndowns = (n - self._move_cursor) % n_existing
        tap("X")
        tap("X")
        for _ in range(ndowns):
            tap("DOWN")
        tap("X")
        tap("X")
        self._emu.run_frames(MOVE_SETTLE)
        self._move_cursor = n  # step() accounts the turn

    # -- observation ------------------------------------------------------

    def _revealed_walkable_count(self, grid: np.ndarray | None = None) -> int:
        if grid is None:
            grid = self._reader.map_grid()
        return int(np.sum((grid[:, :, 0] == 1) & (grid[:, :, 2] == 1)))

    def _observe(self, grid: np.ndarray | None = None, s=None) -> np.ndarray:
        """Fog-of-war observation vector.

        Layout: [fog_terrain (32x56), fog_stairs (32x56),
                 leader_x, leader_y, belly, hp, stairs_revealed,
                 move_pp x4]  -- unrevealed grid cells are 0.
        """
        if grid is None:
            grid = self._reader.map_grid()
        if s is None:
            s = self._reader.read_state()
        fog_terrain = np.where(grid[:, :, 2] == 1, grid[:, :, 0], 0.0)
        fog_stairs = np.where(grid[:, :, 2] == 1, grid[:, :, 1], 0.0)
        sx, sy = s.stairs_x, s.stairs_y
        stairs_rev = 0.0
        if 0 <= sx < TILE_COLS and 0 <= sy < TILE_ROWS:
            stairs_rev = float(grid[sy, sx, 2])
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
        return np.concatenate(
            [fog_terrain.ravel(), fog_stairs.ravel(), scalars]
        ).astype(np.float32)
