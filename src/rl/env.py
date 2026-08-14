"""ReachStairsEnv: the first RL task.

The leader must navigate to the stairs tile. Observation = RAM-derived
discretized leader position (no pixels!). Reward = +100 on stepping on the
stairs, -1 per step otherwise. Episodes reset from an in-dungeon savestate
(deterministic, ~250 emu-fps => hundreds of rollouts per minute on weak CPUs).

This is deliberately the *simplest* environment that proves the methodology:
compact RAM state + sparse reward + tabular learning, runnable on $30 hardware.
"""

from __future__ import annotations

import numpy as np

from emulator import Emulator
from environment.game_state import GameStateReader

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "MOVE1", "MOVE2", "MOVE3", "MOVE4")
GRID_W = 32
GRID_H = 16
STAIRS_REWARD = 100.0
STEP_PENALTY = -1.0
MAX_STEPS = 200
# Env-scripted 'use move' macro timings (verified against exp_0300): the game
# has NO shortcut for moves; X opens main menu -> Moves modal -> specific-move
# modal -> use. D-pad DOWN at the Moves modal (before the 3rd X) selects the
# next move, so move N+1 needs N DOWN presses: X X (DOWN x N) X X.
MOVE_HOLD = 5  # frames the button is held
MOVE_GAP = 30  # frames waited after each press (menu settle)
MOVE_SETTLE = 60  # extra frames after the 4th X for the attack to resolve
MOVES_COUNT = 4


class ReachStairsEnv:
    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = 16,
    ) -> None:
        """action_repeat=16 frames = one dungeon turn (a shorter hold can skip the move)."""
        self.state_path = state_path
        self.action_repeat = action_repeat
        self._rom = rom_path
        self._core = core_path
        self._emu: Emulator | None = None
        self._reader: GameStateReader | None = None
        self.steps = 0
        # Index (0-based) of the move the Moves-modal cursor currently sits on.
        # The game remembers the last-used move here, so macros must navigate
        # RELATIVE to it (verified empirically: wraps past the last move).
        self._move_cursor = 0

    def reset(self):
        if self._emu is None:
            emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
            emu.__enter__()
            self._emu = emu
        # Reuse the emulator: a fresh savestate load resets the world without
        # paying session-init cost every episode. 8 settle frames: the dungeon
        # needs >=5 frames after load before it accepts menu (X) input.
        with open(self.state_path, "rb") as fh:
            self._emu.load_state(fh.read())
        self._emu.run_frames(8)
        self._reader = GameStateReader(self._emu.memory)
        self.steps = 0
        self._move_cursor = 0  # fresh savestate => menu cursor back at move 1
        return self._observe()

    def frame(self) -> Image.Image | None:
        """Current framebuffer as a PIL image (for the renderer)."""
        return self._emu.frame_image() if self._emu else None

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        btn = ACTIONS[action]
        g = self._emu.gamepad
        if action < 4:
            # movement: hold the direction for a full dungeon turn
            g.press(btn)
            self._emu.run_frames(self.action_repeat)
            g.release_all()
            # current_active_entity is null for ~10 frames after an action; settle
            # before reading state so the observation never reports (0,0).
            self._emu.run_frames(12)
        else:
            # MOVE1..MOVE4: scripted menu macro (no in-game shortcut exists)
            self._use_move(action - 4)
            self._emu.run_frames(MOVE_SETTLE)
        self.steps += 1

        state = self._reader.read_state()
        # The stepped_on_stairs flag doesn't persist (it clears the same frame),
        # so terminate when the leader's position equals the stairs position.
        on_stairs = state.valid and state.stairs_dist == 0
        done = bool(state.stepped_on_stairs or state.end_floor or on_stairs)
        reward = STAIRS_REWARD if done else STEP_PENALTY
        obs = self._observe()
        return obs, reward, done, {"steps": self.steps, "state": state}

    def _use_move(self, n: int) -> None:
        """Env-scripted macro to use move index ``n`` (0..3).

        The game has NO shortcut: X opens main menu -> Moves modal ->
        specific-move modal -> use. D-pad DOWN on the Moves modal selects the
        next move. The cursor PERSISTS across uses (it sits on the last-used
        move and wraps to the top past the last existing move), so the env
        tracks it and presses a relative number of DOWNs:
            ndowns = (n - cursor) mod n_existing
        If move ``n`` doesn't exist (e.g. MOVE4 for a 3-move leader), the macro
        is a no-op instead of wrapping onto a real move.
        """
        state = self._reader.read_state()
        n_existing = sum(1 for mid in state.move_ids if mid != 0)
        if n_existing == 0 or n >= n_existing:
            return  # no such move: no-op
        g = self._emu.gamepad

        def tap(btn: str) -> None:
            g.press(btn)
            self._emu.run_frames(MOVE_HOLD)
            g.release_all()
            self._emu.run_frames(MOVE_GAP)

        ndowns = (n - self._move_cursor) % n_existing
        tap("X")  # main menu
        tap("X")  # Moves modal (D-pad selects the move here)
        for _ in range(ndowns):
            tap("DOWN")
        tap("X")  # specific-move modal
        tap("X")  # use the move
        self._move_cursor = n

    def _observe(self) -> np.ndarray:
        """Discretized leader position + PP-aware move state.

        Layout: [x, y, (move_id, pp, usable) x4] (int32).
        """
        s = self._reader.read_state()
        x = min(max(s.leader_x, 0), GRID_W - 1)
        y = min(max(s.leader_y, 0), GRID_H - 1)
        obs = [x, y]
        for i in range(MOVES_COUNT):
            obs += [s.move_ids[i], s.move_pps[i], int(s.move_usable[i])]
        return np.asarray(obs, dtype=np.int32)

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
