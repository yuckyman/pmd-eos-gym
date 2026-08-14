"""ReachStairsEnv: dungeon navigation + combat RL task.

The leader navigates to the stairs tile and may fight enemies. Observation =
RAM-derived leader position, facing, PP-aware move state, and nearest-enemy
summary (no pixels!). Reward = +100 on stepping on the stairs, +50 per enemy
fainted, -2 per HP the leader loses, -100 if the leader faints, -1 per step.
Episodes reset from an in-dungeon savestate (deterministic, ~250 emu-fps =>
hundreds of rollouts per minute on weak CPUs).

This is deliberately the *simplest* environment that proves the methodology:
compact RAM state + shaped sparse reward + tabular learning, runnable on $30
hardware.
"""

from __future__ import annotations

import numpy as np

from emulator import Emulator
from environment.game_state import GameStateReader

ACTIONS = (
    "UP", "DOWN", "LEFT", "RIGHT",  # 0-3: movement
    "MOVE1", "MOVE2", "MOVE3", "MOVE4",  # 4-7: use-move macros
    "TURN_UP", "TURN_DOWN", "TURN_LEFT", "TURN_RIGHT",  # 8-11: face a direction (free action)
)
MOVE_ACTION_BASE = 4
TURN_ACTION_BASE = 8
# dir index (DOWN=0 RIGHT=1 UP=2 LEFT=3) -> button name
DIR_BTN = ("DOWN", "RIGHT", "UP", "LEFT")
# TURN_UP, TURN_DOWN, TURN_LEFT, TURN_RIGHT -> dir index (fixes the
# mismatch between the action-name order and the dir-index order)
TURN_ACTION_DIR = (2, 0, 3, 1)
GRID_W = 32
GRID_H = 16
STAIRS_REWARD = 100.0
KILL_REWARD = 50.0
DAMAGE_PENALTY = 2.0
DEFEAT_REWARD = -100.0
STEP_PENALTY = -1.0
MAX_STEPS = 200
# Env-scripted 'use move' macro timings (verified against exp_0300): the game
# has NO shortcut for moves; X opens main menu -> Moves modal -> specific-move
# modal -> use. D-pad DOWN at the Moves modal (before the 3rd X) selects the
# next move, so move N+1 needs N DOWN presses: X X (DOWN x N) X X.
MOVE_HOLD = 5  # frames the button is held
MOVE_GAP = 30  # frames waited after each press (menu settle)
MOVE_SETTLE = 100  # extra frames after the 4th X: current_active_entity points at the
#   enemy during the attack animation (~20-80f) and returns to the leader ~+90f;
#   this settle lets the post-step read see the leader (and its post-damage HP).
MOVES_COUNT = 4
# Turn macro (verified): holding START shows the directional grid; pressing a
# direction while it's up turns the leader in place WITHOUT moving and WITHOUT
# consuming a turn (enemies don't act). Facing is read from entity+0xB0 anim id.
TURN_START_HOLD = 8  # frames START held before the direction press
TURN_DIR_HOLD = 8  # frames the direction is held while START is held
TURN_SETTLE = 20  # settle after release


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
        # combat bookkeeping (per-episode)
        self._prev_leader_hp: int | None = None
        self._fainted: set[int] = set()  # enemy entity addrs already credited
        self._kills = 0
        self._damage_taken = 0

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
        state = self._reader.read_state()
        self._prev_leader_hp = state.hp
        self._fainted = set()
        self._kills = 0
        self._damage_taken = 0
        return self._observe()

    def frame(self) -> Image.Image | None:
        """Current framebuffer as a PIL image (for the renderer)."""
        return self._emu.frame_image() if self._emu else None

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        btn = ACTIONS[action]
        g = self._emu.gamepad
        if action < MOVE_ACTION_BASE:
            # movement: hold the direction for a full dungeon turn
            g.press(btn)
            self._emu.run_frames(self.action_repeat)
            g.release_all()
            # current_active_entity is null for ~10 frames after an action; settle
            # before reading state so the observation never reports (0,0).
            self._emu.run_frames(12)
        elif action < TURN_ACTION_BASE:
            # MOVE1..MOVE4: scripted menu macro (no in-game shortcut exists)
            self._use_move(action - MOVE_ACTION_BASE)
            # Fainted enemies despawn from the active list quickly; sample HP
            # during the settle so the hp->0 transition is caught.
            for _ in range(MOVE_SETTLE // 12):
                self._emu.run_frames(12)
                self._detect_kills(self._reader.enemies())
            self._emu.run_frames(MOVE_SETTLE % 12)
        else:
            # TURN_*: free action, hold START + press the facing direction
            self._turn_to(TURN_ACTION_DIR[action - TURN_ACTION_BASE])
            self._emu.run_frames(TURN_SETTLE)
        self.steps += 1

        state = self._reader.read_state()
        # The stepped_on_stairs flag doesn't persist (it clears the same frame),
        # so terminate when the leader's position equals the stairs position.
        on_stairs = state.valid and state.stairs_dist == 0
        defeated = state.hp is not None and state.hp <= 0
        done = bool(state.stepped_on_stairs or state.end_floor or on_stairs or defeated)

        # --- combat reward (elegant: reward eliminating, penalize getting hit) ---
        # kills: enemy entity addrs whose hp dropped to 0 since the last step
        new_kills = self._detect_kills(self._reader.enemies())
        # damage taken: leader hp drop since the last step
        dmg = 0
        if state.hp is not None and self._prev_leader_hp is not None:
            dmg = max(0, self._prev_leader_hp - state.hp)
        self._damage_taken += dmg
        self._prev_leader_hp = state.hp

        reward = STEP_PENALTY + KILL_REWARD * new_kills - DAMAGE_PENALTY * dmg
        if defeated:
            reward += DEFEAT_REWARD
        elif done:
            reward += STAIRS_REWARD
        obs = self._observe()
        info = {"steps": self.steps, "state": state, "kills": self._kills,
                "damage_taken": self._damage_taken, "new_kills": new_kills,
                "dmg": dmg}
        return obs, reward, done, info

    def _detect_kills(self, scan) -> int:
        """Credit kills for enemy entities with hp<=0 that weren't credited yet.
        Returns the number of new kills."""
        new = 0
        for addr, hp, _x, _y in scan:
            if hp <= 0 and addr not in self._fainted:
                self._fainted.add(addr)
                new += 1
        self._kills += new
        return new

    def _turn_to(self, d: int) -> None:
        """Face direction index ``d`` (DOWN=0 RIGHT=1 UP=2 LEFT=3) in place.

        Hold START to bring up the directional grid, press the direction, then
        release. Turning does NOT move the leader and does NOT consume a turn
        (enemies don't act). Verified: entity animation id (facing) changes and
        the enemy positions are unchanged.
        """
        g = self._emu.gamepad
        g.press("START")
        self._emu.run_frames(TURN_START_HOLD)
        g.press(DIR_BTN[d])
        self._emu.run_frames(TURN_DIR_HOLD)
        g.release_all()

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
        """Compact RAM observation (int32):

        [x, y, facing, enemy_hp, enemy_dist, enemy_in_front, enemy_adjacent,
         (move_id, pp, usable) x4]
        """
        s = self._reader.read_state()
        x = min(max(s.leader_x, 0), GRID_W - 1)
        y = min(max(s.leader_y, 0), GRID_H - 1)
        obs = [x, y, s.facing, s.enemy_hp, s.enemy_dist,
               int(s.enemy_in_front), int(s.enemy_adjacent)]
        for i in range(MOVES_COUNT):
            obs += [s.move_ids[i], s.move_pps[i], int(s.move_usable[i])]
        return np.asarray(obs, dtype=np.int32)

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
