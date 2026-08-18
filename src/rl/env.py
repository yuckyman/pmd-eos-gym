"""ReachStairsEnv: dungeon navigation + combat RL task (legacy combined skill)."""

from __future__ import annotations

import numpy as np

from rl.dungeon_env import (
    MOVES_COUNT,
    MOVE_ACTION_BASE,
    TURN_ACTION_BASE,
    TURN_ACTION_DIR,
    TURN_SETTLE,
    DungeonEnv,
)

ACTIONS = (
    "UP", "DOWN", "LEFT", "RIGHT",
    "MOVE1", "MOVE2", "MOVE3", "MOVE4",
    "TURN_UP", "TURN_DOWN", "TURN_LEFT", "TURN_RIGHT",
)
GRID_W = 32
GRID_H = 16
STAIRS_REWARD = 100.0
KILL_REWARD = 50.0
DAMAGE_PENALTY = 2.0
DEFEAT_REWARD = -100.0
STEP_PENALTY = -1.0
MAX_STEPS = 200


class ReachStairsEnv(DungeonEnv):
    """Compact RAM obs + stairs/combat reward (tabular Q baseline)."""

    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = 16,
    ) -> None:
        super().__init__(
            state_path,
            rom_path=rom_path,
            core_path=core_path,
            action_repeat=action_repeat,
        )

    def _episode_init(self) -> None:
        self._prev_leader_hp: int | None = None
        self._damage_taken = 0

    def _after_load(self) -> None:
        state = self._reader.read_state()
        self._prev_leader_hp = state.hp

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        btn = ACTIONS[action]
        if action < MOVE_ACTION_BASE:
            self.press_dir(btn)
        elif action < TURN_ACTION_BASE:
            self.use_move(action - MOVE_ACTION_BASE)
            self.settle_move_animation()
        else:
            self.turn_to(TURN_ACTION_DIR[action - TURN_ACTION_BASE])
            self._emu.run_frames(TURN_SETTLE)
        self.steps += 1

        state = self._reader.read_state()
        on_stairs = state.valid and state.stairs_dist == 0
        defeated = state.hp is not None and state.hp <= 0
        done = bool(state.stepped_on_stairs or state.end_floor or on_stairs or defeated)

        new_kills = self.detect_kills(self._reader.enemies())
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
        info = {
            "steps": self.steps,
            "state": state,
            "kills": self._kills,
            "damage_taken": self._damage_taken,
            "new_kills": new_kills,
            "dmg": dmg,
        }
        self._maybe_publish()
        return self._observe(), reward, done, info

    def _observe(self) -> np.ndarray:
        s = self._reader.read_state()
        x = min(max(s.leader_x, 0), GRID_W - 1)
        y = min(max(s.leader_y, 0), GRID_H - 1)
        obs = [
            x,
            y,
            s.facing,
            s.enemy_hp,
            s.enemy_dist,
            int(s.enemy_in_front),
            int(s.enemy_adjacent),
        ]
        for i in range(MOVES_COUNT):
            obs += [s.move_ids[i], s.move_pps[i], int(s.move_usable[i])]
        return np.asarray(obs, dtype=np.int32)
