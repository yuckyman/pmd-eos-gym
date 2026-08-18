"""LootEnv: loot micro-task (RL_SKILL_PLAN §5)."""

from __future__ import annotations

import numpy as np

from rl.dungeon_env import DungeonEnv

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "NO_OP")
NO_OP_ACTION = 4

MONEY_REWARD = 1.0
STEP_PENALTY = 0.5
MAX_STEPS = 20
UNSTICK_B = 3


class LootEnv(DungeonEnv):
    """5 actions, RAM observation, money reward."""

    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        max_steps: int = MAX_STEPS,
    ) -> None:
        super().__init__(state_path, rom_path=rom_path, core_path=core_path)
        self.max_steps = max_steps

    def _episode_init(self) -> None:
        self._money0 = 0
        self._picked = 0
        self._money_gained = 0

    def _after_load(self) -> None:
        self.tap_b(UNSTICK_B)
        state = self._reader.read_state()
        self._money0 = state.money

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        if action < NO_OP_ACTION:
            self.press_dir(ACTIONS[action])
        else:
            self._emu.run_frames(self.action_repeat + self.settle_frames)
        self.steps += 1

        state = self._reader.read_state()
        gained = max(0, state.money - self._money0 - self._money_gained)
        self._money_gained += gained
        if gained:
            self._picked = 1
        done = bool(self._picked or self.steps >= self.max_steps)
        reward = MONEY_REWARD * gained - STEP_PENALTY
        info = {
            "steps": self.steps,
            "state": state,
            "money": state.money,
            "money_gained": self._money_gained,
            "picked": self._picked,
            "item_count": state.item_count,
            "item_dist": state.item_dist,
            "timeout": not self._picked,
        }
        self._maybe_publish()
        return self._observe(), reward, done, info

    def _observe(self) -> np.ndarray:
        s = self._reader.read_state()
        present = s.item_count > 0
        dx = dy = dist = 0
        if present:
            dx = s.item_x - s.leader_x
            dy = s.item_y - s.leader_y
            dist = s.item_dist
        grid = self._reader.map_grid()
        lx, ly = s.leader_x, s.leader_y
        terrain9, item9 = [], []
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                tx, ty = lx + ox, ly + oy
                if 0 <= ty < grid.shape[0] and 0 <= tx < grid.shape[1]:
                    terrain9.append(float(grid[ty, tx, 0]))
                    item9.append(float(grid[ty, tx, 4]))
                else:
                    terrain9.append(-1.0)
                    item9.append(0.0)
        obs = [
            float(s.money),
            float(s.bag_count),
            float(s.facing),
            float(s.item_id),
            float(s.item_qty),
            float(dx),
            float(dy),
            float(dist),
            float(int(s.item_in_front)),
            float(int(s.item_adjacent)),
            float(int(present)),
        ]
        obs += terrain9 + item9
        return np.asarray(obs, dtype=np.float32)
