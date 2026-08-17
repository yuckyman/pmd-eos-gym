"""LootEnv: the loot micro-task (RL_SKILL_PLAN §5).

Isolates pickup. Episode starts from tests/scr/loot_ready.state: leader at
(21,24) facing LEFT, a POKÉ (id 183, qty code 11 → 37 money) on the floor
one tile DOWN at (21,25). A second POKÉ sits at (2,20) (qty 9) — unreachable
in MAX_STEPS=20, so it only shows up as item_count=2. Pickup is automatic
on ENTERING the tile (no bag menu). POKÉ never enters the bag — MONEY_CARRIED
jumps 0→37 and the adjacent tile.object clears.

Walk-to-meet, no teleports. Fresh-load contract (dev/verify_loot_state.py):
  DOWN hold 16f + settle 12f (8f hold does NOT register). B x3 is harmless
  and does not consume the item; current_active_entity is already non-null.

Observation (RAM, no pixels):
  [money, bag_count, facing,
   nearest floor item: id, qty, dx, dy, dist, in_front, adjacent, present,
   3x3 terrain, 3x3 item-presence via tile.object]

Actions (5): UP/DOWN/LEFT/RIGHT (0-3), NO_OP (4).
  Pickup = walk onto the item tile. There is no separate pickup button.

Reward: +money gained, small per-step cost. done = item gone or max_steps.
Success: value collected vs random / no-op. always-DOWN is the trivial
heuristic (Tackle-spam analogue) — this state is adjacent POKÉ only.

Known hole: a single money item, auto-pickup, skip has no competing value.
A berry / skip-worthy item (or multiple items) is the real no-trivial-rule
test, same way off-column combat is.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from emulator import Emulator
from environment.game_state import GameStateReader

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "NO_OP")
NO_OP_ACTION = 4

MONEY_REWARD = 1.0     # per poké picked up
STEP_PENALTY = 0.5     # per step
MAX_STEPS = 20
ACTION_REPEAT = 16     # verified dungeon-turn hold (8f is too short on load)
SETTLE_FRAMES = 12
UNSTICK_B = 3


class LootEnv:
    """Gym-ish loot micro-task: 5 actions, RAM observation, money reward."""

    def __init__(
        self,
        state_path: str,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.state_path = state_path
        self.max_steps = max_steps
        self._rom = rom_path
        self._core = core_path
        self._emu: Emulator | None = None
        self._reader: GameStateReader | None = None
        self.steps = 0
        self._money0 = 0
        self._picked = 0
        self._money_gained = 0

    def reset(self) -> np.ndarray:
        if self._emu is None:
            emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
            emu.__enter__()
            self._emu = emu
        with open(self.state_path, "rb") as fh:
            self._emu.load_state(fh.read())
        self._emu.run_frames(8)
        self._reader = GameStateReader(self._emu.memory)
        g = self._emu.gamepad
        for _ in range(UNSTICK_B):
            g.press("B")
            self._emu.run_frames(8)
            g.release_all()
            self._emu.run_frames(15)
        self.steps = 0
        state = self._reader.read_state()
        self._money0 = state.money
        self._picked = 0
        self._money_gained = 0
        self._push_live()
        return self._observe()

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        g = self._emu.gamepad
        if action < NO_OP_ACTION:
            g.press(ACTIONS[action])
            self._emu.run_frames(ACTION_REPEAT)
            g.release_all()
            self._emu.run_frames(SETTLE_FRAMES)
        else:
            self._emu.run_frames(ACTION_REPEAT + SETTLE_FRAMES)
        self.steps += 1

        state = self._reader.read_state()
        gained = max(0, state.money - self._money0 - self._money_gained)
        self._money_gained += gained
        if gained:
            self._picked = 1
        done = bool(self._picked or self.steps >= self.max_steps)
        reward = MONEY_REWARD * gained - STEP_PENALTY
        obs = self._observe()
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
        self._push_live()
        return obs, reward, done, info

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
            float(s.money), float(s.bag_count), float(s.facing),
            float(s.item_id), float(s.item_qty),
            float(dx), float(dy), float(dist),
            float(int(s.item_in_front)), float(int(s.item_adjacent)),
            float(int(present)),
        ]
        obs += terrain9 + item9
        return np.asarray(obs, dtype=np.float32)

    def frame(self) -> Image.Image | None:
        return self._emu.frame_image() if self._emu else None

    def _push_live(self) -> None:
        from rl.live_view import publish_env
        publish_env(self)

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
