"""CombatEnv: combat micro-task (RL_SKILL_PLAN §4)."""

from __future__ import annotations

import numpy as np

from agents.combat import (
    ACTIONS,
    ATTACK_ACTION,
    MOVE_ACTION_BASE,
    TURN_ACTION_BASE,
    TURN_ACTION_DIR,
)
from environment.game_state import DIR_STEP
from rl.dungeon_env import (
    MOVES_COUNT,
    TURN_SETTLE,
    DungeonEnv,
)

DAMAGE_REWARD = 1.0
DEFEAT_REWARD = 50.0
HP_PENALTY = 2.0
WASTED_MOVE_PENALTY = 3.0
STEP_PENALTY = 0.5
DEFEAT_LEADER = -100.0
MAX_STEPS = 40


class CombatEnv(DungeonEnv):
    """14 actions (d-pad, MOVE1–4 if PP>0, turns, A, no-op), RAM obs, combat reward."""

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
        self._prev_leader_hp: int | None = None
        self._damage_dealt = 0
        self._damage_taken = 0
        self._moves_used = 0
        self._wasted_moves = 0
        self._enemy_hp0 = 0
        self._enemy_hp_last = 0

    def _after_load(self) -> None:
        state = self._reader.read_state()
        self._prev_leader_hp = state.hp
        self._enemy_hp0 = state.enemy_hp if state.enemy_count else 0
        self._enemy_hp_last = self._enemy_hp0

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        settle_kills = 0
        named_ok = False
        if action < MOVE_ACTION_BASE:
            self.press_dir(ACTIONS[action])
        elif action < TURN_ACTION_BASE:
            slot = action - MOVE_ACTION_BASE
            st = self._reader.read_state()
            named_ok = bool(st.move_usable[slot])
            if named_ok:
                self.use_move(slot)
                settle_kills = self.settle_move_animation()
            else:
                # never open the X-menu for a 0-PP / missing slot
                self._emu.run_frames(self.action_repeat + self.settle_frames)
        elif action < ATTACK_ACTION:
            self.turn_to(TURN_ACTION_DIR[action - TURN_ACTION_BASE])
            self._emu.run_frames(TURN_SETTLE)
        elif action == ATTACK_ACTION:
            self.tap("A", hold=8, gap=16)
            settle_kills = self.settle_move_animation()
        else:
            self._emu.run_frames(self.action_repeat + self.settle_frames)
        self.steps += 1

        state = self._reader.read_state()
        enemy_hp_before = self._enemy_hp_last
        es = self._reader.enemies()
        enemy_hp_after = min((e[1] for e in es), default=0)
        new_kills = settle_kills + self.detect_kills(es)
        dmg_dealt = 0
        if enemy_hp_before is not None:
            if new_kills:
                dmg_dealt = max(0, enemy_hp_before)
            elif es:
                dmg_dealt = max(0, enemy_hp_before - enemy_hp_after)
        self._damage_dealt += dmg_dealt
        wasted = 0.0
        if named_ok:
            self._moves_used += 1
            if dmg_dealt == 0 and new_kills == 0:
                self._wasted_moves += 1
                wasted = WASTED_MOVE_PENALTY
        dmg_taken = 0
        if state.hp is not None and self._prev_leader_hp is not None:
            dmg_taken = max(0, self._prev_leader_hp - state.hp)
        self._damage_taken += dmg_taken
        self._prev_leader_hp = state.hp

        defeated = state.hp is not None and state.hp <= 0
        done = bool(defeated or self._kills > 0 or self.steps >= self.max_steps)
        reward = (
            DAMAGE_REWARD * dmg_dealt + DEFEAT_REWARD * new_kills
            - HP_PENALTY * dmg_taken - wasted - STEP_PENALTY
        )
        if defeated:
            reward += DEFEAT_LEADER

        self._enemy_hp_last = enemy_hp_after
        info = {
            "steps": self.steps,
            "state": state,
            "kills": self._kills,
            "damage_dealt": self._damage_dealt,
            "damage_taken": self._damage_taken,
            "moves_used": self._moves_used,
            "wasted_moves": self._wasted_moves,
            "dmg_dealt": dmg_dealt,
            "dmg_taken": dmg_taken,
            "enemy_hp": enemy_hp_after,
            "defeated": defeated,
            "timeout": not (defeated or self._kills > 0),
            "hp": state.hp,
        }
        self._maybe_publish()
        return self._observe(), reward, done, info

    def _observe(self) -> np.ndarray:
        s = self._reader.read_state()
        hp = s.hp if s.hp is not None else -1
        max_hp = s.max_hp if s.max_hp is not None else 33
        belly = s.belly if s.belly is not None else -1
        max_belly = s.max_belly if s.max_belly is not None else -1
        enemy_hp = enemy_dist = enemy_dx = enemy_dy = 0
        in_front = adjacent = False
        if s.enemy_count:
            es = self._reader.enemies()
            lx, ly = s.leader_x, s.leader_y

            def key(e):
                return abs(e[2] - lx) + abs(e[3] - ly)

            nearest = min(es, key=key)
            enemy_hp = nearest[1]
            enemy_dist = key(nearest)
            enemy_dx = nearest[2] - lx
            enemy_dy = nearest[3] - ly
            if 0 <= s.facing < 4:
                fx, fy = DIR_STEP[s.facing]
                in_front = (nearest[2], nearest[3]) == (lx + fx, ly + fy)
            adjacent = enemy_dist == 1
        grid = self._reader.map_grid()
        lx, ly = s.leader_x, s.leader_y
        es_tiles = {(e[2], e[3]) for e in self._reader.enemies()}
        terrain9, enemy9 = [], []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tx, ty = lx + dx, ly + dy
                if 0 <= ty < grid.shape[0] and 0 <= tx < grid.shape[1]:
                    terrain9.append(float(grid[ty, tx, 0]))
                    enemy9.append(1.0 if (tx, ty) in es_tiles else 0.0)
                else:
                    terrain9.append(-1.0)
                    enemy9.append(0.0)
        obs = [float(hp), float(max_hp), float(belly), float(max_belly)]
        for i in range(MOVES_COUNT):
            obs += [
                float(s.move_ids[i]),
                float(s.move_pps[i]),
                float(int(s.move_usable[i])),
            ]
        obs += [
            float(s.facing),
            float(s.enemy_count),
            float(enemy_hp),
            float(enemy_dist),
            float(enemy_dx),
            float(enemy_dy),
            float(int(in_front)),
            float(int(adjacent)),
        ]
        obs += terrain9 + enemy9
        return np.asarray(obs, dtype=np.float32)
