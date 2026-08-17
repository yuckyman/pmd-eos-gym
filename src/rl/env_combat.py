"""CombatEnv: the combat micro-task (first RL target per RL_SKILL_PLAN §4).

Isolates the combat skill. Episode starts from tests/scr/combat_ready.state:
the leader (Riolu, hp 33) stands at (19,15) facing DOWN, with a single enemy
(Shinx, hp 10) adjacent and directly in front at (19,16). The enemy acts on
its own turns (moves around, attacks back), so the agent must learn to:

  - face the enemy (TURN_*) and attack with the right move (MOVE1 Tackle =
    damage; MOVE2 Leer = status, no damage; MOVE3 Quick Attack = small damage,
    reach 2; MOVE4 = empty, no-op),
  - preserve HP (retreat / avoid wasting turns),
  - finish the fight (defeat = +bonus).

Observation (RAM-derived, no pixels — budget-hardware friendly):
  [hp, max_hp, belly, max_belly,
   move_id x4, move_pp x4, move_usable x4,
   facing, enemy_count,
   nearest enemy: hp, dist, dx, dy, in_front, adjacent,
   3x3 terrain around leader, 3x3 enemy-presence around leader]

Actions (13):
  UP/DOWN/LEFT/RIGHT (0-3), MOVE1..MOVE4 (4-7), TURN_UP/DOWN/LEFT/RIGHT (8-11),
  NO_OP (12).

Reward: +damage dealt, +defeat bonus, -HP lost, -wasted move (PP spent, no
damage), small per-step cost, -100 on defeat. Success measure: damage-per-turn
and HP preservation vs random/no-op baselines.

Move macro timings and the turn (START+direction) free-action macro are the
verified values from docs/attack-moves.md.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from emulator import Emulator
from environment.game_state import DIR_STEP, GameStateReader

ACTIONS = (
    "UP", "DOWN", "LEFT", "RIGHT",  # 0-3: movement
    "MOVE1", "MOVE2", "MOVE3", "MOVE4",  # 4-7: use-move macros
    "TURN_UP", "TURN_DOWN", "TURN_LEFT", "TURN_RIGHT",  # 8-11: free re-aim
    "NO_OP",  # 12: wait (enemy acts)
)
MOVEMENT_COUNT = 4
MOVE_ACTION_BASE = 4
TURN_ACTION_BASE = 8
NO_OP_ACTION = 12
MOVES_COUNT = 4
# dir index (DOWN=0 RIGHT=1 UP=2 LEFT=3) -> button name
DIR_BTN = ("DOWN", "RIGHT", "UP", "LEFT")
# TURN_UP, TURN_DOWN, TURN_LEFT, TURN_RIGHT -> dir index (fixes the mismatch
# between action-name order and dir-index order)
TURN_ACTION_DIR = (2, 0, 3, 1)

DAMAGE_REWARD = 1.0      # per HP of damage dealt (scaled: +2 per Tackle hit)
DEFEAT_REWARD = 50.0     # enemy fainted
HP_PENALTY = 2.0         # per HP the leader loses
WASTED_MOVE_PENALTY = 3.0  # PP spent but no enemy damaged
STEP_PENALTY = 0.5       # per step (turn)
DEFEAT_LEADER = -100.0   # leader faints

MAX_STEPS = 40
# 'use move' macro timings (verified, docs/attack-moves.md)
MOVE_HOLD = 5
MOVE_GAP = 30
MOVE_SETTLE = 100
# turn macro (verified free action: START+direction, no enemy turn)
TURN_START_HOLD = 8
TURN_DIR_HOLD = 8
TURN_SETTLE = 20
# one dungeon turn for movement / NO_OP
ACTION_REPEAT = 16
SETTLE_FRAMES = 12


class CombatEnv:
    """Gym-ish combat micro-task: 13 actions, RAM observation, sparse reward."""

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
        self._move_cursor = 0
        # per-episode combat bookkeeping
        self._prev_leader_hp: int | None = None
        self._fainted: set[int] = set()
        self._kills = 0
        self._damage_dealt = 0
        self._damage_taken = 0
        self._moves_used = 0
        self._wasted_moves = 0
        self._enemy_hp0 = 0

    # -- lifecycle -----------------------------------------------------

    def reset(self) -> np.ndarray:
        if self._emu is None:
            emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
            emu.__enter__()
            self._emu = emu
        with open(self.state_path, "rb") as fh:
            self._emu.load_state(fh.read())
        self._emu.run_frames(8)
        self._reader = GameStateReader(self._emu.memory)
        self.steps = 0
        self._move_cursor = 0
        state = self._reader.read_state()
        self._prev_leader_hp = state.hp
        self._fainted = set()
        self._kills = 0
        self._damage_dealt = 0
        self._damage_taken = 0
        self._moves_used = 0
        self._wasted_moves = 0
        self._enemy_hp0 = state.enemy_hp if state.enemy_count else 0
        self._enemy_hp_last = self._enemy_hp0
        return self._observe()

    def step(self, action: int):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        g = self._emu.gamepad
        if action < MOVE_ACTION_BASE:
            # movement: hold the direction for a full dungeon turn
            g.press(ACTIONS[action])
            self._emu.run_frames(ACTION_REPEAT)
            g.release_all()
            self._emu.run_frames(SETTLE_FRAMES)
        elif action < TURN_ACTION_BASE:
            # MOVE1..MOVE4: scripted menu macro (no in-game shortcut exists)
            self._use_move(action - MOVE_ACTION_BASE)
            # Fainted enemies despawn quickly; sample HP during the settle so
            # the hp->0 transition is caught, and CREDIT the kill at once
            # (the entity can leave the active list before the post-step read).
            _settle_kills = 0
            for _ in range(MOVE_SETTLE // 12):
                self._emu.run_frames(12)
                _settle_kills += self._detect_kills(self._reader.enemies())
            self._emu.run_frames(MOVE_SETTLE % 12)
        elif action < NO_OP_ACTION:
            # TURN_*: free action, hold START + press the facing direction
            self._turn_to(TURN_ACTION_DIR[action - TURN_ACTION_BASE])
            self._emu.run_frames(TURN_SETTLE)
        else:
            # NO_OP: just wait a turn (the enemy acts)
            self._emu.run_frames(ACTION_REPEAT + SETTLE_FRAMES)
        self.steps += 1

        state = self._reader.read_state()
        # --- combat reward ---
        # enemy HP before this step = what the LAST step left (or reset value)
        enemy_hp_before = self._enemy_hp_last
        es = self._reader.enemies()
        enemy_hp_after = min((e[1] for e in es), default=0)
        # kills are credited during the move settle; the post-step read is a
        # second chance (enemy may already have despawned -> not in the list).
        new_kills = _settle_kills if MOVE_ACTION_BASE <= action < TURN_ACTION_BASE else 0
        new_kills += self._detect_kills(es)
        # damage dealt: enemy HP drop this step; on the killing blow the enemy
        # may already be gone, so count its remaining HP as the finishing damage.
        dmg_dealt = 0
        if enemy_hp_before is not None:
            if new_kills:
                dmg_dealt = max(0, enemy_hp_before)
            elif es:
                dmg_dealt = max(0, enemy_hp_before - enemy_hp_after)
        self._damage_dealt += dmg_dealt
        # wasted move: PP spent but no damage and no kill
        wasted = 0.0
        if MOVE_ACTION_BASE <= action < TURN_ACTION_BASE:
            self._moves_used += 1
            if dmg_dealt == 0 and new_kills == 0:
                self._wasted_moves += 1
                wasted = WASTED_MOVE_PENALTY
        # damage taken: leader HP drop since the last step
        dmg_taken = 0
        if state.hp is not None and self._prev_leader_hp is not None:
            dmg_taken = max(0, self._prev_leader_hp - state.hp)
        self._damage_taken += dmg_taken
        self._prev_leader_hp = state.hp

        defeated = state.hp is not None and state.hp <= 0
        done = bool(defeated or self._kills > 0 or self.steps >= self.max_steps)
        reward = (DAMAGE_REWARD * dmg_dealt + DEFEAT_REWARD * new_kills
                  - HP_PENALTY * dmg_taken - wasted - STEP_PENALTY)
        if defeated:
            reward += DEFEAT_LEADER

        self._enemy_hp_last = enemy_hp_after
        obs = self._observe()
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
        return obs, reward, done, info

    # -- helpers ---------------------------------------------------------

    def _detect_kills(self, scan) -> int:
        new = 0
        for addr, hp, _x, _y in scan:
            if hp <= 0 and addr not in self._fainted:
                self._fainted.add(addr)
                new += 1
        self._kills += new
        return new

    def _turn_to(self, d: int) -> None:
        g = self._emu.gamepad
        g.press("START")
        self._emu.run_frames(TURN_START_HOLD)
        g.press(DIR_BTN[d])
        self._emu.run_frames(TURN_DIR_HOLD)
        g.release_all()

    def _use_move(self, n: int) -> None:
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
        tap("X")
        tap("X")
        for _ in range(ndowns):
            tap("DOWN")
        tap("X")
        tap("X")
        self._move_cursor = n

    # -- observation ----------------------------------------------------

    def _observe(self) -> np.ndarray:
        """Compact RAM observation (see module docstring)."""
        s = self._reader.read_state()
        hp = s.hp if s.hp is not None else -1
        max_hp = s.max_hp if s.max_hp is not None else 33
        belly = s.belly if s.belly is not None else -1
        max_belly = s.max_belly if s.max_belly is not None else -1
        # nearest enemy relative geometry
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
        # 3x3 channels around the leader (terrain + enemy presence), from
        # enemies() ground truth (grid channel 6 only fills revealed tiles)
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
        obs = [
            float(hp), float(max_hp), float(belly), float(max_belly),
        ]
        for i in range(MOVES_COUNT):
            obs += [float(s.move_ids[i]), float(s.move_pps[i]),
                    float(int(s.move_usable[i]))]
        obs += [
            float(s.facing), float(s.enemy_count),
            float(enemy_hp), float(enemy_dist), float(enemy_dx), float(enemy_dy),
            float(int(in_front)), float(int(adjacent)),
        ]
        obs += terrain9 + enemy9
        return np.asarray(obs, dtype=np.float32)

    # -- plumbing -------------------------------------------------------

    def frame(self) -> Image.Image | None:
        return self._emu.frame_image() if self._emu else None

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
