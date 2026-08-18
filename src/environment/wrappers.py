"""Task reward wrappers around :class:`environment.pmd_env.PmdEnv`.

Each wrapper owns reward + truncation only. They AND ``action_mask`` so
``obs`` / ``info`` / ``action_masks()`` never drift.
"""

from __future__ import annotations

import numpy as np
from gymnasium import Wrapper

from environment.actions import (
    ATTACK,
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    MOVE_BASE,
    N_ACTIONS,
    WAIT,
    WALK_BASE,
    decode_action,
    encode_action,
)
from environment.game_state import DUNGEON_PTR_ADDR, TILE_COLS, TILE_ROWS
from environment.pmd_env import PmdEnv

# --- combat -----------------------------------------------------------

DAMAGE_REWARD = 1.0
DEFEAT_REWARD = 50.0
HP_PENALTY = 2.0
WASTED_MOVE_PENALTY = 3.0
COMBAT_STEP_PENALTY = 0.5
DEFEAT_LEADER = -100.0
COMBAT_MAX_STEPS = 40

# --- loot -------------------------------------------------------------

MONEY_REWARD = 1.0
LOOT_STEP_PENALTY = 0.5
LOOT_MAX_STEPS = 20
UNSTICK_B = 3

# --- maze -------------------------------------------------------------

EXPLORE_REWARD = 1.0
MAZE_STAIRS_REWARD = 100.0
MAZE_STEP_PENALTY = -0.1
MODAL_THRESHOLD = 4
MODAL_PENALTY = -2.0
MAZE_MAX_STEPS = 600


def _and_mask(base: np.ndarray, allow: np.ndarray) -> np.ndarray:
    out = (np.asarray(base, dtype=np.int8) * np.asarray(allow, dtype=np.int8)).astype(np.int8)
    return out


def _patch_mask(obs: dict, info: dict, mask: np.ndarray) -> tuple[dict, dict]:
    obs = dict(obs)
    info = dict(info)
    obs["action_mask"] = mask.copy()
    info["action_mask"] = mask.copy()
    return obs, info


class _MaskWrapper(Wrapper):
    """Gymnasium wrapper that keeps a cached AND-ed action mask."""

    def __init__(self, env: PmdEnv, allow: np.ndarray | None = None) -> None:
        super().__init__(env)
        self._allow = np.ones(N_ACTIONS, dtype=np.int8) if allow is None else np.asarray(allow, dtype=np.int8)
        self._mask = self._allow.copy()

    def action_masks(self) -> np.ndarray:
        return np.asarray(self._mask, dtype=np.int8)

    def set_view(self, view) -> None:
        self.env.unwrapped.set_view(view)

    def set_speed(self, speed) -> None:
        self.env.unwrapped.set_speed(speed)

    def set_stream_renderer(self, renderer) -> None:
        self.env.unwrapped.set_stream_renderer(renderer)

    @property
    def reader(self):
        return self.env.unwrapped.reader

    @property
    def action_repeat(self):
        return self.env.unwrapped.action_repeat

    def _refresh_mask(self, obs: dict, info: dict) -> tuple[dict, dict]:
        base = np.asarray(obs["action_mask"], dtype=np.int8)
        self._mask = _and_mask(base, self._allow)
        return _patch_mask(obs, info, self._mask)


def _combat_allow() -> np.ndarray:
    allow = np.zeros(N_ACTIONS, dtype=np.int8)
    allow[WALK_BASE:WALK_BASE + 8] = 1
    allow[8:16] = 1  # turns
    allow[MOVE_BASE:MOVE_BASE + 4] = 1
    allow[ATTACK] = 1
    allow[WAIT] = 1
    return allow


class CombatTask(_MaskWrapper):
    """Damage / kill / HP / wasted-move / faint. WAIT legal."""

    def __init__(self, env: PmdEnv, max_steps: int = COMBAT_MAX_STEPS) -> None:
        super().__init__(env, _combat_allow())
        self.max_steps = max_steps
        self._prev_hp: int | None = None
        self._enemy_hp_last = 0
        self._damage_dealt = 0
        self._damage_taken = 0
        self._moves_used = 0
        self._wasted_moves = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs, info = self._refresh_mask(obs, info)
        st = info["dungeon"]
        self._prev_hp = st.hp
        self._enemy_hp_last = st.enemy_hp if st.enemy_count else 0
        self._damage_dealt = 0
        self._damage_taken = 0
        self._moves_used = 0
        self._wasted_moves = 0
        return obs, info

    def step(self, action: int):
        try:
            decoded = decode_action(int(action))
        except ValueError:
            decoded = None
        obs, _r, terminated, truncated, info = self.env.step(action)
        obs, info = self._refresh_mask(obs, info)
        st = info["dungeon"]
        env: PmdEnv = self.env.unwrapped  # type: ignore[assignment]
        es = env.reader.enemies()
        enemy_hp_after = min((e[1] for e in es), default=0)
        new_kills = env.detect_kills(es)
        dmg_dealt = 0
        if new_kills:
            dmg_dealt = max(0, self._enemy_hp_last)
        elif es:
            dmg_dealt = max(0, self._enemy_hp_last - enemy_hp_after)
        self._damage_dealt += dmg_dealt
        wasted = 0.0
        named_ok = decoded is not None and decoded.kind == "move" and bool(info.get("legal"))
        if named_ok:
            self._moves_used += 1
            if dmg_dealt == 0 and new_kills == 0:
                self._wasted_moves += 1
                wasted = WASTED_MOVE_PENALTY
        dmg_taken = 0
        if st.hp is not None and self._prev_hp is not None:
            dmg_taken = max(0, self._prev_hp - st.hp)
        self._damage_taken += dmg_taken
        self._prev_hp = st.hp
        fainted = st.hp is not None and st.hp <= 0
        timeout = env.steps >= self.max_steps
        done_win = env.kills > 0
        truncated = bool(truncated or (timeout and not fainted and not done_win))
        terminated = bool(terminated or fainted or done_win)
        reward = (
            DAMAGE_REWARD * dmg_dealt + DEFEAT_REWARD * new_kills
            - HP_PENALTY * dmg_taken - wasted - COMBAT_STEP_PENALTY
        )
        if fainted:
            reward += DEFEAT_LEADER
        self._enemy_hp_last = enemy_hp_after
        info.update(
            {
                "kills": env.kills,
                "damage_dealt": self._damage_dealt,
                "damage_taken": self._damage_taken,
                "moves_used": self._moves_used,
                "wasted_moves": self._wasted_moves,
                "dmg_dealt": dmg_dealt,
                "dmg_taken": dmg_taken,
                "enemy_hp": enemy_hp_after,
                "defeated": fainted,
                "timeout": timeout and not fainted and not done_win,
                "hp": st.hp,
                "state": st,
            }
        )
        return obs, float(reward), terminated, truncated, info


def _loot_allow() -> np.ndarray:
    allow = np.zeros(N_ACTIONS, dtype=np.int8)
    allow[WALK_BASE:WALK_BASE + 8] = 1
    allow[WAIT] = 1
    return allow


class LootTask(_MaskWrapper):
    """Money delta minus step cost. Walk + WAIT."""

    def __init__(self, env: PmdEnv, max_steps: int = LOOT_MAX_STEPS) -> None:
        super().__init__(env, _loot_allow())
        self.max_steps = max_steps
        self._money0 = 0
        self._picked = 0
        self._money_gained = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        env: PmdEnv = self.env.unwrapped  # type: ignore[assignment]
        env.tap_b(UNSTICK_B)
        obs, info = env._pack_obs()
        obs, info = self._refresh_mask(obs, info)
        st = info["dungeon"]
        self._money0 = st.money
        self._picked = 0
        self._money_gained = 0
        return obs, info

    def step(self, action: int):
        obs, _r, terminated, truncated, info = self.env.step(action)
        obs, info = self._refresh_mask(obs, info)
        st = info["dungeon"]
        env: PmdEnv = self.env.unwrapped  # type: ignore[assignment]
        gained = max(0, st.money - self._money0 - self._money_gained)
        self._money_gained += gained
        if gained:
            self._picked = 1
        timeout = env.steps >= self.max_steps
        truncated = bool(truncated or (timeout and not self._picked))
        terminated = bool(terminated or self._picked)
        reward = MONEY_REWARD * gained - LOOT_STEP_PENALTY
        info.update(
            {
                "money": st.money,
                "money_gained": self._money_gained,
                "picked": self._picked,
                "item_count": st.item_count,
                "item_dist": st.item_dist,
                "timeout": timeout and not self._picked,
                "state": st,
            }
        )
        return obs, float(reward), terminated, truncated, info


def _maze_allow() -> np.ndarray:
    allow = np.zeros(N_ACTIONS, dtype=np.int8)
    allow[WALK_BASE:WALK_BASE + 8] = 1
    allow[WAIT] = 1
    return allow


def _revealed_walkable_count(grid: np.ndarray) -> int:
    return int(np.sum((grid[:, :, 0] == 1) & (grid[:, :, 2] == 1)))


def revealed_stairs_xy(grid: np.ndarray) -> tuple[int, int] | None:
    ys, xs = np.nonzero((grid[:, :, 1] == 1) & (grid[:, :, 2] == 1))
    if xs.size == 0:
        return None
    return int(xs[0]), int(ys[0])


class MazeTask(_MaskWrapper):
    """Novelty + stairs. Walk 8-dir + WAIT; named moves masked."""

    def __init__(self, env: PmdEnv, max_steps: int = MAZE_MAX_STEPS) -> None:
        super().__init__(env, _maze_allow())
        self.max_steps = max_steps
        self._stuck = 0
        self._modal_exits = 0
        self._prev_revealed = 0
        self.revealed = 0
        self.total_walkable = 0
        self._prev_xy: tuple[int, int] | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        env: PmdEnv = self.env.unwrapped  # type: ignore[assignment]
        env.tap_b()
        self._unstick(env)
        self._step_off_stairs(env)
        obs, info = env._pack_obs()
        obs, info = self._refresh_mask(obs, info)
        grid = info["grid"]
        st = info["dungeon"]
        self.total_walkable = int(np.sum(grid[:, :, 0] == 1))
        self.revealed = _revealed_walkable_count(grid)
        self._prev_revealed = self.revealed
        self._stuck = 0
        self._modal_exits = 0
        self._prev_xy = (st.leader_x, st.leader_y)
        return obs, info

    def step(self, action: int):
        env: PmdEnv = self.env.unwrapped  # type: ignore[assignment]
        before = self._prev_xy
        obs, _r, terminated, truncated, info = self.env.step(action)
        obs, info = self._refresh_mask(obs, info)
        st = info["dungeon"]
        grid = info["grid"]
        xy = (st.leader_x, st.leader_y)
        moved = xy != before
        modal_penalty = 0.0
        if moved:
            self._stuck = 0
        else:
            self._stuck += 1
            if self._stuck >= MODAL_THRESHOLD:
                self._stuck = 0
                self._modal_exits += 1
                env.tap("B", hold=8, gap=12)
                modal_penalty = MODAL_PENALTY
        self._prev_xy = xy
        self.revealed = _revealed_walkable_count(grid)
        novelty = max(0, self.revealed - self._prev_revealed)
        self._prev_revealed = self.revealed
        on_stairs = bool(st.valid and st.stairs_dist == 0)
        timeout = env.steps >= self.max_steps
        truncated = bool(truncated or (timeout and not on_stairs))
        terminated = bool(terminated or on_stairs or st.stepped_on_stairs or st.end_floor)
        reward = EXPLORE_REWARD * novelty + (MAZE_STAIRS_REWARD if on_stairs else 0.0) + modal_penalty
        if not (terminated or truncated):
            reward += MAZE_STEP_PENALTY
        info.update(
            {
                "modal_exits": self._modal_exits,
                "moved": moved,
                "novelty": novelty,
                "revealed": self.revealed,
                "total_walkable": self.total_walkable,
                "explored_frac": (
                    self.revealed / self.total_walkable if self.total_walkable else 0.0
                ),
                "on_stairs": on_stairs,
                "state": st,
            }
        )
        return obs, float(reward), terminated, truncated, info

    def _unstick(self, env: PmdEnv) -> None:
        for _ in range(12):
            env.tap("A", hold=8, gap=20)
            dp = env.reader._m.ptr(DUNGEON_PTR_ADDR)
            if dp and env.reader._m.ptr(dp + 0xC4):
                return

    def _step_off_stairs(self, env: PmdEnv) -> None:
        st = env.reader.read_state()
        if not (st.valid and st.stairs_dist == 0):
            return
        grid = env.reader.map_grid()
        lx, ly = st.leader_x, st.leader_y
        for d, (dx, dy) in (
            (DIR_DOWN, (0, 1)),
            (DIR_RIGHT, (1, 0)),
            (DIR_UP, (0, -1)),
            (DIR_LEFT, (-1, 0)),
        ):
            nx, ny = lx + dx, ly + dy
            if 0 <= nx < TILE_COLS and 0 <= ny < TILE_ROWS:
                if int(grid[ny, nx, 0]) == 1 and not int(grid[ny, nx, 1]):
                    env.step(encode_action("walk", dir=d))
                    env.steps = 0
                    return
