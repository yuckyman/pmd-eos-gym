"""Gymnasium PmdEnv contract: spaces, mask doors, Discrete 34. Emu-free by default.

Live savestate checks run only when ROM + core + a .state file are present.

    PYTHONPATH=src python3 -m tests.test_pmd_env
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np

import environment  # noqa: F401 — registers PmdDungeon-v0
from environment.actions import (
    ATTACK,
    DIR_DOWN,
    DIR_RIGHT,
    DIR_UP,
    DIR_UP_RIGHT,
    ITEM_EAT_BASE,
    MOVE_BASE,
    N_ACTIONS,
    WAIT,
    decode_action,
    dir_from_delta,
    encode_action,
)
from environment.actuators import press_walk
from environment.game_state import DungeonState
from environment.items import ITEM_MACROS_READY, BagSlot, rank_topk
from environment.pmd_env import PmdEnv
from environment.wrappers import CombatTask, LootTask, MazeTask

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "tests" / "scr" / "combat_ready.state"


def _have_emu() -> bool:
    try:
        from emulator.paths import pick_core, pick_rom

        return Path(pick_rom()).is_file() and Path(pick_core()).is_file() and STATE.is_file()
    except Exception:
        return False


def test_gym_spaces_without_emu() -> None:
    env = PmdEnv(state_path=STATE)
    assert isinstance(env, gym.Env)
    assert env.action_space.n == N_ACTIONS == 34
    dummy = env.observation_space.sample()
    assert env.observation_space.contains(dummy)
    for key in (
        "map", "leader", "moves", "enemies", "items",
        "bag", "bag_topk", "bag_topk_index", "action_mask",
    ):
        assert key in env.observation_space.spaces
    env.close()


def test_gym_make_registers() -> None:
    assert "PmdDungeon-v0" in gym.envs.registry
    env = gym.make("PmdDungeon-v0", state_path=str(STATE), disable_env_checker=True)
    assert env.unwrapped.action_space.n == 34
    env.close()


def test_decode_encode_roundtrip() -> None:
    for i in range(N_ACTIONS):
        act = decode_action(i)
        assert encode_action(act.kind, dir=act.dir, slot=act.slot, verb=act.verb) == i


def test_dir_from_delta_8() -> None:
    assert dir_from_delta(0, 1) == DIR_DOWN
    assert dir_from_delta(1, 0) == DIR_RIGHT
    assert dir_from_delta(1, -1) == DIR_UP_RIGHT
    assert dir_from_delta(0, 0) is None
    assert dir_from_delta(2, 0) is None


def test_press_walk_always_holds_r() -> None:
    class Pad:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        def press(self, *btns: str) -> None:
            self.calls.append(btns)

        def release_all(self) -> None:
            pass

    class Emu:
        def __init__(self) -> None:
            self.gamepad = Pad()

        def run_frames(self, _n: int) -> None:
            return None

    emu = Emu()
    press_walk(emu, DIR_RIGHT)  # type: ignore[arg-type]
    assert emu.gamepad.calls[0] == ("R", "RIGHT")
    press_walk(emu, DIR_UP_RIGHT)  # type: ignore[arg-type]
    assert emu.gamepad.calls[1][0] == "R"
    assert set(emu.gamepad.calls[1][1:]) == {"UP", "RIGHT"}
    press_walk(emu, DIR_UP)  # type: ignore[arg-type]
    assert emu.gamepad.calls[2] == ("R", "UP")


def test_compute_mask_moves_and_items() -> None:
    env = PmdEnv(state_path=STATE)
    st = DungeonState(
        move_ids=(1, 2, 0, 0),
        move_pps=(0, 5, 0, 0),
        move_usable=(False, True, False, False),
    )
    mask = env._compute_mask(st, [], [])
    assert mask[MOVE_BASE] == 0
    assert mask[MOVE_BASE + 1] == 1
    assert mask[MOVE_BASE + 2] == 0
    assert mask[ATTACK] == 1
    assert mask[WAIT] == 1
    assert int(mask[ITEM_EAT_BASE:].sum()) == 0

    slots = [BagSlot(0, 90, 1, True, False, True)]
    masked = env._compute_mask(st, slots, [0])
    assert masked[encode_action("item", slot=0, verb="eat")] == 0
    assert ITEM_MACROS_READY is False

    env_on = PmdEnv(state_path=STATE, item_macros=True)
    open_mask = env_on._compute_mask(st, slots, [0])
    assert open_mask[encode_action("item", slot=0, verb="eat")] == 1
    assert open_mask[encode_action("item", slot=0, verb="use")] == 0
    env.close()
    env_on.close()


def test_rank_topk_returns_list_indices() -> None:
    slots = [
        BagSlot(5, 90, 1, True, False, True),
        BagSlot(7, 280, 1, False, True, True),
    ]
    idx = rank_topk(slots, hp=5, max_hp=30, enemy_adjacent=False)
    assert idx[0] == 0  # injured → food first, list index not bag slot 5


def test_wrapper_masks_and_items() -> None:
    base = PmdEnv(state_path=STATE)
    combat = CombatTask(base)
    m = combat.action_masks()
    assert m.shape == (N_ACTIONS,)
    assert m[ATTACK] == 1
    assert m[WAIT] == 1
    assert int(m[ITEM_EAT_BASE:].sum()) == 0
    loot = LootTask(PmdEnv(state_path=STATE))
    lm = loot.action_masks()
    assert lm[WAIT] == 1
    assert lm[ATTACK] == 0
    maze = MazeTask(PmdEnv(state_path=STATE))
    mm = maze.action_masks()
    assert mm[MOVE_BASE] == 0
    combat.close()
    loot.close()
    maze.close()


def test_live_gym_api_and_masks() -> None:
    if not _have_emu():
        print("skip live gym (no rom/core/state)")
        return
    env = PmdEnv(state_path=STATE, reset_jitter=0)
    obs, info = env.reset()
    assert isinstance(obs, dict)
    assert env.observation_space.contains(obs)
    mask = np.asarray(obs["action_mask"])
    assert np.array_equal(mask, info["action_mask"])
    assert np.array_equal(mask, env.action_masks())
    out = env.step(WAIT)
    assert len(out) == 5
    obs2, reward, terminated, truncated, info2 = out
    assert reward == 0.0
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert env.observation_space.contains(obs2)
    assert np.array_equal(obs2["action_mask"], info2["action_mask"])
    assert np.array_equal(obs2["action_mask"], env.action_masks())

    obs_a, info_a = env.reset()
    obs_b, info_b = env.reset()
    assert np.array_equal(obs_a["leader"], obs_b["leader"])
    assert np.array_equal(obs_a["enemies"], obs_b["enemies"])

    env.reset()
    hunger0 = info_a["dungeon"].hunger_tracker
    env.step(WAIT)
    after_wait = env.reader.read_state()
    # WAIT is a dungeon turn; hunger tracker is allowed to change. Masked MOVE
    # must not: restore and no-op an empty slot.
    env.reset()
    st = env.reader.read_state()
    empty = next((i for i in range(4) if not st.move_usable[i]), None)
    if empty is not None:
        hp0, hung0, ex0 = st.hp, st.hunger_tracker, st.enemy_hp
        env.step(MOVE_BASE + empty)
        st1 = env.reader.read_state()
        assert st1.hp == hp0
        assert st1.hunger_tracker == hung0
        assert st1.enemy_hp == ex0
        assert not env._last_obs is None and env._last_obs["action_mask"][MOVE_BASE + empty] == 0
    _ = hunger0
    _ = after_wait
    env.close()


def test_live_diagonal_walk() -> None:
    if not _have_emu():
        print("skip live diagonal (no rom/core/state)")
        return
    from environment.actions import DIR_STEP_8

    env = PmdEnv(state_path=STATE, reset_jitter=0)
    obs, info = env.reset()
    st = info["dungeon"]
    grid = info["grid"]
    lx, ly = st.leader_x, st.leader_y
    d = DIR_UP_RIGHT
    dx, dy = DIR_STEP_8[d]
    nx, ny = lx + dx, ly + dy
    if not (0 <= nx < grid.shape[1] and 0 <= ny < grid.shape[0] and int(grid[ny, nx, 0]) == 1):
        print("skip live diagonal (dest not walkable on this savestate)")
        env.close()
        return
    env.step(encode_action("walk", dir=d))
    st2 = env.reader.read_state()
    if (st2.leader_x, st2.leader_y) != (lx, ly):
        assert (st2.leader_x - lx, st2.leader_y - ly) == (dx, dy)
    env.close()


if __name__ == "__main__":
    test_gym_spaces_without_emu()
    test_gym_make_registers()
    test_decode_encode_roundtrip()
    test_dir_from_delta_8()
    test_press_walk_always_holds_r()
    test_compute_mask_moves_and_items()
    test_rank_topk_returns_list_indices()
    test_wrapper_masks_and_items()
    test_live_gym_api_and_masks()
    test_live_diagonal_walk()
    print("test_pmd_env: ok")
