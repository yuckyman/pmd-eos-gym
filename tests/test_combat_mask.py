"""PP masking: 0-PP / missing slots are never legal named-move actions."""

from __future__ import annotations

import struct

import numpy as np

from agents.combat import (
    ATTACK_ACTION,
    ATTRACT_PENALTY,
    COMBAT_N_STATES,
    DEFEAT_LEADER,
    LURE_KILL_BONUS,
    STAIRS_SURVIVE,
    TD_LR,
    MOVE_ACTION_BASE,
    N_ACTIONS,
    Q_WARM,
    CombatPolicy,
    bump_toward_enemy,
    combat_state_index,
    combat_state_index_from_state,
    combat_step_reward,
    defeated_enemy_tiles,
    legal_actions,
    masked_argmax,
    pick_primary_kill,
    pp_mask,
    target_in_front,
    tiebreak_tile,
)
from environment.actions import DIR_DOWN, DIR_RIGHT, encode_action
from environment.game_state import (
    CATEGORY_PHYSICAL,
    CATEGORY_STATUS,
    MOVE_DATA_SIZE,
    MOVE_DATA_TABLE_ADDR,
    TARGET_ENEMIES,
    DungeonState,
    GameStateReader,
)
from emulator.memory import MAIN_RAM_BASE, MemoryReader


def _state(**kw) -> DungeonState:
    defaults = dict(
        hp=30,
        enemy_hp=8,
        leader_x=10,
        leader_y=10,
        facing=DIR_RIGHT,
        enemy_adjacent=True,
        enemy_in_front=True,
        move_ids=(1, 2, 3, 0),
        move_pps=(0, 12, 8, 0),
        move_usable=(False, True, True, False),
    )
    defaults.update(kw)
    return DungeonState(**defaults)


def test_legal_excludes_zero_pp() -> None:
    legal = legal_actions(_state())
    assert MOVE_ACTION_BASE not in legal  # MOVE1, 0 PP
    assert MOVE_ACTION_BASE + 1 in legal  # MOVE2
    assert MOVE_ACTION_BASE + 2 in legal  # MOVE3
    assert MOVE_ACTION_BASE + 3 not in legal  # missing
    assert ATTACK_ACTION in legal


def test_legal_all_empty_still_has_regular_attack() -> None:
    s = _state(move_usable=(False, False, False, False), move_pps=(0, 0, 0, 0))
    legal = legal_actions(s)
    assert not any(MOVE_ACTION_BASE <= a < MOVE_ACTION_BASE + 4 for a in legal)
    assert ATTACK_ACTION in legal


def test_masked_argmax_never_picks_empty_slot() -> None:
    qrow = np.zeros(N_ACTIONS)
    qrow[MOVE_ACTION_BASE] = 999.0  # MOVE1 looks best, but 0 PP
    qrow[ATTACK_ACTION] = 1.0
    legal = legal_actions(_state())
    assert masked_argmax(qrow, legal) == ATTACK_ACTION


def test_heuristic_cycles_attacks_when_facing() -> None:
    p = CombatPolicy(None)

    class Stub:
        def is_attack_move(self, mid: int) -> bool:
            return mid in (2, 3)  # skip status id=1

    stub = Stub()
    s = _state()
    assert p.heuristic(s, (11, 10), stub) == MOVE_ACTION_BASE + 1  # MOVE2
    assert p.heuristic(s, (11, 10), stub) == MOVE_ACTION_BASE + 2  # MOVE3
    assert p.heuristic(s, (11, 10), stub) == ATTACK_ACTION
    assert p.heuristic(s, (11, 10), stub) == MOVE_ACTION_BASE + 1


def test_heuristic_bumps_adjacent_not_turn() -> None:
    p = CombatPolicy(None)
    s = _state(enemy_in_front=False, leader_x=10, leader_y=10, facing=4)  # UP
    assert p.heuristic(s, (11, 10), None) == encode_action("walk", dir=DIR_RIGHT)
    assert p.heuristic(s, (10, 11), None) == encode_action("walk", dir=DIR_DOWN)


def test_target_in_front_uses_facing_not_nearest_flag() -> None:
    s = _state(
        enemy_in_front=False,
        leader_x=10,
        leader_y=10,
        facing=DIR_RIGHT,
    )
    assert target_in_front(s, (11, 10))
    p = CombatPolicy(None)
    assert p.heuristic(s, (11, 10), None) == MOVE_ACTION_BASE + 1


def test_act_bumps_when_surrounded() -> None:
    q = np.zeros((COMBAT_N_STATES, N_ACTIONS))
    p = CombatPolicy(q)
    s = _state(
        enemy_in_front=False,
        enemy_adjacent=True,
        leader_x=10,
        leader_y=10,
        facing=4,  # UP, foe is east
    )
    idx = combat_state_index_from_state(s, (11, 10))
    q[idx, encode_action("turn", dir=DIR_RIGHT)] = 100.0  # Q wants TURN_RIGHT
    q[idx, ATTACK_ACTION] = 1.0
    assert p.act(s, idx, (11, 10)) == encode_action("walk", dir=DIR_RIGHT)


def test_heuristic_skips_status_without_reader_uses_all_usable() -> None:
    """No waza table → still use every PP>0 slot, not A-only."""
    p = CombatPolicy(None)
    s = _state()
    assert p.heuristic(s, (11, 10), None) == MOVE_ACTION_BASE + 1


def test_policy_act_masks_q() -> None:
    q = np.zeros((COMBAT_N_STATES, N_ACTIONS))
    q[:, MOVE_ACTION_BASE] = 50.0
    q[:, ATTACK_ACTION] = 1.0
    p = CombatPolicy(q)
    s = _state()
    idx = combat_state_index_from_state(s, (11, 10))
    assert p.act(s, idx, (11, 10)) == ATTACK_ACTION


def test_adjacent_q_cannot_pace_or_noop() -> None:
    q = np.zeros((COMBAT_N_STATES, N_ACTIONS))
    p = CombatPolicy(q)
    s = _state()
    idx = combat_state_index_from_state(s, (11, 10))
    q[idx, 0] = 100.0  # movement was the old live-loop failure
    q[idx, N_ACTIONS - 1] = 99.0
    q[idx, ATTACK_ACTION] = 1.0
    assert p.act(s, idx, (11, 10)) == ATTACK_ACTION


def test_pp_mask_and_index_in_range() -> None:
    obs = np.zeros(40, dtype=np.float32)
    obs[0] = 30  # hp
    obs[18] = 8  # enemy hp
    obs[6] = 0  # move1 not usable
    obs[9] = 1  # move2 usable
    obs[12] = 1
    obs[15] = 0
    assert pp_mask(obs) == 0b0110
    idx = combat_state_index(obs)
    assert 0 <= idx < COMBAT_N_STATES


def test_useless_slot_dropped() -> None:
    p = CombatPolicy(None)

    class Stub:
        def is_attack_move(self, mid: int) -> bool:
            return True

    s = _state()
    assert MOVE_ACTION_BASE + 1 in p.attack_actions(s, Stub())
    p.note_useless(1)
    acts = p.attack_actions(s, Stub())
    assert MOVE_ACTION_BASE + 1 not in acts
    assert MOVE_ACTION_BASE + 2 in acts
    assert ATTACK_ACTION in acts


def test_online_td_on_faint_hurts_that_action() -> None:
    p = CombatPolicy(None)
    s = _state(hp=5, enemy_hp=8)
    s1 = _state(hp=0, enemy_hp=8)
    idx = combat_state_index_from_state(s, (11, 10))
    idx1 = combat_state_index_from_state(s1, (11, 10))
    r, done = combat_step_reward(s, s1, ATTACK_ACTION, enemy_still=True)
    assert done and r <= DEFEAT_LEADER
    p.learn(idx, ATTACK_ACTION, r, idx1, done, legal_actions(s1))
    assert p._updates == 1
    assert p.q[idx, ATTACK_ACTION] < 0


def test_cold_q_keeps_heuristic_until_warm() -> None:
    p = CombatPolicy(np.zeros((COMBAT_N_STATES, N_ACTIONS)), trust_q=False)
    s = _state(enemy_in_front=True)
    idx = combat_state_index_from_state(s, (11, 10))
    p.q[idx, 0] = 99.0  # UP looks best
    p.q[idx, ATTACK_ACTION] = 2.0
    assert p.act(s, idx, (11, 10)) != 0  # heuristic, not cold greedy
    p._n[idx] = Q_WARM
    assert p.act(s, idx, (11, 10)) == ATTACK_ACTION


def test_stairs_bonus_raises_surviving_action() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        p = CombatPolicy(None, path=Path(d) / "q.npy")
        s = _state()
        idx = combat_state_index_from_state(s, (11, 10))
        p.learn(idx, ATTACK_ACTION, 1.0, idx, False, legal_actions(s))
        before = float(p.q[idx, ATTACK_ACTION])
        p.finish_floor("stairs")
        assert p.q[idx, ATTACK_ACTION] > before
        assert abs((p.q[idx, ATTACK_ACTION] - before) - TD_LR * STAIRS_SURVIVE) < 1e-9
        assert not p._traj


def test_attract_and_lure_kill_bonus() -> None:
    p = CombatPolicy(None)
    assert p.note_attract((5, 6)) == ATTRACT_PENALTY
    assert p.lure_foe == (5, 6)
    assert p.lure_kill_bonus(frozenset({(5, 6)})) == LURE_KILL_BONUS
    assert p.lure_foe is None


def test_lure_kill_wrong_foe_no_bonus() -> None:
    p = CombatPolicy(None)
    p.note_attract((5, 6))
    assert p.lure_kill_bonus(frozenset({(7, 8)})) == 0.0
    assert p.lure_foe == (5, 6)


def test_lure_kill_dual_prefers_lured_foe() -> None:
    p = CombatPolicy(None)
    p.note_attract((5, 6))
    assert p.lure_kill_bonus(frozenset({(5, 6), (7, 8)})) == LURE_KILL_BONUS


def test_defeated_enemy_tiles() -> None:
    before = [(1, 10, 5, 6), (2, 8, 7, 8)]
    after = [(2, 8, 7, 8)]
    assert defeated_enemy_tiles(before, after) == frozenset({(5, 6)})


def test_pick_primary_kill_tiebreak() -> None:
    killed = frozenset({(10, 5), (12, 5)})
    leader = (11, 5)
    assert pick_primary_kill(
        killed, lure_foe=None, target_xy=None, leader=leader,
    ) == (10, 5)  # both dist 1; lower x wins
    assert pick_primary_kill(
        killed, lure_foe=(12, 5), target_xy=(10, 5), leader=leader,
    ) == (12, 5)
    assert pick_primary_kill(
        killed, lure_foe=None, target_xy=(12, 5), leader=leader,
    ) == (12, 5)


def test_tiebreak_tile_stable() -> None:
    a = tiebreak_tile((10, 5), (11, 5))
    b = tiebreak_tile((12, 5), (11, 5))
    assert a < b  # same dist; lower y/x ordering


def test_waza_table_skips_status() -> None:
    ram = bytearray(4 * 1024 * 1024)

    def put_move(mid: int, power: int, cat: int, target: int, rng: int) -> None:
        off = MOVE_DATA_TABLE_ADDR + mid * MOVE_DATA_SIZE - MAIN_RAM_BASE
        struct.pack_into("<H", ram, off, power)
        ram[off + 3] = cat
        ram[off + 4] = (rng << 4) | target

    put_move(154, 40, CATEGORY_PHYSICAL, TARGET_ENEMIES, 0)  # Tackle
    put_move(224, 0, CATEGORY_STATUS, TARGET_ENEMIES, 0)  # Leer
    r = GameStateReader(MemoryReader(lambda _id: memoryview(ram)))
    assert r.is_attack_move(154)
    assert not r.is_attack_move(224)
    assert not r.is_attack_move(0)


if __name__ == "__main__":
    test_legal_excludes_zero_pp()
    test_legal_all_empty_still_has_regular_attack()
    test_masked_argmax_never_picks_empty_slot()
    test_heuristic_cycles_attacks_when_facing()
    test_heuristic_bumps_adjacent_not_turn()
    test_target_in_front_uses_facing_not_nearest_flag()
    test_act_bumps_when_surrounded()
    test_heuristic_skips_status_without_reader_uses_all_usable()
    test_policy_act_masks_q()
    test_adjacent_q_cannot_pace_or_noop()
    test_pp_mask_and_index_in_range()
    test_useless_slot_dropped()
    test_online_td_on_faint_hurts_that_action()
    test_cold_q_keeps_heuristic_until_warm()
    test_stairs_bonus_raises_surviving_action()
    test_attract_and_lure_kill_bonus()
    test_lure_kill_wrong_foe_no_bonus()
    test_lure_kill_dual_prefers_lured_foe()
    test_defeated_enemy_tiles()
    test_pick_primary_kill_tiebreak()
    test_tiebreak_tile_stable()
    test_waza_table_skips_status()
    print("test_combat_mask: ok")
