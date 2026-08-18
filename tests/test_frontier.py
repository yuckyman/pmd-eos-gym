"""Frontier beeline vs explore — no emulator, synthetic fog grids.

    PYTHONPATH=src python3 -m tests.test_frontier
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from agents.frontier_learning import (
    FEATURE_NAMES,
    INITIAL_WEIGHTS,
    LearnedFrontierPolicy,
)
from agents.heuristic import FrontierExplorer, revealed_stairs_xy
from agents.skills import Skill, select_skill


def _blank() -> np.ndarray:
    return np.zeros((32, 56, 8), dtype=np.float32)


def _corridor(g: np.ndarray, y: int, x0: int, x1: int, revealed: bool = True) -> None:
    g[y, x0 : x1 + 1, 0] = 1
    if revealed:
        g[y, x0 : x1 + 1, 2] = 1


def test_beeline_beats_frontier() -> None:
    """Stairs revealed on the right; unexplored walkable on the left.

    Old explorer expanded the left frontier first. Beeline must walk right.
    """
    g = _blank()
    _corridor(g, y=10, x0=5, x1=20)
    g[10, 4, 0] = 1  # unrevealed walkable — a tempting frontier
    g[10, 20, 1] = 1  # stairs (revealed; channel 2 already set)
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (5, 10))
    assert explorer.last_skill == "bfs", explorer.last_skill
    assert move == (6, 10), move
    assert revealed_stairs_xy(g) == (20, 10)


def test_explore_when_stairs_hidden() -> None:
    g = _blank()
    _corridor(g, y=10, x0=5, x1=12)
    g[10, 13, 0] = 1  # unrevealed continuation
    g[10, 20, 0] = 1  # stairs tile exists in RAM…
    g[10, 20, 1] = 1  # …but we only set f_stairs; not revealed
    g[10, 20, 2] = 0
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (8, 10))
    assert explorer.last_skill == "explore", explorer.last_skill
    assert revealed_stairs_xy(g) is None
    assert move == (9, 10), move  # toward the dark at x=13, not the hidden stairs


def test_selector_priority() -> None:
    g = _blank()
    _corridor(g, y=3, x0=1, x1=5)
    g[3, 5, 1] = 1
    assert select_skill(g, enemy_adjacent=True, item_adjacent=True) == Skill.COMBAT
    assert select_skill(g, item_adjacent=True) == Skill.LOOT
    assert select_skill(g) == Skill.NAV_BFS
    g[3, 5, 1] = 0
    assert select_skill(g) == Skill.NAV_EXPLORE


def test_fail_bias_tries_other_dir() -> None:
    """On a frontier, RIGHT is preferred first; after bumps, pick another dark."""
    g = _blank()
    _corridor(g, y=10, x0=8, x1=10)
    g[10, 11, 0] = 1  # dark east
    g[9, 10, 0] = 1   # dark north
    explorer = FrontierExplorer()
    first = explorer.next_move(g, (10, 10))
    assert first == (11, 10), first  # RIGHT first
    explorer.note_fail((10, 10), (11, 10))
    explorer.note_fail((10, 10), (11, 10))  # GIVE_UP
    second = explorer.next_move(g, (10, 10))
    assert second == (10, 9), second  # UP into the other dark


def test_leader_marked_ally_still_steps_into_dark() -> None:
    """Old map_grid put HAS_ALLY on the leader tile. Standing on a fog edge
    then looked occupied, so we walked away (or returned None) instead of
    stepping into the dark."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=12)
    g[10, 12, 7] = 1  # stale leader-as-ally
    g[10, 13, 0] = 1  # dark
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (12, 10))
    assert move == (13, 10), move


def test_partner_on_fog_edge_is_swappable() -> None:
    """Walk into the partner (PMD swap) — do not treat them as a wall."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=12)
    g[10, 13, 0] = 1
    g[10, 13, 2] = 1
    g[10, 13, 7] = 1  # partner
    g[10, 14, 0] = 1  # dark past partner
    explorer = FrontierExplorer()
    far = explorer.next_move(g, (8, 10))
    assert far == (9, 10), far
    near = explorer.next_move(g, (12, 10))
    assert near == (13, 10), near


def test_adjacent_enemy_is_fought() -> None:
    """Any orthogonally adjacent enemy is a fight, even mid-room (not fog)."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=12)
    g[10, 11, 6] = 1  # enemy next to leader, fully revealed
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (10, 10))
    assert explorer.last_skill == "combat", explorer.last_skill
    assert move == (11, 10), move


def test_sandwiched_fights_instead_of_none() -> None:
    """E @ E in a dead-end must not return None."""
    g = _blank()
    _corridor(g, y=16, x0=26, x1=30)
    g[16, 27, 6] = 1
    g[16, 29, 6] = 1
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (28, 16))
    assert move in ((27, 16), (29, 16)), move


def test_enemy_on_fog_edge_is_approached() -> None:
    """Monster on the fog line must not erase the unexplored room.

    Far away: walk toward the approach tile. Adjacent: step into the enemy
    (combat), not return None.
    """
    g = _blank()
    _corridor(g, y=10, x0=5, x1=12)
    g[10, 13, 0] = 1
    g[10, 13, 2] = 1
    g[10, 13, 6] = 1  # enemy
    g[10, 14, 0] = 1  # dark past the enemy
    explorer = FrontierExplorer()
    far = explorer.next_move(g, (8, 10))
    assert far == (9, 10), far
    near = explorer.next_move(g, (12, 10))
    assert near == (13, 10), near


def test_enemy_blocking_only_frontier_is_approached() -> None:
    """A monster in a known choke point must not make exploration return None."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=10)
    g[10, 11, 0] = 1  # dark continuation
    g[10, 8, 6] = 1   # enemy cuts the revealed graph
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (5, 10))
    assert move == (6, 10), move
    move = explorer.next_move(g, (7, 10))
    assert move == (8, 10), move
    assert explorer.last_skill == "combat"


def test_sticky_goal_does_not_reverse() -> None:
    """Fog on both ends of a corridor: commit to one side, do not moonwalk."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=15)
    g[10, 4, 0] = 1   # dark west
    g[10, 16, 0] = 1  # dark east
    explorer = FrontierExplorer()
    a = explorer.next_move(g, (10, 10))
    assert a in ((9, 10), (11, 10)), a
    explorer.note_visit((10, 10))
    if a == (9, 10):
        explorer.note_visit((9, 10))
        b = explorer.next_move(g, (9, 10))
        assert b == (8, 10), b
    else:
        explorer.note_visit((11, 10))
        b = explorer.next_move(g, (11, 10))
        assert b == (12, 10), b


def test_prefers_closest_room_exit() -> None:
    """3×3 room, closer fog on the west wall, hallway exit east.

    Moonwalk bait is the west wall. The exit is the corridor — walk east.
    """
    g = _blank()
    for y in (10, 11, 12):
        for x in (10, 11, 12):
            g[y, x, 0] = 1
            g[y, x, 2] = 1
        g[y, 9, 0] = 1  # unrevealed west (room continues in the dark)
    g[11, 13, 0] = 1
    g[11, 13, 2] = 1
    g[11, 14, 0] = 1
    g[11, 14, 2] = 1
    g[11, 15, 0] = 1  # dark down the hall
    explorer = FrontierExplorer()
    move = explorer.next_move(g, (11, 11))
    assert explorer.last_skill == "explore", explorer.last_skill
    assert move == (12, 11), move  # toward the hall, not west into the wall fog


def test_standing_does_not_change_heading() -> None:
    """Combat in place must not manufacture movement history."""
    e = FrontierExplorer()
    e.note_visit((10, 10))
    e.note_visit((10, 10))
    e.note_visit((10, 10))
    assert e._at == (10, 10)
    assert e._came_from is None
    e.note_visit((11, 10))
    assert e._came_from == (10, 10)


def test_moved_fog_keeps_same_exit() -> None:
    """Two halls. After committing east, the east fog slides one tile farther.

    Closest-to-leader would flip west (we got bumped toward center). Stay east.
    """
    g = _blank()
    for y in (10, 11, 12):
        for x in (10, 11, 12):
            g[y, x, 0] = 1
            g[y, x, 2] = 1
    g[11, 9, 0] = 1
    g[11, 9, 2] = 1
    g[11, 8, 0] = 1  # dark west
    g[11, 13, 0] = 1
    g[11, 13, 2] = 1
    g[11, 14, 0] = 1  # dark east
    explorer = FrontierExplorer()
    a = explorer.next_move(g, (11, 11))
    explorer.note_visit((11, 11))
    if a == (12, 11):
        explorer.note_visit((12, 11))
        g[11, 14, 2] = 1
        g[11, 15, 0] = 1
        b = explorer.next_move(g, (12, 11))
        assert b == (13, 11), (a, b, explorer.goal_xy)
    else:
        assert a == (10, 11), a
        explorer.note_visit((10, 11))
        g[11, 8, 2] = 1
        g[11, 7, 0] = 1
        b = explorer.next_move(g, (10, 11))
        assert b == (9, 11), (a, b, explorer.goal_xy)


def test_no_reverse_when_forward_exists() -> None:
    """Corridor, committed east: the next step must not be the tile we left."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=15)
    g[10, 4, 0] = 1
    g[10, 16, 0] = 1
    explorer = FrontierExplorer()
    a = explorer.next_move(g, (10, 10))
    explorer.note_visit((10, 10))
    explorer.note_visit(a)
    b = explorer.next_move(g, a)
    came = explorer._came_from
    assert b != came, (a, b, came)


def test_no_reverse_after_two_tile_action() -> None:
    """Real 16-frame holds cross two tiles; heading, not equality, defines reverse."""
    g = _blank()
    _corridor(g, y=10, x0=5, x1=15)
    g[10, 4, 0] = 1
    g[10, 16, 0] = 1
    explorer = FrontierExplorer()
    a = explorer.next_move(g, (10, 10))
    explorer.note_visit((10, 10))
    if a == (11, 10):
        explorer.note_visit((12, 10))  # one held RIGHT crossed two cells
        g[10, 16, 2] = 1
        g[10, 17, 0] = 1
        b = explorer.next_move(g, (12, 10))
        assert b == (13, 10), (a, b, explorer.goal_xy)
    else:
        assert a == (9, 10), a
        explorer.note_visit((8, 10))
        g[10, 4, 2] = 1
        g[10, 3, 0] = 1
        b = explorer.next_move(g, (8, 10))
        assert b == (7, 10), (a, b, explorer.goal_xy)


def test_frontier_learning_updates_and_persists() -> None:
    """A stairs terminal changes the chosen frontier features and writes weights."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "frontier.npy"
        p = LearnedFrontierPolicy(path=path, learn=True)
        phi = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        p.choose([((10, 10), phi)])
        before = p.weights.copy()
        p.observe((1, 1), revealed=10, visited=1)
        p.observe((2, 1), revealed=13, visited=2)
        p.finish_episode("stairs")
        assert p.updates == 1
        assert np.any(p.weights != before)
        assert path.is_file()
        loaded = LearnedFrontierPolicy.load(path, epsilon=0)
        assert np.allclose(loaded.weights, p.weights)


def test_initial_frontier_weights_are_not_position_table() -> None:
    """The learned object is a small transferable feature vector."""
    assert INITIAL_WEIGHTS.shape == (len(FEATURE_NAMES),)
    assert len(INITIAL_WEIGHTS) < 16


def main() -> int:
    test_beeline_beats_frontier()
    print("[frontier] PASS beeline over leftover frontier")
    test_explore_when_stairs_hidden()
    print("[frontier] PASS hidden stairs stay unknown")
    test_selector_priority()
    print("[frontier] PASS combat > loot > bfs > explore")
    test_fail_bias_tries_other_dir()
    print("[frontier] PASS fail bias rotates off RIGHT")
    test_leader_marked_ally_still_steps_into_dark()
    print("[frontier] PASS leader HAS_ALLY does not erase fog edge")
    test_partner_on_fog_edge_is_swappable()
    print("[frontier] PASS partner on fog edge is swapped through")
    test_enemy_on_fog_edge_is_approached()
    print("[frontier] PASS enemy on fog edge is approached / fought")
    test_enemy_blocking_only_frontier_is_approached()
    print("[frontier] PASS enemy blocking known graph is approached")
    test_adjacent_enemy_is_fought()
    print("[frontier] PASS adjacent enemy is fought")
    test_sandwiched_fights_instead_of_none()
    print("[frontier] PASS sandwich fights instead of None")
    test_sticky_goal_does_not_reverse()
    print("[frontier] PASS sticky fog goal does not reverse")
    test_prefers_closest_room_exit()
    print("[frontier] PASS closest corridor/exit beats room-wall fog")
    test_standing_does_not_change_heading()
    print("[frontier] PASS standing still does not change heading")
    test_moved_fog_keeps_same_exit()
    print("[frontier] PASS moved fog keeps the same exit")
    test_no_reverse_when_forward_exists()
    print("[frontier] PASS no reverse when forward exists")
    test_no_reverse_after_two_tile_action()
    print("[frontier] PASS no reverse after a two-tile held action")
    test_frontier_learning_updates_and_persists()
    print("[frontier] PASS learned weights update and persist")
    test_initial_frontier_weights_are_not_position_table()
    print("[frontier] PASS frontier learner is a compact feature model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
