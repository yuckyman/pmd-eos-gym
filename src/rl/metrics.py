"""Crawl metrics: everything the agent can be observed on while it explores.

This is the single source of truth for the debug/monitor watch panel. Every
field is derived from emulated RAM (src/environment/game_state.py) or from the
MazeEnv's episode counters — no pixels. The watch UI reads `snapshot()` and
renders it (see format_metrics for a tidy two-column panel layout).

Metrics available while the agent crawls:
  entity       leader (x,y), stairs (x,y), dist_to_stairs, belly/max, famished,
               hp, hunger_tracker
  moves        leader's 4 move PP + usable flags
  map          revealed tiles, total walkable, explored fraction, enemy/item/trap
               counts (from the fog map grid)
  episode      episode #, step #, epsilon (if training), novelty this step
  rewards      novelty, stairs, modal-penalty, miss-penalty, step-penalty, total
  events       on_stairs, end_floor (floor advance), modal_exits, failed_moves
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np


@dataclass
class CrawlMetrics:
    # entity / dungeon state
    leader_x: int = 0
    leader_y: int = 0
    stairs_x: int = 0
    stairs_y: int = 0
    dist_to_stairs: int = -1
    belly: int | None = None
    max_belly: int | None = None
    famished: bool = False
    hp: int | None = None
    hunger_tracker: int = 0
    # moves
    move_pps: tuple = (0, 0, 0, 0)
    move_usable: tuple = (False, False, False, False)
    # map / exploration
    revealed: int = 0
    total_walkable: int = 0
    explored_frac: float = 0.0
    enemy_count: int = 0
    item_count: int = 0
    trap_count: int = 0
    # episode dynamics
    episode: int = 0
    step: int = 0
    epsilon: float = 0.0
    novelty: int = 0  # new tiles revealed this step
    action: str = "-"
    # rewards (this step's components + running total)
    r_novelty: float = 0.0
    r_stairs: float = 0.0
    r_modal: float = 0.0
    r_miss: float = 0.0
    r_step: float = 0.0
    total_reward: float = 0.0
    # events
    on_stairs: bool = False
    end_floor: bool = False
    modal_exits: int = 0
    failed_moves: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def snapshot(reader, grid: np.ndarray | None, *, state=None, env=None,
             episode: int = 0, step: int = 0, epsilon: float = 0.0,
             action: str = "-", reward_parts: dict | None = None,
             total_reward: float = 0.0) -> CrawlMetrics:
    """Build a CrawlMetrics from a GameStateReader (+ optional env for counters).

    ``state`` is the DungeonState from reader.read_state() (pass it to avoid a
    second RAM read); ``env`` is the MazeEnv for revealed/novelty/episode counters.
    """
    m = CrawlMetrics()
    if state is None:
        state = reader.read_state()
    m.leader_x, m.leader_y = state.leader_x, state.leader_y
    m.stairs_x, m.stairs_y = state.stairs_x, state.stairs_y
    m.dist_to_stairs = state.stairs_dist
    m.belly, m.max_belly = state.belly, state.max_belly
    m.famished = bool(state.famished)
    m.hp = state.hp
    m.hunger_tracker = state.hunger_tracker
    m.move_pps = tuple(state.move_pps)
    m.move_usable = tuple(state.move_usable)
    m.on_stairs = bool(state.valid and state.stairs_dist == 0)
    m.end_floor = bool(state.end_floor)

    if grid is not None:
        # revealed / total / explored from the fog map grid channels
        m.revealed = int(grid[:, :, 2].sum())
        m.total_walkable = int((grid[:, :, 0] == 1).sum())
        m.explored_frac = (m.revealed / m.total_walkable) if m.total_walkable else 0.0
        m.enemy_count = int(grid[:, :, 6].sum())
        m.item_count = int(grid[:, :, 4].sum())
        m.trap_count = int(grid[:, :, 5].sum())

    if env is not None:
        m.episode = getattr(env, "episode", 0)
        m.novelty = max(0, getattr(env, "revealed", 0) - getattr(env, "_prev_revealed", 0))
        m.modal_exits = getattr(env, "_modal_exits", 0)
        m.failed_moves = getattr(env, "_failed_moves", 0)
    m.episode = episode or m.episode
    m.step = step
    m.epsilon = epsilon
    m.action = action
    rp = reward_parts or {}
    m.r_novelty, m.r_stairs = rp.get("novelty", 0.0), rp.get("stairs", 0.0)
    m.r_modal, m.r_miss = rp.get("modal", 0.0), rp.get("miss", 0.0)
    m.r_step, m.total_reward = rp.get("step", 0.0), total_reward
    return m


def format_lines(m: CrawlMetrics, width: int = 42) -> list[str]:
    """Render the metrics as tidy text lines for the debug/watch panel."""
    L: list[str] = []
    L.append(f"ep {m.episode:>3} step {m.step:>4} eps {m.epsilon:.2f}")
    L.append(f"pos ({m.leader_x:2d},{m.leader_y:2d}) stairs ({m.stairs_x:2d},{m.stairs_y:2d})")
    L.append(f"dist {m.dist_to_stairs:>2d} {'ON-STAIRS' if m.on_stairs else ''}"
             f"{' END-FLOOR' if m.end_floor else ''}".rstrip())
    L.append(f"belly {m.belly}/{m.max_belly} hp {m.hp} famish {int(m.famished)}")
    pp = " ".join(f"{'*' if u else '-'}({p})" for p, u in zip(m.move_pps, m.move_usable))
    L.append(f"moves {pp}")
    L.append(f"explored {m.revealed}/{m.total_walkable} ({100*m.explored_frac:.0f}%)")
    L.append(f"enemies {m.enemy_count} items {m.item_count} traps {m.trap_count}")
    L.append(f"act {m.action:<5} novelty {m.novelty}")
    L.append(f"r {m.total_reward:+7.1f} (nov {m.r_novelty:+.1f} st {m.r_stairs:+.1f}"
             f" md {m.r_modal:+.1f} miss {m.r_miss:+.1f} step {m.r_step:+.1f})")
    L.append(f"modal_exits {m.modal_exits} failed_moves {m.failed_moves}")
    return L
