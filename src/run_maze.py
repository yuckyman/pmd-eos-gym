#!/usr/bin/env python3
"""Fog-of-war maze generalization: train tabular Q on floor_1, eval on both.

The previous tabular Q overfit to floor 1 (memorized the path to one stair
tile). This experiment tests whether a fog-of-war observation + a compact,
RELATIVE feature state generalizes to a held-out floor (floor_2, different
maze layout).

State features (built from the env's map grid + RAM state, per task spec):
  - coarse leader cell (8x8 buckets of the 56x32 grid)
  - stairs_revealed bit (only meaningful once the leader has seen the stairs)
  - quantized dx/dy from leader to the REVEALED stairs (5 buckets each; the
    "unknown" bucket when stairs are not revealed)
  - explored_fraction bucket (revealed walkable / total walkable, x10)

Rewards come from the env: +1/tile novelty, +100 on stairs, -0.1/step.

Baselines: uniform-random and FrontierExplorer (heuristic reveal-the-maze).
Metrics per (floor, method): reach %, avg steps (reached eps), avg explored %.
Q table saved to tests/rl/maze_q.npy; log to tests/rl/maze_run.log.

Host run:
    PYTHONPATH=src:dev python3 -m run_maze [--episodes 60] [--budget-min 25]
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agents.heuristic import FrontierExplorer, revealed_stairs_xy  # noqa: E402
from environment.actions import (  # noqa: E402
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    dir_from_delta,
    encode_action,
)
from environment.pmd_env import PmdEnv  # noqa: E402
from environment.wrappers import MazeTask  # noqa: E402
from rl.linear_q import TileCodedQ  # noqa: E402


class MazeEnv(MazeTask):
    """MazeTask plus the 4-tuple step / reader helpers this trainer still uses."""

    def __init__(
        self,
        state_path,
        rom_path=None,
        core_path=None,
        action_repeat=16,
        max_steps=600,
        actions: str = "full",
    ):
        env = PmdEnv(
            state_path=state_path,
            rom_path=rom_path,
            core_path=core_path,
            action_repeat=action_repeat,
        )
        super().__init__(env, max_steps=max_steps)
        self.n_actions = 4 if actions == "movement" else 8

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return obs

    def step(self, action: int):
        obs, r, term, trunc, info = super().step(int(action))
        return obs, r, term or trunc, info

    @property
    def _reader(self):
        return self.unwrapped.reader

    def set_stream_renderer(self, renderer) -> None:
        self.unwrapped.set_stream_renderer(renderer)

    def set_view(self, view) -> None:
        self.unwrapped.set_view(view)

    def frame(self):
        return self.unwrapped.frame()

    def use_move(self, n: int) -> None:
        self.unwrapped.step(encode_action("move", slot=n))


CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
FLOOR_1 = "tests/scr/exp_0300.state"  # floor 1, leader 7 tiles from stairs (floor_1.state starts ON the stairs = degenerate)
FLOOR_2 = "tests/scr/floor_2.state"
LOG_PATH = "tests/rl/maze_run.log"
Q_PATH = "tests/rl/maze_q.npy"

GRID_W, GRID_H = 56, 32  # cols, rows
CELL_X, CELL_Y = 8, 8  # coarse position buckets
DX_BUCKETS = 5  # quantized dx/dy to revealed stairs
FRAC_BUCKETS = 10
N_STATES = CELL_X * CELL_Y * 2 * DX_BUCKETS * DX_BUCKETS * FRAC_BUCKETS
MOVE4 = (
    encode_action("walk", dir=DIR_UP),
    encode_action("walk", dir=DIR_DOWN),
    encode_action("walk", dir=DIR_LEFT),
    encode_action("walk", dir=DIR_RIGHT),
)
N_ACTIONS = 8  # 8-dir walk
N_ACTIONS_RUNTIME = 8


def _to_env_action(a: int) -> int:
    if N_ACTIONS_RUNTIME <= 4:
        return MOVE4[int(a) % 4]
    return encode_action("walk", dir=int(a) % 8)

LR = 0.2
GAMMA = 0.95
EPS_START = 0.4
EPS_END = 0.05
EPS_DECAY = 0.99


def _log(line: str, fh) -> None:
    print(line, flush=True, file=sys.stderr)
    fh.write(line + "\n")
    fh.flush()


def bfs_to(grid: np.ndarray, start: tuple[int, int], target: tuple[int, int]):
    """BFS over revealed walkable tiles; return the first (x, y) step toward
    target, or None. Same conventions as FrontierExplorer (grid[y][x])."""
    from collections import deque

    rows, cols = 32, 56
    sx, sy = start[0], start[1]
    tx, ty = target[0], target[1]
    if not (0 <= sx < cols and 0 <= sy < rows):
        return None

    def rw(y, x):
        return 0 <= y < rows and 0 <= x < cols \
            and int(grid[y, x, 0]) == 1 and bool(grid[y, x, 2])

    if not rw(ty, tx):
        return None
    parent = {(sy, sx): None}
    q = deque([(sy, sx)])
    found = None
    while q:
        cy, cx = q.popleft()
        if (cy, cx) == (ty, tx):
            found = (cy, cx)
            break
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, -1), (-1, 1)):
            nxt = (cy + dy, cx + dx)
            if rw(*nxt) and nxt not in parent:
                parent[nxt] = (cy, cx)
                q.append(nxt)
    if found is None:
        return None
    step = found
    while parent[step] != (sy, sx):
        step = parent[step]
    return (step[1], step[0])


def build_state(grid: np.ndarray, s, explored_frac: float) -> int:
    """Compact, generalizing tabular state index (see module docstring)."""
    cx = min(s.leader_x // (GRID_W // CELL_X), CELL_X - 1)
    cy = min(s.leader_y // (GRID_H // CELL_Y), CELL_Y - 1)
    cell = cy * CELL_X + cx
    stair = revealed_stairs_xy(grid)
    if stair is not None:
        stairs_rev = 1
        sx, sy = stair
        dx = int(np.clip(np.round((sx - s.leader_x) / 4.0), -2, 2)) + 2
        dy = int(np.clip(np.round((sy - s.leader_y) / 4.0), -2, 2)) + 2
    else:
        stairs_rev = 0
        dx = dy = DX_BUCKETS // 2  # unknown direction
    frac = min(int(explored_frac * FRAC_BUCKETS), FRAC_BUCKETS - 1)
    return ((((cell * 2 + stairs_rev) * DX_BUCKETS + dx) * DX_BUCKETS + dy)
            * FRAC_BUCKETS + frac)


class _FS:
    """Feature-state consumed by TileCodedQ (tile-coding inputs)."""
    __slots__ = ("leader_x", "leader_y", "stairs_revealed", "dx", "dy", "frac_bucket")
    def __init__(self, x, y, revealed, dx, dy, frac):
        self.leader_x, self.leader_y = x, y
        self.stairs_revealed, self.dx, self.dy = revealed, dx, dy
        self.frac_bucket = frac


def observed_features(env, grid: np.ndarray, s, CELL=4) -> _FS:
    """Build tile-coded feature-state from the fog grid (no hidden stairs_pos)."""
    stair = revealed_stairs_xy(grid)
    revealed = stair is not None
    if revealed:
        sx, sy = stair
        dx = int(np.clip(round((sx - s.leader_x) / CELL), -28, 28))
        dy = int(np.clip(round((sy - s.leader_y) / CELL), -16, 16))
    else:
        dx = dy = 0
    frac = int(min(env.revealed / env.total_walkable * 5, 4)) if env.total_walkable else 0
    return _FS(s.leader_x, s.leader_y, revealed, dx, dy, frac)


def observed_state(env, grid: np.ndarray, s) -> int:
    frac = env.revealed / env.total_walkable if env.total_walkable else 0.0
    return build_state(grid, s, frac)


class TabularQ:
    def __init__(self) -> None:
        self.q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.eps = EPS_START

    def choose(self, st: int, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(N_ACTIONS))
        return int(np.argmax(self.q[st]))

    def update(self, st, a, r, st1, done: bool) -> None:
        target = r + (0.0 if done else GAMMA * float(np.max(self.q[st1])))
        self.q[st, a] += LR * (target - self.q[st, a])

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * EPS_DECAY)


def run_episode(env: MazeEnv, agent, mode: str, max_steps: int, rng,
                explorer=None, renderer=None, state_builder=None) -> dict:
    """mode: 'q' (choose via agent, update), 'random', 'frontier'."""
    env.reset()
    grid = env._reader.map_grid()
    s = env._reader.read_state()
    st = (state_builder or observed_state)(env, grid, s)
    total_r = 0.0
    info = {"on_stairs": False, "explored_frac": 0.0, "steps": 0}
    last_moved_step = 0
    rows, cols = 32, 56
    hp0 = s.hp or 0
    belly0 = s.belly or 0
    prev_hp, prev_belly = hp0, belly0
    hp_lost = belly_lost = moves_used = 0
    _last_rend = 0.0
    while info["steps"] < max_steps:
        if mode == "random":
            a = int(rng.integers(N_ACTIONS_RUNTIME))  # random over the active action space
        elif mode == "frontier":
            move = explorer.next_move(grid, (s.leader_x, s.leader_y))
            # stall fallback: corridor enemy can freeze map-only BFS; retry
            # toward the *revealed* stairs square (not hidden stairs_pos).
            stair = revealed_stairs_xy(grid)
            stall = (info["steps"] - last_moved_step) > 15
            if (move is None or stall) and stair is not None:
                step_to = bfs_to(grid, (s.leader_x, s.leader_y), stair)
                if step_to is not None:
                    move = step_to
            if move is None:
                break  # nothing to explore/reach
            dx, dy = move[0] - s.leader_x, move[1] - s.leader_y
            d = dir_from_delta(dx, dy)
            if d is None:
                break
            a = d if N_ACTIONS_RUNTIME > 4 else {
                DIR_UP: 0, DIR_DOWN: 1, DIR_LEFT: 2, DIR_RIGHT: 3
            }.get(d)
            if a is None:
                break
        else:  # q
            a = agent.choose(st, rng)
        obs, r, done, info = env.step(_to_env_action(a))
        total_r += r
        if info["moved"]:
            last_moved_step = info["steps"]
        # per-step performance metrics
        cur = info["state"]
        if cur.hp is not None and prev_hp is not None and cur.hp < prev_hp:
            hp_lost += prev_hp - cur.hp
        if cur.belly is not None and prev_belly is not None and cur.belly < prev_belly:
            belly_lost += prev_belly - cur.belly
        prev_hp, prev_belly = cur.hp, cur.belly
        if isinstance(a, int) and a >= 4:
            moves_used += 1
        if renderer is not None and time.time() - _last_rend > 0.02:
            renderer.frame(env.frame())
            _last_rend = time.time()
        if mode == "frontier" and not info["moved"] and not done:
            # blocked: is an enemy sitting on the requested tile?
            enemy_on_target = any(
                e[2] == move[0] and e[3] == move[1]
                for e in env._reader.enemies()
            )
            if enemy_on_target:
                # corridor blocked by an enemy: fight it with Tackle (move 1);
                # the leader just bumped toward it, so it faces the enemy
                for _ in range(5):
                    env.use_move(0)
                    obs, r, done, info = env.step(_to_env_action(a))  # re-attempt the blocked dir
                    total_r += r
                    if info["moved"] or done:
                        break
            else:
                # wall: try the other directions for progress
                for alt in range(4):
                    if alt == a:
                        continue
                    obs, r, done, info = env.step(_to_env_action(alt))
                    total_r += r
                    if info["moved"] or done:
                        break
        grid = env._reader.map_grid()
        s = info["state"]
        st1 = (state_builder or observed_state)(env, grid, s)
        if mode == "q":
            agent.update(st, a, r, st1, done)
        st = st1
        if done:
            break
    return {
        "reach": int(bool(info.get("on_stairs"))),
        "steps": info["steps"],
        "explored": info["explored_frac"],
        "total_r": total_r,
        "hp_lost": hp_lost,
        "belly_lost": belly_lost,
        "moves_used": moves_used,
        "modal_exits": info.get("modal_exits", 0),
        "failed_moves": info.get("failed_moves", 0),
        "hp0": hp0,
        "belly0": belly0,
    }


def evaluate(env: MazeEnv, mode: str, n_eps: int, max_steps: int, rng,
             agent=None, renderer=None, state_builder=None) -> dict:
    """Run n_eps deterministic-ish episodes (random is averaged)."""
    explorer = FrontierExplorer() if mode == "frontier" else None
    res = [run_episode(env, agent, mode, max_steps, rng, explorer, renderer, state_builder)
           for _ in range(n_eps)]
    reach = sum(r["reach"] for r in res) / len(res)
    reached_steps = [r["steps"] for r in res if r["reach"]]
    return {
        "reach_pct": 100.0 * reach,
        "avg_steps": (sum(reached_steps) / len(reached_steps)
                      if reached_steps else float("nan")),
        "avg_explored_pct": 100.0 * np.mean([r["explored"] for r in res]),
        "avg_reward": np.mean([r["total_r"] for r in res]),
        "n_eps": n_eps,
        "total_steps": sum(r["steps"] for r in res),
        "total_hp_lost": sum(r["hp_lost"] for r in res),
        "total_belly_lost": sum(r["belly_lost"] for r in res),
        "total_moves": sum(r["moves_used"] for r in res),
        "total_modal_exits": sum(r.get("modal_exits", 0) for r in res),
        "total_failed_moves": sum(r.get("failed_moves", 0) for r in res),
        "res": res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60,
                    help="training episodes on floor_1")
    ap.add_argument("--budget-min", type=float, default=25.0,
                    help="wall-clock training budget in minutes (whichever first)")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--eval-eps", type=int, default=3,
                    help="eval episodes (random uses more)")
    ap.add_argument("--render", action="store_true",
                    help="open an SDL window (default) or terminal video with --engine ghostty|herdr")
    ap.add_argument(
        "--engine",
        choices=["auto", "sdl", "ghostty", "herdr"],
        default="auto",
        help="watch backend: auto/sdl = OS window; ghostty/herdr = terminal",
    )
    ap.add_argument("--pane", default=None, help="herdr pane id (only with --engine herdr)")
    ap.add_argument("--actions", choices=["full", "movement"], default="movement",
                    help="movement = 4 directions only (no MOVE menu actions)")
    ap.add_argument("--learner", choices=["tabular", "linear"], default="linear",
                    help="Q learner: linear (tile-coded, generalizes) or tabular (baseline)")
    args = ap.parse_args()

    from emulator import SdlView, ViewClosed
    from rl.lock import acquire as _acq, release as _rel
    from rl.render import (
        RenderMode,
        detach_stderr_from_tty,
        make_stream_renderer,
        maybe_spawn_ghostty_for_render,
    )

    engine = "sdl" if args.engine == "auto" else args.engine
    if args.render and maybe_spawn_ghostty_for_render(
        sys.argv[1:], engine, module="run_maze", title="pmd-maze",
    ):
        return 0

    term_video = args.render and engine in ("ghostty", "herdr")
    if term_video:
        detach_stderr_from_tty(LOG_PATH)

    _acq()  # one-at-a-time: refuse if another RL process runs
    renderer = None
    view = None
    if term_video:
        renderer = make_stream_renderer(
            RenderMode.BARE, pane=args.pane, engine=engine,
        )
    elif args.render:
        view = SdlView.open("pmd-maze")

    fh = open(LOG_PATH, "a")
    _log(f"\n===== maze generalization run {time.strftime('%Y-%m-%d %H:%M:%S')} =====", fh)
    _log(f"train episodes={args.episodes} budget={args.budget_min}min "
         f"max_steps={args.max_steps}", fh)
    rng = np.random.default_rng(0)
    global N_ACTIONS_RUNTIME
    n_actions = 4 if args.actions == "movement" else N_ACTIONS
    N_ACTIONS_RUNTIME = n_actions

    def make_env(state_path: str, max_steps: int | None = None) -> MazeEnv:
        env = MazeEnv(state_path=state_path, rom_path=ROM, core_path=CORE,
                      max_steps=max_steps or args.max_steps, actions=args.actions)
        if renderer is not None:
            env.set_stream_renderer(renderer)
        if view is not None:
            env.set_view(view)
        return env

    # ---- baselines ----------------------------------------------------
    _log("\n-- baselines (per floor) --", fh)
    base = {}
    frontier_max = min(args.max_steps, 500)  # frontier: bounded budget
    for name, path in (("floor_1", FLOOR_1), ("floor_2", FLOOR_2)):
        env = make_env(path, frontier_max)
        try:
            rand = evaluate(env, "random", 5, min(args.max_steps, 250), rng, renderer=renderer)
            _log(f"[{name}] random: reach={rand['reach_pct']:.0f}% "
                 f"steps={rand['avg_steps']:.0f} explored={rand['avg_explored_pct']:.0f}%",
                 fh)
            front = evaluate(env, "frontier", 1, frontier_max, rng, renderer=renderer)
            _log(f"[{name}] frontier: reach={front['reach_pct']:.0f}% "
                 f"steps={front['avg_steps']:.0f} explored={front['avg_explored_pct']:.0f}%",
                 fh)
            base[name] = {"random": rand, "frontier": front}
        finally:
            env.close()

    # ---- train on floor_1 ---------------------------------------------
    _log(f"\n-- training {args.learner} Q on floor_1 ({args.episodes} eps) --", fh)
    if args.learner == "linear":
        from rl.linear_q import TileCodedQ
        agent = TileCodedQ(n_actions)
        state_builder = observed_features
    else:
        agent = TabularQ()  # tabular shape uses N_ACTIONS internally
        state_builder = observed_state
    env = make_env(FLOOR_1)
    t0 = time.time()
    try:
        for ep in range(1, args.episodes + 1):
            res = run_episode(env, agent, "q", args.max_steps, rng, renderer=renderer, state_builder=state_builder)
            agent.decay()
            if ep % 10 == 0 or ep == 1:
                _log(f"  ep {ep:3d} reward={res['total_r']:8.1f} "
                     f"reach={res['reach']} explored={100*res['explored']:.0f}% "
                     f"eps={agent.eps:.2f} t={time.time()-t0:.0f}s", fh)
            if time.time() - t0 > args.budget_min * 60:
                _log(f"  budget hit at ep {ep}", fh)
                break
    finally:
        env.close()
    np.save(Q_PATH, agent.theta if args.learner == "linear" else agent.q)
    _log(f"learner weights saved -> {Q_PATH}", fh)

    # ---- evaluate (eps=0) on both floors --------------------------------
    _log("\n-- eval (greedy) --", fh)
    agent.eps = 0.0
    evals = {}
    for name, path in (("floor_1", FLOOR_1), ("floor_2", FLOOR_2)):
        env = make_env(path)
        try:
            ev = evaluate(env, "q", args.eval_eps, args.max_steps, rng, agent, renderer=renderer, state_builder=state_builder)
            evals[name] = ev
            _log(f"[{name}] Q(greedy): reach={ev['reach_pct']:.0f}% "
                 f"steps={ev['avg_steps']:.0f} explored={ev['avg_explored_pct']:.0f}% "
                 f"reward={ev['avg_reward']:.0f}", fh)
        finally:
            env.close()

    _log("\n-- summary (reach % | avg steps | explored %) --", fh)
    for name in ("floor_1", "floor_2"):
        b = base[name]
        q = evals[name]
        _log(f"{name}: random={b['random']['reach_pct']:.0f}%/{b['random']['avg_steps']:.0f}/{b['random']['avg_explored_pct']:.0f}% | "
             f"frontier={b['frontier']['reach_pct']:.0f}%/{b['frontier']['avg_steps']:.0f}/{b['frontier']['avg_explored_pct']:.0f}% | "
             f"Q={q['reach_pct']:.0f}%/{q['avg_steps']:.0f}/{q['avg_explored_pct']:.0f}%", fh)

    _log("\n-- performance metrics (Q greedy eval) --", fh)
    for name in ("floor_1", "floor_2"):
        q = evals[name]
        n = max(q["n_eps"], 1)
        steps = q["total_steps"]; hp = q["total_hp_lost"]; belly = q["total_belly_lost"]
        moves = q["total_moves"]; reached = q["res"]
        steps_clear = [r["steps"] for r in reached if r["reach"]]
        hp_per = hp / max(steps, 1)
        belly_per = belly / max(steps, 1)
        moves_per = moves / n
        clear_avg = (sum(steps_clear) / len(steps_clear)) if steps_clear else float("nan")
        _log(f"[{name}] steps_to_floor_clear(avg)={clear_avg:.1f} | "
             f"dungeon_clearing_total_steps={steps} | "
             f"total_hp_lost={hp} (hp/step={hp_per:.3f}) | "
             f"total_hunger_gained={belly} (belly/step={belly_per:.3f}) | "
             f"moves_used/ep={moves_per:.1f} | modal_exits={q['total_modal_exits']} | "
             f"failed_moves={q['total_failed_moves']} | "
             f"n_eps={n}", fh)
    if renderer is not None:
        renderer.close()
    if view is not None:
        view.close()
    _rel()
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
