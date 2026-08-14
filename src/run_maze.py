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

from agents.heuristic import FrontierExplorer  # noqa: E402
from rl.env_maze import ACTIONS, MazeEnv  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
FLOOR_1 = "tests/scr/floor_1.state"
FLOOR_2 = "tests/scr/floor_2.state"
LOG_PATH = "tests/rl/maze_run.log"
Q_PATH = "tests/rl/maze_q.npy"

GRID_W, GRID_H = 56, 32  # cols, rows
CELL_X, CELL_Y = 8, 8  # coarse position buckets
DX_BUCKETS = 5  # quantized dx/dy to revealed stairs
FRAC_BUCKETS = 10
N_STATES = CELL_X * CELL_Y * 2 * DX_BUCKETS * DX_BUCKETS * FRAC_BUCKETS
N_ACTIONS = 8  # UP/DOWN/LEFT/RIGHT + MOVE1..MOVE4

LR = 0.2
GAMMA = 0.95
EPS_START = 0.4
EPS_END = 0.05
EPS_DECAY = 0.99


def _log(line: str, fh) -> None:
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def build_state(grid: np.ndarray, s, explored_frac: float) -> int:
    """Compact, generalizing tabular state index (see module docstring)."""
    cx = min(s.leader_x // (GRID_W // CELL_X), CELL_X - 1)
    cy = min(s.leader_y // (GRID_H // CELL_Y), CELL_Y - 1)
    cell = cy * CELL_X + cx
    sx, sy = s.stairs_x, s.stairs_y
    stairs_rev = 0
    if 0 <= sx < GRID_W and 0 <= sy < GRID_H:
        stairs_rev = int(grid[sy, sx, 2])
    if stairs_rev:
        dx = int(np.clip(np.round((sx - s.leader_x) / 4.0), -2, 2)) + 2
        dy = int(np.clip(np.round((sy - s.leader_y) / 4.0), -2, 2)) + 2
    else:
        dx = dy = DX_BUCKETS // 2  # unknown direction
    frac = min(int(explored_frac * FRAC_BUCKETS), FRAC_BUCKETS - 1)
    return ((((cell * 2 + stairs_rev) * DX_BUCKETS + dx) * DX_BUCKETS + dy)
            * FRAC_BUCKETS + frac)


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
                explorer=None) -> dict:
    """mode: 'q' (choose via agent, update), 'random', 'frontier'."""
    env.reset()
    grid = env._reader.map_grid()
    s = env._reader.read_state()
    st = observed_state(env, grid, s)
    total_r = 0.0
    info = {"on_stairs": False, "explored_frac": 0.0, "steps": 0}
    while info["steps"] < max_steps:
        if mode == "random":
            a = int(rng.integers(8))  # 8 actions incl. moves
        elif mode == "frontier":
            move = explorer.next_move(grid, (s.leader_x, s.leader_y))
            if move is None:
                break  # fully explored / no path -> give up
            dx, dy = move[0] - s.leader_x, move[1] - s.leader_y
            btn = {(-1, 0): "LEFT", (1, 0): "RIGHT", (0, -1): "UP",
                   (0, 1): "DOWN"}.get((dx, dy))
            if btn is None:
                break
            # enemies can block a tile (bump = attack, no movement); try the
            # requested direction first, then fall back to the other three
            a = {"UP": 0, "DOWN": 1, "LEFT": 2, "RIGHT": 3}[btn]
        else:  # q
            a = agent.choose(st, rng)
        obs, r, done, info = env.step(a)
        total_r += r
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
                    obs, r, done, info = env.step(a)  # re-attempt the blocked dir
                    total_r += r
                    if info["moved"] or done:
                        break
            else:
                # wall: try the other directions for progress
                for alt in range(4):
                    if alt == a:
                        continue
                    obs, r, done, info = env.step(alt)
                    total_r += r
                    if info["moved"] or done:
                        break
        grid = env._reader.map_grid()
        s = info["state"]
        st1 = observed_state(env, grid, s)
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
    }


def evaluate(env: MazeEnv, mode: str, n_eps: int, max_steps: int, rng,
             agent=None) -> dict:
    """Run n_eps deterministic-ish episodes (random is averaged)."""
    explorer = FrontierExplorer() if mode == "frontier" else None
    res = [run_episode(env, agent, mode, max_steps, rng, explorer)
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
    args = ap.parse_args()

    fh = open(LOG_PATH, "a")
    _log(f"\n===== maze generalization run {time.strftime('%Y-%m-%d %H:%M:%S')} =====", fh)
    _log(f"train episodes={args.episodes} budget={args.budget_min}min "
         f"max_steps={args.max_steps}", fh)
    rng = np.random.default_rng(0)

    def make_env(state_path: str, max_steps: int | None = None) -> MazeEnv:
        return MazeEnv(state_path=state_path, rom_path=ROM, core_path=CORE,
                       max_steps=max_steps or args.max_steps)

    # ---- baselines ----------------------------------------------------
    _log("\n-- baselines (per floor) --", fh)
    base = {}
    frontier_max = args.max_steps * 2  # frontier fights blockers: generous budget
    for name, path in (("floor_1", FLOOR_1), ("floor_2", FLOOR_2)):
        env = make_env(path, frontier_max)
        try:
            rand = evaluate(env, "random", 10, args.max_steps, rng)
            _log(f"[{name}] random: reach={rand['reach_pct']:.0f}% "
                 f"steps={rand['avg_steps']:.0f} explored={rand['avg_explored_pct']:.0f}%",
                 fh)
            front = evaluate(env, "frontier", 1, frontier_max, rng)
            _log(f"[{name}] frontier: reach={front['reach_pct']:.0f}% "
                 f"steps={front['avg_steps']:.0f} explored={front['avg_explored_pct']:.0f}%",
                 fh)
            base[name] = {"random": rand, "frontier": front}
        finally:
            env.close()

    # ---- train on floor_1 ---------------------------------------------
    _log(f"\n-- training tabular Q on floor_1 ({args.episodes} eps) --", fh)
    agent = TabularQ()
    env = make_env(FLOOR_1)
    t0 = time.time()
    try:
        for ep in range(1, args.episodes + 1):
            res = run_episode(env, agent, "q", args.max_steps, rng)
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
    np.save(Q_PATH, agent.q)
    _log(f"Q table saved -> {Q_PATH} (nonzero states: "
         f"{int(np.count_nonzero(np.max(agent.q, axis=1)))})", fh)

    # ---- evaluate (eps=0) on both floors --------------------------------
    _log("\n-- eval (greedy) --", fh)
    agent.eps = 0.0
    evals = {}
    for name, path in (("floor_1", FLOOR_1), ("floor_2", FLOOR_2)):
        env = make_env(path)
        try:
            ev = evaluate(env, "q", args.eval_eps, args.max_steps, rng, agent)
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
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
