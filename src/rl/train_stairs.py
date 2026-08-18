"""Tabular Q training for ReachStairsEnv."""

from __future__ import annotations

import sys
import time

import numpy as np

from rl.env import GRID_H, GRID_W, MAX_STEPS, ReachStairsEnv
from rl.render import RenderMode

ALPHA = 0.3
GAMMA = 0.9
EPS_START = 0.4
EPS_END = 0.02
EPS_DECAY = 0.998


class TabularQ:
    def __init__(self) -> None:
        self.q = np.zeros((GRID_W * GRID_H, 4), dtype=np.float64)
        self.eps = EPS_START

    def choose(self, obs: np.ndarray, rng: np.random.Generator) -> int:
        s = self._idx(obs)
        if rng.random() < self.eps:
            return int(rng.integers(4))
        return int(np.argmax(self.q[s]))

    def update(self, s0, a, r, s1, done: bool) -> None:
        i = self._idx(s0)
        j = self._idx(s1)
        target = r + (0.0 if done else GAMMA * float(np.max(self.q[j])))
        self.q[i, a] += ALPHA * (target - self.q[i, a])

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * EPS_DECAY)

    @staticmethod
    def _idx(obs: np.ndarray) -> int:
        x, y = int(obs[0]), int(obs[1])
        return y * GRID_W + x


def train_stairs(
    env: ReachStairsEnv,
    agent: TabularQ,
    rng,
    episode_count: int,
    renderer,
    t_start: float,
    max_steps: int = MAX_STEPS,
    n_baseline: int = 3,
) -> None:
    base_steps = []
    for ep in range(n_baseline):
        env.reset()
        steps = 0
        done = False
        while not done and steps < max_steps:
            _, _, done, _ = env.step(int(rng.integers(4)))
            steps += 1
        base_steps.append(steps)
        print(
            f"[stairs] baseline ep {ep + 1:2d}/{n_baseline}: steps={steps} "
            f"reached={steps < max_steps}",
            flush=True, file=sys.stderr,
        )
    if n_baseline:
        n_reach = sum(1 for s in base_steps if s < max_steps)
        print(
            f"[stairs] RANDOM baseline: reach rate={n_reach / n_baseline:.0%} "
            f"({n_reach}/{n_baseline})",
            flush=True, file=sys.stderr,
        )

    ep_reach = []
    ep_steps = []
    for ep in range(episode_count):
        obs = env.reset()
        done = False
        total = 0.0
        steps = 0
        last_action = "-"
        while not done and steps < max_steps:
            a = agent.choose(obs, rng)
            last_action = ("UP", "DOWN", "LEFT", "RIGHT")[a]
            s0 = obs.copy()
            obs, r, done, info = env.step(a)
            agent.update(s0, a, r, obs, done)
            total += r
            steps += 1
            st = info.get("state")
            renderer.meta(
                epoch=ep,
                episode=None,
                avg_reward=total,
                epsilon=agent.eps,
                steps=steps,
                action=last_action,
                reward=r,
                leader=f"({getattr(st, 'leader_x', 0)},{getattr(st, 'leader_y', 0)})",
                stairs=f"({getattr(st, 'stairs_x', 0)},{getattr(st, 'stairs_y', 0)})",
                dist=getattr(st, "stairs_dist", -1),
                hunger=getattr(st, "hunger_tracker", 0),
                fps=(
                    f"{steps * env.action_repeat / max(time.time() - t_start, 1e-6):.0f}"
                    if renderer.mode == RenderMode.FULL
                    else None
                ),
                elapsed=round(time.time() - t_start, 1),
            )
        agent.decay()
        ep_reach.append(steps < max_steps)
        ep_steps.append(steps)
        renderer.meta(force=True, epoch=ep, episode=ep + 1, avg_reward=total, epsilon=agent.eps)
        print(
            f"[stairs] ep {ep + 1:4d}/{episode_count}: steps={steps} "
            f"reached={steps < max_steps} r={total:.0f} eps={agent.eps:.2f}",
            flush=True, file=sys.stderr,
        )
        if (ep + 1) % 50 == 0:
            w = ep_reach[-50:]
            print(
                f"[stairs] window {ep + 1:4d}: reach={sum(w) / len(w):.0%} "
                f"avg_steps={np.mean(ep_steps[-50:]):.1f} eps={agent.eps:.2f}",
                flush=True, file=sys.stderr,
            )

    window = ep_reach[-50:] or ep_reach
    print(
        f"[stairs] FINAL (last {len(window)}): reach="
        f"{(np.mean(window) if window else 0):.0%} "
        f"avg_steps={np.mean(ep_steps[-50:] if ep_steps else [0]):.1f}",
        flush=True, file=sys.stderr,
    )
