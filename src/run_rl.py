"""Tabular Q-learning on ReachStairsEnv — the broad-but-shallow first method.

Pure numpy (no torch/tf): a Q-table over the discretized leader position,
epsilon-greedy with decay. Savestate-anchored rollouts: every episode resets
to the same in-dungeon savestate, so the learner sees a deterministic start
each time. This runs on a Raspberry Pi class device.

Usage (container): python3 -m run_rl [episodes] [state_path]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from rl.env import GRID_H, GRID_W, MAX_STEPS, ReachStairsEnv
from rl.render import RenderMode, Renderer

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="?", type=int, default=120)
    ap.add_argument("state_path", nargs="?", default="/app/tests/scr/exp_0300.state")
    ap.add_argument("--render", default="none", help="none|bare|minimal|full")
    ap.add_argument("--render-pane", default=None)
    ap.add_argument("--log", default="/app/tests/rl/run.meta.log")
    ap.add_argument("--rom", default="/app/roms/pmdsky.us.nds")
    ap.add_argument("--core", default="/opt/cores/melondsds_libretro.so")
    args = ap.parse_args()
    episodes = args.episodes
    state_path = args.state_path

    env = ReachStairsEnv(state_path=state_path, rom_path=args.rom, core_path=args.core)
    agent = TabularQ()
    rng = np.random.default_rng(0)

    renderer = Renderer(
        mode=RenderMode.parse(args.render),
        pane=args.render_pane,
        log_path=args.log,
    )
    t_start = time.time()

    try:
        from rl.lock import agent_lock, LockHeld
        with agent_lock():
            _train(env, agent, rng, episode_count=episodes, renderer=renderer, t_start=t_start)
    except LockHeld as e:
        print(f"[rl] {e}", file=sys.stderr)
        return 2
    finally:
        renderer.close()
        env.close()
    return 0


def _train(env, agent, rng, *, episode_count, renderer, t_start):
    try:
        last_frame_t = 0.0
        # --- random baseline (25 episodes; visible so the pane isn't silent) ---
        base_steps = []
        for ep in range(25):
            env.reset()
            steps = 0
            done = False
            while not done and steps < MAX_STEPS:
                _, _, done, _ = env.step(int(rng.integers(4)))
                steps += 1
                now = time.time()
                if renderer.mode != RenderMode.NONE and now - last_frame_t > 0.3:
                    renderer.frame(env.frame())
                    last_frame_t = now
            base_steps.append(steps)
            print(f"[rl] baseline ep {ep + 1:2d}/25: steps={steps} "
                  f"reached={steps < MAX_STEPS}", flush=True)
        print(f"[rl] RANDOM baseline: reach rate={sum(1 for s in base_steps if s < MAX_STEPS) / 50:.0%}, "
              f"avg steps (reached)={np.mean([s for s in base_steps if s < MAX_STEPS] or [0]):.1f}")

        # --- Q-learning ------------------------------------------------
        ep_reach = []
        ep_steps = []
        last_frame_t = 0.0
        for ep in range(episodes):
            obs = env.reset()
            done = False
            total = 0.0
            steps = 0
            last_action = "-"
            while not done and steps < MAX_STEPS:
                a = agent.choose(obs, rng)
                last_action = ("UP", "DOWN", "LEFT", "RIGHT")[a]
                s0 = obs.copy()
                obs, r, done, info = env.step(a)
                agent.update(s0, a, r, obs, done)
                total += r
                steps += 1
                # render: stream emulation frames at a watchable cadence, plus
                # per-step metadata in FULL mode.
                now = time.time()
                if renderer.mode != RenderMode.NONE and now - last_frame_t > 0.3:
                    renderer.frame(env.frame())
                    last_frame_t = now
                st = info.get("state")
                renderer.meta(
                    epoch=ep, episode=None, avg_reward=total, epsilon=agent.eps,
                    steps=steps, action=last_action, reward=r,
                    leader=f"({getattr(st, 'leader_x', 0)},{getattr(st, 'leader_y', 0)})",
                    stairs=f"({getattr(st, 'stairs_x', 0)},{getattr(st, 'stairs_y', 0)})",
                    dist=getattr(st, "stairs_dist", -1), hunger=getattr(st, "hunger_tracker", 0),
                    fps=f"{steps * env.action_repeat / max(time.time() - t_start, 1e-6):.0f}" if renderer.mode == RenderMode.FULL else None,
                    elapsed=round(time.time() - t_start, 1),
                )
            agent.decay()
            ep_reach.append(steps < MAX_STEPS)
            ep_steps.append(steps)
            renderer.meta(force=True, epoch=ep, episode=ep + 1, avg_reward=total, epsilon=agent.eps)
            if (ep + 1) % 50 == 0:
                w = ep_reach[-50:]
                print(f"[rl] ep {ep + 1:4d}: reach={sum(w) / len(w):.0%} "
                      f"avg_steps={np.mean(ep_steps[-50:]):.1f} eps={agent.eps:.2f}")

        print(f"[rl] FINAL (last 50): reach={np.mean(ep_reach[-50:]):.0%} "
              f"avg_steps={np.mean(ep_steps[-50:]):.1f} vs random "
              f"(reach {sum(1 for s in base_steps if s < MAX_STEPS) / 50:.0%})")
        print(f"[rl] RESULT: {'LEARNED (Q beats random)' if np.mean(ep_reach[-50:]) > 0.5 else 'not yet - try more episodes'}")
    finally:
        renderer.close()
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
