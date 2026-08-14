"""Run the RandomAgent against PMDSkyEnv (plan section 12).

Proves the full loop: observation -> action -> emulator -> new observation.
Usage (in container):  python3 -m run_random [steps]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from agents.random import RandomAgent
from environment.pmd import PMDSkyEnv

OUT_DIR = Path("/app/tests/random")


def main() -> int:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = PMDSkyEnv(boot_frames=1800)
    agent = RandomAgent(actions=env.ACTIONS, seed=1234)

    try:
        obs, info = env.reset()
        print(f"[run_random] reset ok: frame={info['frame_count']} "
              f"top_std={obs.top.std():.1f} bottom_std={obs.bottom.std():.1f}")

        dist: dict[str, int] = {}
        t0 = time.time()
        frames_changed = 0
        prev = obs.top.std()

        for i in range(steps):
            action = agent.act(obs)
            obs, reward, term, trunc, info = env.step(action)
            dist[action] = dist.get(action, 0) + 1
            if obs.top.std() != prev:
                frames_changed += 1
            prev = obs.top.std()

            if i % 10 == 0 or term or trunc:
                arr = np.concatenate([obs.top, obs.bottom], axis=0)
                Image.fromarray(arr).save(OUT_DIR / f"step_{i:03d}.png")
                print(f"[run_random] step {i:3d} frame={info['frame_count']:5d} "
                      f"action={action:<6} top_std={obs.top.std():.1f}")
            if term or trunc:
                print(f"[run_random] episode ended (term={term}, trunc={trunc})")
                break

        dt = time.time() - t0
        print(f"[run_random] {steps} steps in {dt:.1f}s "
              f"({steps / dt:.1f} steps/s, {steps * env.action_repeat / dt:.1f} emu-fps)")
        print(f"[run_random] frames changed: {frames_changed}/{steps}")
        print(f"[run_random] action distribution: {dict(sorted(dist.items()))}")
        print(f"[run_random] RESULT: {'LOOP OK' if frames_changed > 0 and dist else 'NO MOVEMENT'}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
