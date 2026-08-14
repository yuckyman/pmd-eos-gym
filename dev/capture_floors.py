#!/usr/bin/env python3
"""Generate multi-floor in-dungeon savestates for generalization experiments.

From an in-dungeon state, repeatedly: explore (stochastic) until the leader is
on the stairs, press A to descend, wait for the new floor, save floor_N.state.
Each floor is a different maze layout -> the train/eval split for generalization.

Usage: python3 dev/capture_floors.py [--start exp_0300.state] [--floors 5]
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from emulator import Emulator
from environment.game_state import GameStateReader

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
MAX_EXPLORE = 600


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="tests/scr/exp_0300.state")
    ap.add_argument("--floors", type=int, default=4)
    ap.add_argument("--out", default="tests/scr")
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(0)

    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open(args.start, "rb").read())
        env.run_frames(5)
        reader = GameStateReader(env.memory)
        g = env.gamepad

        def on_stairs(steps: int) -> bool:
            s = reader.read_state()
            return s.valid and s.stairs_dist == 0

        for floor in range(1, args.floors + 1):
            steps = 0
            while not on_stairs(steps) and steps < MAX_EXPLORE:
                g.press(rng.choice(DIRS))
                env.run_frames(16)
                g.release_all()
                env.run_frames(12)
                steps += 1
                if on_stairs(steps):
                    break
                if steps % 50 == 0:
                    st = reader.read_state()
                    print(f"[floors] floor {floor} exploring... step={steps} "
                          f"pos=({st.leader_x},{st.leader_y}) dist={st.stairs_dist}", flush=True)
            if not on_stairs(steps):
                print(f"[floors] WARN: floor {floor} couldn't find stairs in {MAX_EXPLORE} steps", flush=True)
                # try to descend from wherever (may fail); continue anyway
            # press A to descend
            g.press("A"); env.run_frames(14); g.release_all()
            # wait for the new floor to load + leader readable
            env.run_frames(200)
            st = reader.read_state()
            fname = out / f"floor_{floor}.state"
            env.save_state() and fname.write_bytes(env.save_state() or b"")
            print(f"[floors] floor {floor} saved -> {fname} "
                  f"(pos=({st.leader_x},{st.leader_y}) stairs=({st.stairs_x},{st.stairs_y}) "
                  f"d={st.stairs_dist} in_dungeon={st.in_dungeon})", flush=True)
    print("[floors] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
