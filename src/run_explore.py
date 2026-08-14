"""Explore a dungeon maze with the frontier heuristic, rendering live to a herdr pane.

Shows the agent revealing the maze (fog-of-war) in the emulation pane while its
decisions stream in the decisions pane.

Usage (host):  PYTHONPATH=src:dev python3 -m run_explore tests/scr/exp_0300.state \
                   --pane wE:p1X [--max-steps 500]
"""

import argparse
import sys
import time

sys.path.insert(0, "src")
sys.path.insert(0, "dev")

from agents.heuristic import FrontierExplorer
from emulator import Emulator
from environment.game_state import GameStateReader
from rl.render import RenderMode, Renderer

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("state", default="tests/scr/exp_0300.state")
    ap.add_argument("--pane", required=True)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fps", type=float, default=3.0)
    args = ap.parse_args()

    renderer = Renderer(mode=RenderMode.FULL, pane=args.pane,
                        log_path="tests/rl/explore.log")
    explorer = FrontierExplorer()
    last_frame = 0.0

    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open(args.state, "rb").read())
        env.run_frames(5)
        reader = GameStateReader(env.memory)
        g = env.gamepad
        steps = 0
        s = reader.read_state()
        print(f"[explore] start leader=({s.leader_x},{s.leader_y}) "
              f"stairs=({s.stairs_x},{s.stairs_y})", flush=True)
        while steps < args.max_steps:
            grid = reader.map_grid()
            s = reader.read_state()
            leader = (s.leader_x, s.leader_y)
            revealed = int(grid[:, :, 2].sum())
            if s.valid and s.stairs_dist == 0:
                print(f"[explore] ON STAIRS at {leader} after {steps} steps "
                      f"(revealed={revealed})", flush=True)
                renderer.meta(force=True, epoch=0, episode=0, avg_reward=0,
                              steps=steps, action="STAIRS", reward=100, leader=leader,
                              stairs=f"({s.stairs_x},{s.stairs_y})",
                              dist=0, hunger=s.hunger_tracker, elapsed=round(steps * 0.016, 1))
                break
            move = explorer.next_move(grid, leader)
            if move is None:
                print(f"[explore] fully explored at {leader} after {steps} steps "
                      f"(revealed={revealed})", flush=True)
                break
            mx, my = move
            btn = {(-1, 0): "LEFT", (1, 0): "RIGHT", (0, -1): "UP", (0, 1): "DOWN"}.get(
                (mx - leader[0], my - leader[1]))
            if btn is None:
                print(f"[explore] non-adjacent target {move} from {leader}; giving up", flush=True)
                break
            g.press(btn)
            env.run_frames(16)
            g.release_all()
            env.run_frames(12)
            steps += 1
            now = time.time()
            if now - last_frame > 1.0 / args.fps:
                renderer.frame(env.frame_image())
                last_frame = now
                renderer.meta(steps=steps, action=btn, leader=leader,
                              stairs=f"({s.stairs_x},{s.stairs_y})",
                              dist=s.stairs_dist if s.valid else -1,
                              hunger=s.hunger_tracker, revealed=revealed)
        else:
            print(f"[explore] hit max-steps {args.max_steps} at {leader}", flush=True)
    renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
