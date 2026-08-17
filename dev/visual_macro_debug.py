"""Step-by-step use-move macro debug, streamed to the visual pane.

Loads combat_ready.state, then presses X one at a time with pauses, streaming
frames to the pane so a human can see what modal each press opens, while we
print RAM ground truth (PP, enemy HP, leader facing/pos, enemy pos) between
presses.

Usage: PYTHONPATH=src:dev python3 dev/visual_macro_debug.py [--pane wE:p21]
"""

import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402
from rl.render import RenderMode, Renderer  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = "tests/scr/combat_ready.state"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", default="wE:p21")
    args = ap.parse_args()
    renderer = Renderer(mode=RenderMode.BARE, pane=args.pane)

    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open(STATE, "rb").read())
        env.run_frames(8)
        r = GameStateReader(env.memory)
        g = env.gamepad

        def show(tag: str) -> None:
            s = r.read_state()
            es = r.enemies()
            print(f"[{tag}] leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
                  f"hp={s.hp} moves={list(zip(s.move_ids, s.move_pps, s.move_usable))} "
                  f"enemies={es}", flush=True)
            for _ in range(3):
                renderer.frame(env.frame_image())
                time.sleep(0.15)

        show("start")
        time.sleep(1.0)

        # press X, pausing between each so the human sees the modal change
        for i in range(1, 5):
            g.press("X"); env.run_frames(5); g.release_all()
            env.run_frames(25)
            show(f"after X{i}")
            time.sleep(1.2)

        # wait for the move to resolve
        env.run_frames(100)
        show("+100f settle")
        time.sleep(1.0)
    renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())