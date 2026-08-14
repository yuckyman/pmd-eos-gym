#!/usr/bin/env python3
"""Capture the verified 'use move' attack flow.

Verified empirically on exp_0300 (US EoS): moves have NO shortcut.
    MOVE1 = X X X X
    MOVE N (N>1) = X X (DOWN x N-1) X X   <- D-pad DOWN at the MOVES modal
                                               (after the 2nd X) selects the
                                               next move; the cursor persists
                                               between uses and wraps mod N.

Frames -> tests/frames/attack_flow/. Also saves the per-modal states so the
modal sequence (main menu -> Moves modal -> specific-move modal -> use) is
visible from real screenshots.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from emulator import Emulator

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
OUT = Path("tests/frames/attack_flow")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open("tests/scr/exp_0300.state", "rb").read())
        env.run_frames(8)
        g = env.gamepad

        def snap(tag):
            img = env.frame_image()
            if img is not None:
                img.save(OUT / f"{tag}.png")
                print(f"[attack] {tag} saved", flush=True)

        def tap(btn, hold=5, gap=30):
            g.press(btn)
            env.run_frames(hold)
            g.release_all()
            env.run_frames(gap)

        snap("00_start")
        # MOVE2 flow: X (main menu) X (moves modal) DOWN (select move 2)
        # X (specific-move modal) X (use)
        tap("X")
        snap("01_main_menu")
        tap("X")
        snap("02_moves_modal")
        tap("DOWN")
        snap("03_down_select_move2")
        tap("X")
        snap("04_specific_move_modal")
        tap("X")
        env.run_frames(30)
        snap("05_use_resolving")
        for i in range(3):
            env.run_frames(25)
            snap(f"06_after_{i}")
    print(f"[attack] done -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
