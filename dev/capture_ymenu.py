#!/usr/bin/env python3
"""Capture the X-menu (move selection) flow so we can script 'use move' macros.

Loads an in-dungeon savestate, presses X, and snapshots the screenshots through
the menu (open -> navigate -> select) so the exact button sequence is known.
Frames -> tests/frames/y_menu/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from emulator import Emulator

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
OUT = Path("tests/frames/y_menu")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open("tests/scr/exp_0300.state", "rb").read())
        env.run_frames(5)
        g = env.gamepad

        def snap(tag):
            img = env.frame_image()
            if img is not None:
                img.save(OUT / f"{tag}.png")
                print(f"[xmenu] {tag} saved", flush=True)

        snap("00_start")
        # press X to open the moves/menu
        g.press("Y"); env.run_frames(20); g.release_all(); env.run_frames(30)
        snap("01_x_pressed")
        # navigate down a couple (menu navigation)
        g.press("DOWN"); env.run_frames(10); g.release_all(); env.run_frames(20)
        snap("02_down1")
        g.press("DOWN"); env.run_frames(10); g.release_all(); env.run_frames(20)
        snap("03_down2")
        # press A (select)
        g.press("A"); env.run_frames(12); g.release_all(); env.run_frames(30)
        snap("04_a_select")
        # press A again (confirm/aid target)
        g.press("A"); env.run_frames(12); g.release_all(); env.run_frames(60)
        snap("05_a_confirm")
        # what does the leader do? save a few more
        for i in range(3):
            env.run_frames(60)
            snap(f"06_after_{i}")
    print(f"[xmenu] done -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())