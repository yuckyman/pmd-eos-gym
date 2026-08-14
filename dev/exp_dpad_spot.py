#!/usr/bin/env python3
"""Experiment: where does D-pad select a different move in the X-menu flow?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from emulator import Emulator

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
DUNGEON_PTR_ADDR = 0x2353538


def main() -> int:
    env = Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True)
    env.__enter__()
    m = env.memory
    g = env.gamepad

    def moves():
        dp = m.ptr(DUNGEON_PTR_ADDR)
        leader = m.ptr(dp + 0xC4)
        info = m.ptr(leader + 0xB4)
        return [(m.u16(info + 0x124 + n * 8 + 4), m.u8(info + 0x124 + n * 8 + 6))
                for n in range(4)]

    def tap(btn, hold=6, gap=35):
        g.press(btn)
        env.run_frames(hold)
        g.release_all()
        env.run_frames(gap)

    def run_case(name, script):
        env.load_state(open("tests/scr/exp_0300.state", "rb").read())
        env.run_frames(8)
        b = moves()
        for btn in script:
            if btn == "DOWN14":
                tap("DOWN", hold=14, gap=35)
            else:
                tap(btn)
        env.run_frames(90)
        a = moves()
        deltas = [(i, a[i][1] - b[i][1]) for i in range(4) if a[i][1] != b[i][1]]
        print(f"{name}: deltas={deltas}")

    run_case("A: X X DOWN X X  (DOWN at moves modal)", ["X", "X", "DOWN", "X", "X"])
    run_case("B: X DOWN X X X  (DOWN at main menu)", ["X", "DOWN", "X", "X", "X"])
    run_case("C: X X X DOWN14 X (DOWN at specific-move, held)", ["X", "X", "X", "DOWN14", "X"])
    env.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
