#!/usr/bin/env python3
"""Verify mod-3 relative-cursor 'use move' macro across consecutive uses.

The Moves-modal cursor remembers the last-used move and wraps mod 3 (the
leader has 3 moves; DOWN past the bottom wraps to the top). So the env tracks
the cursor and presses (target - cursor) % 3 DOWNs, then updates cursor.
"""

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
    env.load_state(open("tests/scr/exp_0300.state", "rb").read())
    env.run_frames(8)
    m = env.memory
    g = env.gamepad

    def moves():
        dp = m.ptr(DUNGEON_PTR_ADDR)
        leader = m.ptr(dp + 0xC4)
        info = m.ptr(leader + 0xB4)
        return [m.u8(info + 0x124 + n * 8 + 6) for n in range(4)]

    def tap(btn, hold=5, gap=30):
        g.press(btn)
        env.run_frames(hold)
        g.release_all()
        env.run_frames(gap)

    cursor = 0  # index of the last-used move (0..2)

    def use(target, label):
        nonlocal cursor
        b = moves()
        ndowns = (target - cursor) % 3
        tap("X")
        tap("X")
        for _ in range(ndowns):
            tap("DOWN")
        tap("X")
        tap("X")
        env.run_frames(60)
        a = moves()
        print(f"{label}: cursor={cursor} ndowns={ndowns} {b} -> {a}", flush=True)
        cursor = target

    use(0, "use1")
    use(1, "use2")
    use(2, "use3")
    use(0, "use1 again")
    use(2, "use3 again")
    use(1, "use2 again")
    use(0, "use1 third")
    env.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())