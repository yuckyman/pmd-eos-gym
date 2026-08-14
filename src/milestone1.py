"""Milestone 1: load PMD Sky, run frames, receive the framebuffer, save PNGs.

Victory condition: `tests/frame_NNNN.png` shows the actual game.
This proves the "artificial retina" — no AI yet, just pixels we can see.
"""

from __future__ import annotations

import sys
from pathlib import Path

from emulator import Emulator

ROM_PATH = Path("/app/roms/pmdsky.us.nds")
OUT_DIR = Path("/app/tests")

# Capture at these frame counts (60 frames == 1 emulated second).
CAPTURE_AT = (60, 300, 600, 1200, 1800)


def main() -> int:
    if not ROM_PATH.is_file():
        print(f"[milestone1] ERROR: ROM not found at {ROM_PATH}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[milestone1] ROM: {ROM_PATH} ({ROM_PATH.stat().st_size} bytes)")

    with Emulator(rom_path=ROM_PATH) as env:
        last = 0
        for target in CAPTURE_AT:
            env.run_frames(target - last)
            last = target
            img = env.frame_image()
            if img is None:
                print(f"[milestone1] frame {target:>5}: no framebuffer yet")
                continue
            path = OUT_DIR / f"frame_{target:04d}.png"
            img.save(path)
            print(f"[milestone1] frame {target:>5}: captured {img.size[0]}x{img.size[1]} -> {path}")

    print("[milestone1] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
