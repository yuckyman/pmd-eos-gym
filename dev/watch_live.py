#!/usr/bin/env python3
"""Watch PMD Sky boot, live, in the terminal.

Dev-only convenience: boots the melonDS DS core natively on macOS (the same core
binary family as the Docker image, macOS build) and renders the framebuffer to
the terminal as truecolor half-blocks at ~6 fps, in place.

Requires: host python3 with numpy + pillow + libretro.py (all already installed).

Usage (from the project root):  python3 dev/watch_live.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from emulator import Emulator  # noqa: E402

CORE_PATH = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM_PATH = HERE.parent / "roms" / "pmdsky.us.nds"

FPS = 6                      # terminal refresh rate
FRAMES_PER_TICK = 60 // FPS  # emulated frames per tick -> ~1x realtime boot


def _term_size() -> tuple[int, int]:
    sz = os.get_terminal_size()
    return sz.columns, sz.lines


def render_frame(img: Image.Image, cols: int, rows: int) -> str:
    """Downscale the frame to fit the terminal and return a truecolor half-block ANSI frame."""
    cols = max(cols - 1, 16)
    rows = max(rows - 3, 8)  # leave a couple lines for status
    scale = min(cols / img.width, (rows * 2) / img.height)
    w = max(int(img.width * scale), 1)
    h = max(int(img.height * scale), 1)
    if h % 2:
        h -= 1
    small = img.resize((w, h), Image.LANCZOS)
    a = np.asarray(small).astype(np.uint8)  # (h, w, 3)
    upper = a[0::2]
    lower = a[1::2]
    lines = []
    for y in range(upper.shape[0]):
        row_u = upper[y]
        row_l = lower[y]
        cells = []
        for x in range(row_u.shape[0]):
            r1, g1, b1 = row_u[x]
            r2, g2, b2 = row_l[x]
            # ▀ draws upper half in fg color, lower half in bg color
            cells.append(
                f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀"
            )
        lines.append("".join(cells))
    return "\n".join(lines)


def main() -> int:
    if not ROM_PATH.is_file():
        print(f"ROM not found: {ROM_PATH}", file=sys.stderr)
        return 1
    if not CORE_PATH.is_file():
        print(f"Core not found: {CORE_PATH}", file=sys.stderr)
        return 1

    # Hide cursor, clear screen, home
    sys.stdout.write("\x1b[?25l\x1b[2J\x1b[H")
    sys.stdout.flush()

    try:
        with Emulator(rom_path=ROM_PATH, core_path=CORE_PATH, quiet_logs=True) as env:
            total = 0
            t_start = time.time()
            while True:
                tick = time.time()
                env.run_frames(FRAMES_PER_TICK)
                total += FRAMES_PER_TICK
                img = env.frame_image()
                if img is not None:
                    cols, lines = _term_size()
                    text = render_frame(img, cols, lines)
                    sys.stdout.write("\x1b[H" + text + "\x1b[0m")
                    emu_s = total / 60.0
                    wall_s = time.time() - t_start
                    sys.stdout.write(
                        f"\r\n\x1b[90m[pmd-live] emulated {emu_s:5.1f}s "
                        f"({total} frames, ~{total / wall_s:5.1f} emu-fps)  "
                        f"Ctrl+C to stop\x1b[0m"
                    )
                    sys.stdout.flush()
                dt = time.time() - tick
                if dt < 1 / FPS:
                    time.sleep(1 / FPS - dt)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()
        print("\n[pmd-live] stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
