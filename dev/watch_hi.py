#!/usr/bin/env python3
"""Watch PMD Sky boot, live, at full fidelity.

Dev-only convenience. Renders the emulator's framebuffer through the kitty
graphics protocol (pure Python, no deps): true pixel-perfect images at
~12 fps, not coarse half-blocks. Automatically falls back to the half-block
renderer if the terminal doesn't support the protocol.

Requires: host python3 with numpy + pillow + libretro.py + the macOS core at
dev/core-macos/. Usage (project root):  python3 dev/watch_hi.py
"""

from __future__ import annotations

import io
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from emulator import Emulator  # noqa: E402
from kitty import clear_all, delete_escape, hide_cursor, png_escape, show_cursor, supports_kitty  # noqa: E402

CORE_PATH = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM_PATH = HERE.parent / "roms" / "pmdsky.us.nds"

FPS = 12
FRAMES_PER_TICK = 60 // FPS  # ~1x realtime


def _term_size() -> tuple[int, int]:
    sz = os.get_terminal_size()
    return sz.columns, sz.lines


def _fit_size(img: Image.Image, cols: int, rows: int) -> tuple[int, int]:
    """Pick a display size that fits the pane (approx 8x16 px cells), preserving aspect."""
    max_w = cols * 8
    max_h = rows * 16
    scale = min(max_w / img.width, max_h / img.height, 4.0)  # cap upscale at 4x
    w = max(int(img.width * scale), 1)
    h = max(int(img.height * scale), 1)
    return w, h


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1, optimize=False)
    return buf.getvalue()


def render_halfblocks(img: Image.Image, cols: int, rows: int) -> str:
    """Fallback truecolor half-block renderer (kept self-contained)."""
    cols = max(cols - 1, 16)
    rows = max(rows - 3, 8)
    scale = min(cols / img.width, (rows * 2) / img.height)
    w = max(int(img.width * scale), 1)
    h = max(int(img.height * scale), 1)
    if h % 2:
        h -= 1
    a = np.asarray(img.resize((w, h), Image.LANCZOS)).astype(np.uint8)
    lines = []
    for y in range(0, h, 2):
        cells = []
        for x in range(w):
            r1, g1, b1 = a[y, x]
            r2, g2, b2 = a[min(y + 1, h - 1), x]
            cells.append(f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀")
        lines.append("".join(cells))
    return "\n".join(lines)


def _acquire_singleton() -> Path | None:
    """Refuse a second watch_hi instance in the same pane (same tty).

    Two watchers fighting over one pane was a real bug (each frame, one
    instance clears the other's image). Key the lock on the controlling tty
    so distinct panes may each run their own watcher.
    """
    import zlib

    try:
        tty = os.ttyname(sys.stdout.fileno())
    except OSError:
        tty = "unknown"
    pidfile = Path("/tmp") / f"pmd-watch_hi-{zlib.crc32(tty.encode()):08x}.pid"
    if pidfile.exists():
        try:
            old = int(pidfile.read_text().strip())
        except (ValueError, OSError):
            old = -1
        if old > 0:
            try:
                os.kill(old, 0)
            except ProcessLookupError:
                pass  # stale pidfile from a dead process
            except PermissionError:
                pass  # exists but unowned; let our file win below
            else:
                print(
                    f"[watch_hi] another instance (pid {old}) is already "
                    "running in this pane; refusing to start",
                    file=sys.stderr,
                )
                return None
    pidfile.write_text(str(os.getpid()))
    return pidfile


def main() -> int:
    if not ROM_PATH.is_file() or not CORE_PATH.is_file():
        print("ROM or core not found; run from the project root.", file=sys.stderr)
        return 1

    pidfile = _acquire_singleton()
    if pidfile is None:
        return 1

    hide_cursor()
    print("\x1b[2J\x1b[H", end="", flush=True)

    use_kitty = supports_kitty()
    print(f"[watch_hi] kitty graphics: {'YES' if use_kitty else 'no - falling back to half-blocks'}")
    if not use_kitty:
        print("(if your terminal is Ghostty/kitty, the query response may not be forwarded)")

    try:
        with Emulator(rom_path=ROM_PATH, core_path=CORE_PATH, quiet_logs=True) as env:
            total = 0
            slot = 0
            t_start = time.time()
            size_hint = None

            def on_resize(signum, frame):
                nonlocal size_hint
                size_hint = None

            signal.signal(signal.SIGWINCH, on_resize)

            while True:
                tick = time.time()
                env.run_frames(FRAMES_PER_TICK)
                total += FRAMES_PER_TICK
                img = env.frame_image()

                if img is not None:
                    cols, rows = _term_size()
                    if use_kitty:
                        # Reserve the last row for the status bar: the game screen
                        # (an image placement) and the status text are kept in
                        # separate locations so neither renders over the other.
                        if size_hint is None:
                            size_hint = _fit_size(img, cols, max(rows - 1, 5))
                        frame = img.resize(size_hint, Image.LANCZOS)

                        # No-flicker update, one write per frame:
                        #   1. transmit+display the NEW frame first (in a
                        #      double-buffer slot) on top of the still-present
                        #      old frame at the same spot;
                        #   2. only then delete the previous slot's image.
                        # The screen never goes blank (no clear-before-draw),
                        # and a single write/flush means Ghostty cannot repaint
                        # between the pieces of one frame. Two alternating image
                        # ids keep kitty's image memory bounded.
                        cur = slot
                        prev = 1 - slot
                        slot = 1 - slot
                        wall = time.time() - t_start
                        status = (
                            f"\x1b[{rows};1H\x1b[K"
                            f"\x1b[90m[pmd-live] emulated {total / 60.0:5.1f}s "
                            f"({total} frames, ~{total / wall:5.1f} emu-fps)  "
                            f"Ctrl+C to stop\x1b[0m"
                        )
                        sys.stdout.write(
                            "\x1b[H"
                            + png_escape(_png_bytes(frame), image_id=cur)
                            + delete_escape(prev)
                            + status
                        )
                        sys.stdout.flush()
                    else:
                        text = render_halfblocks(img, cols, rows)
                        sys.stdout.write("\x1b[H" + text + "\x1b[0m")
                        sys.stdout.flush()
                        wall = time.time() - t_start
                        status = (
                            f"\r\n\x1b[90m[pmd-live] emulated {total / 60.0:5.1f}s "
                            f"({total} frames, ~{total / wall:5.1f} emu-fps)  Ctrl+C to stop\x1b[0m"
                        )
                        sys.stdout.write(status)
                        sys.stdout.flush()

                dt = time.time() - tick
                if dt < 1 / FPS:
                    time.sleep(1 / FPS - dt)
    except KeyboardInterrupt:
        pass
    finally:
        if use_kitty:
            clear_all()
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()
        if pidfile is not None:
            try:
                pidfile.unlink()
            except OSError:
                pass
        print("\n[watch_hi] stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
