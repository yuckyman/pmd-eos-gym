#!/usr/bin/env python3
"""Watch PMD Sky boot, live, in a herdr pane at full fidelity.

Renders the emulator's framebuffer into a herdr pane through herdr's own
`pane.graphics.*` socket API (NOT raw kitty escapes -- those are not forwarded
to the host until the herdr client is attached with kitty_graphics=true, and
streaming raw escapes has a fingerprint-update bug in some versions).

This driver talks to the herdr server over its Unix socket from an external
process, so the watch pane can be any herdr pane (it does not have to be the
pane the emulator runs in).

Requires: host python3 with numpy + pillow + libretro.py + the macOS core at
dev/core-macos/.

Usage (from the project root):
    python3 dev/watch_herdr.py                # focused pane, ~12 fps
    python3 dev/watch_herdr.py --pane wE:p1P  # explicit pane
    python3 dev/watch_herdr.py --fps 20
"""
from __future__ import annotations

import argparse
import io
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from herdr_graphics import HerdrError, HerdrGraphics, fit_placement  # noqa: E402
from emulator import Emulator  # noqa: E402

CORE_PATH = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM_PATH = HERE.parent / "roms" / "pmdsky.us.nds"


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    # compress_level=0: PNG is lossless either way; store-mode is ~3x faster to
    # encode, which matters for a live stream (visual quality unchanged).
    img.save(buf, format="PNG", compress_level=0, optimize=False)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", default=None)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--state", default=None,
                    help="load a savestate (tests/scr/NAME.state) after boot instead of "
                         "booting to the title fresh")
    ap.add_argument("--mash", type=int, default=0, metavar="INTERVAL",
                    help="legacy: press A for 6 frames every INTERVAL frames (0=off). "
                         "WARNING: pure A-mashing can loop forever on Yes/No prompts "
                         "(cursor defaults to No). Prefer --explore.")
    ap.add_argument("--explore", type=int, default=0, metavar="INTERVAL",
                    help="stochastic explorer: every INTERVAL frames press one button "
                         "sampled nonlinearly. When a dialogue box is visible: A-heavy + "
                         "UP/DOWN (to move cursors like Yes/No off the default). When in "
                         "control: RIGHT-biased walking + other directions + A. "
                         "This escapes loops that pure mashing gets stuck in.")
    ap.add_argument("--explore-seed", type=int, default=None)
    ap.add_argument("--force", action="store_true",
                    help="run even when no graphics-capable client is attached "
                         "(frames register server-side but are not painted until reattach)")
    args = ap.parse_args()
    if not ROM_PATH.is_file() or not CORE_PATH.is_file():
        print("ROM or core not found; run from the project root.", file=sys.stderr)
        return 1

    g = HerdrGraphics()
    pane = args.pane or g.focused_pane_id()
    print(f"[watch_herdr] pane={pane} socket={g.socket_path}", flush=True)

    info = None
    try:
        info = g.info(pane)
    except HerdrError as e:
        if e.code == "cell_size_unavailable":
            print(
                "[watch_herdr] WARN: no graphics-capable client attached: frames will register\n"
                "  server-side but NOT be painted until you detach (prefix+q) and reattach\n"
                "  (`herdr`), or restart herdr. Use --force to run anyway.",
                file=sys.stderr,
            )
            if not args.force:
                return 2
            info = {"cell_width_px": 8, "cell_height_px": 16}
        elif e.code == "feature_disabled":
            print(f"[watch_herdr] FAIL: {e}. Enable [experimental] kitty_graphics = true\n"
                  "  and `herdr server reload-config`.",
                  file=sys.stderr)
            return 2
        else:
            raise
    cell_w = info.get("cell_width_px", 8)
    cell_h = info.get("cell_height_px", 16)
    print(f"[watch_herdr] host cell size = {cell_w}x{cell_h} px", flush=True)

    # Display size: fit the DS frame to the pane's inner cell box, aspect kept.
    rect = g.pane_rect(pane)
    cols = max((rect or {}).get("width", 40), 1)
    rows = max((rect or {}).get("height", 20), 1)
    max_w, max_h = cols * cell_w, rows * cell_h

    sock = g.stream_open(pane)
    print("[watch_herdr] stream open -> ok", flush=True)
    seq = 0
    t0 = time.time()
    n_shown = 0
    rng = random.Random(args.explore_seed)

    def detect_dialogue(img) -> bool:
        """Cheap heuristic: dark band with a bright border in the bottom ~22%."""
        a = np.asarray(img.convert("RGB")).astype(int)
        band = a[300:, :, :]
        dark = (band.mean(axis=2) < 70).mean()
        bright = (band.mean(axis=2) > 180).mean()
        return dark > 0.30 and bright > 0.01

    # Button distributions (weights): dialogue mode is A-heavy but keeps UP/DOWN
    # alive so Yes/No cursors get moved off the default (No); control mode walks
    # with a RIGHT bias and pokes A to talk/advance.
    DIALOGUE_BUTTONS = ("A", "A", "A", "A", "UP", "UP", "DOWN", "B")
    CONTROL_BUTTONS = ("RIGHT", "RIGHT", "RIGHT", "RIGHT", "UP", "DOWN", "LEFT", "A", "A", "B")
    try:
        with Emulator(rom_path=ROM_PATH, core_path=CORE_PATH, quiet_logs=True) as env:
            if args.state:
                state_path = Path(args.state)
                data = state_path.read_bytes()
                ok = env.load_state(data)
                env.run_frames(2)
                print(f"[watch_herdr] loaded {args.state} ok={ok}", flush=True)
            frames_since_input = 0
            while True:
                t = time.time()
                env.run_frames(max(int(60 / args.fps), 1))
                frames_since_input += max(int(60 / args.fps), 1)
                interval = args.explore or args.mash
                if interval > 0 and frames_since_input >= interval:
                    gpad = env.gamepad
                    if args.explore:
                        img_now = env.frame_image()
                        pool = DIALOGUE_BUTTONS if (img_now is not None and detect_dialogue(img_now)) else CONTROL_BUTTONS
                        btn = rng.choice(pool)
                    else:
                        btn = "A"
                    gpad.press(btn)
                    env.run_frames(6)
                    gpad.release_all()
                    frames_since_input = 0
                img = env.frame_image()
                if img is None:
                    continue
                scale = min(max_w / img.width, max_h / img.height, 4.0)
                disp = img.resize(
                    (max(int(img.width * scale), 1), max(int(img.height * scale), 1)),
                    Image.LANCZOS,
                )
                placement = fit_placement(rect, cell_w, cell_h, disp.width, disp.height)
                seq += 1
                err = g.stream_send_frame(
                    sock, "png", disp.width, disp.height,
                    _png_bytes(disp), placement=placement, sequence=seq, revision=seq,
                )
                if err:
                    print("[watch_herdr] server error:", err.strip(), file=sys.stderr)
                    break
                n_shown += 1
                if n_shown % args.fps == 0:
                    dt = time.time() - t0
                    print(f"[watch_herdr] {n_shown} frames / {dt:.1f}s "
                          f"({n_shown / max(dt, 1e-6):.1f} fps)", flush=True)
                # pace to requested fps
                dt = time.time() - t
                if dt < 1.0 / args.fps:
                    time.sleep(1.0 / args.fps - dt)
    except KeyboardInterrupt:
        print("\n[watch_herdr] interrupted")
    finally:
        sock.close()
        print("[watch_herdr] stream closed -> layer cleared")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGWINCH, signal.SIG_IGN)
    sys.exit(main())