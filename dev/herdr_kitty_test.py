#!/usr/bin/env python3
"""One-shot herdr pane-graphics test: solid quadrant image + optional stream.

Runs from a plain shell anywhere -- it talks to the herdr server over its
Unix socket (pane.graphics.* API), no plugin required.

Usage (from the project root):
    python3 dev/herdr_kitty_test.py                 # one image via pane.graphics.set
    python3 dev/herdr_kitty_test.py --stream 30     # 30 frames over pane.graphics.stream
    python3 dev/herdr_kitty_test.py --clear         # remove the image layer
    python3 dev/herdr_kitty_test.py --pane wE:p1P   # explicit pane id

Expected evidence:
    * info:      cell_width_px/cell_height_px present  -> graphics-capable client attached
    * info:      error cell_size_unavailable           -> client predates the config flag;
                 detach (prefix+q) and reattach (run `herdr`) first
    * set:       {"result":{"type":"ok"}}              -> layer registered (server log:
                 api.request.complete method="pane.graphics.set" outcome="ok" changes_ui=true)
    * stream:    {"result":{"type":"ok"}} ack, then silent per-frame accept;
                 server log: outcome="stream_closed" when the socket closes
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from herdr_graphics import HerdrGraphics, HerdrError, fit_placement  # noqa: E402

W, H = 320, 200


def quadrant_png(variant: int = 0) -> bytes:
    """Half red / half blue with a green band and yellow/magenta quadrants."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    HL = W // 2
    HB = H // 3
    img[:HB, :HL] = (255, 0, 0)
    img[:HB, HL:] = (0, 0, 255)
    img[HB : HB + 20, :] = (0, 255, 0)
    img[HB + 20 :, :HL] = (255, 255, 0)
    img[HB + 20 :, HL:] = (255, 0, 255)
    if variant:
        img[:HB, :HL] = (variant * 40 % 256, 0, 0)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", default=None, help="pane id (default: focused pane)")
    ap.add_argument("--stream", type=int, default=0, metavar="N",
                    help="push N frames over pane.graphics.stream instead of one set()")
    ap.add_argument("--clear", action="store_true", help="clear the pane's image layer")
    ap.add_argument("--force", action="store_true",
                    help="continue even when no graphics-capable client is attached "
                         "(verifies API registration; nothing is painted yet)")
    args = ap.parse_args()

    g = HerdrGraphics()
    pane = args.pane or g.focused_pane_id()
    print(f"[herdr-kitty] pane={pane} socket={g.socket_path}")

    if args.clear:
        print("[herdr-kitty] clear ->", g.clear(pane))
        return 0

    # 1) info: proves the server flag AND a graphics-capable client
    try:
        info = g.info(pane)
        print(f"[herdr-kitty] info -> {info}")
    except HerdrError as e:
        if e.code == "cell_size_unavailable":
            print(
                "\n[herdr-kitty] WARN: host cell size unavailable -> the attached client does NOT\n"
                "  have graphics enabled. The server flag is on (set/stream will still register\n"
                "  layers) but nothing is painted until a client attaches WITH the flag:\n"
                "    1) press prefix+q to detach\n"
                "    2) run `herdr` to reattach\n"
                "  (or restart herdr entirely). Re-run this test afterwards.\n"
            )
            if not args.force:
                return 2
            info = {"cell_width_px": 8, "cell_height_px": 16}
        elif e.code == "feature_disabled":
            print(f"\n[herdr-kitty] FAIL: server-side flag off: {e}\n"
                  "  Add [experimental] kitty_graphics = true to ~/.config/herdr/config.toml\n"
                  "  and run `herdr server reload-config`.\n")
            return 2
        else:
            raise

    if args.stream:
        png = quadrant_png(0)
        sock = g.stream_open(pane)
        print("[herdr-kitty] stream open -> ok (dedicated socket)")
        try:
            for i in range(1, args.stream + 1):
                frame = png if i == 1 else quadrant_png(i)
                err = g.stream_send_frame(
                    sock, "png", W, H, frame,
                    placement=fit_placement(g.pane_rect(pane), info.get("cell_width_px", 8),
                                            info.get("cell_height_px", 16), W, H),
                    sequence=i, revision=i,
                )
                if err:
                    print(f"[herdr-kitty] frame {i}: server error -> {err.strip()}")
                    return 1
                time.sleep(0.1)
            print(f"[herdr-kitty] stream frames 1..{args.stream} sent (silent ok per frame)")
        finally:
            sock.close()
            print("[herdr-kitty] stream socket closed -> layer cleared (server log: stream_closed)")
        return 0

    png = quadrant_png()
    placement = fit_placement(g.pane_rect(pane), info.get("cell_width_px", 8),
                              info.get("cell_height_px", 16), W, H)
    print(f"[herdr-kitty] set png {W}x{H} ({len(png)} bytes) placement={placement}")
    print("[herdr-kitty] set ->", g.set_png(pane, png, W, H, placement))
    print("\n[herdr-kitty] Image registered. Expect red/blue quadrants with a green band.")
    print("[herdr-kitty] Leave it displayed (Ctrl+C later + `python3 dev/herdr_kitty_test.py --clear` to remove).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
