#!/usr/bin/env python3
"""Visible env observer: stream the game into a herdr pane + show RAM debug live.

Loads an in-dungeon savestate, runs a scripted walk, streams each frame into a
herdr pane (pane.graphics.stream) so you can SEE the emulation, and prints the
RAM state (leader pos, stairs, distance, reward) live.

Usage:  python3 dev/observe_env.py --pane wE:p1T [--state exp_0300] [--script rrddll]
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from herdr_graphics import HerdrGraphics, fit_placement  # noqa: E402
from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402

CORE = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM = HERE.parent / "roms" / "pmdsky.us.nds"
BASE = HERE.parent / "tests" / "scr"
DIRS = {"u": "UP", "d": "DOWN", "l": "LEFT", "r": "RIGHT", "a": "A"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", required=True)
    ap.add_argument("--state", default="exp_0300.state")
    ap.add_argument("--script", default="l l l l d d d d", help="direction sequence, space-separated")
    ap.add_argument("--hold", type=int, default=16, help="frames per action hold")
    args = ap.parse_args()

    g = HerdrGraphics()
    info = g.info(args.pane)
    rect = g.pane_rect(args.pane)
    cols = max((rect or {}).get("width", 40), 1)
    rows = max((rect or {}).get("height", 20), 1)
    max_w, max_h = cols * info["cell_width_px"], rows * info["cell_height_px"]
    sock = g.stream_open(args.pane)
    print(f"[observe] pane={args.pane} state={args.state} stream open", flush=True)

    actions = [DIRS[c] for c in args.script.split()]
    log = open("/tmp/observe_env.log", "w", buffering=1)

    try:
        with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
            data = (BASE / args.state).read_bytes()
            env.load_state(data)
            env.run_frames(3)
            reader = GameStateReader(env.memory)
            seq = 0
            i = 0
            while True:
                # hold the current action for one dungeon turn
                if i < len(actions):
                    btn = actions[i]
                    gp = env.gamepad
                    gp.press(btn)
                    env.run_frames(args.hold)
                    gp.release_all()
                    env.run_frames(6)
                    i += 1
                else:
                    env.run_frames(args.hold)

                s = reader.read_state()
                line = (f"[observe] action={i}/{len(actions) if i <= len(actions) else '-'} "
                        f"leader=({s.leader_x},{s.leader_y}) stairs=({s.stairs_x},{s.stairs_y}) "
                        f"dist={s.stairs_dist} stepped={s.stepped_on_stairs} "
                        f"hunger={s.hunger_tracker} in_dungeon={s.in_dungeon}")
                print(line, flush=True)
                log.write(line + "\n")

                img = env.frame_image()
                if img is not None:
                    scale = min(max_w / img.width, max_h / img.height, 4.0)
                    disp = img.resize(
                        (max(int(img.width * scale), 1), max(int(img.height * scale), 1)),
                        Image.LANCZOS,
                    )
                    buf = io.BytesIO()
                    disp.save(buf, format="PNG", compress_level=0)
                    placement = fit_placement(rect, info["cell_width_px"], info["cell_height_px"],
                                              disp.width, disp.height)
                    seq += 1
                    g.stream_send_frame(sock, "png", disp.width, disp.height, buf.getvalue(),
                                        placement=placement, sequence=seq, revision=seq)
                time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        try:
            sock.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
