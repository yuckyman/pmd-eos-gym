#!/usr/bin/env python3
"""Capture the stairs-interaction sequence: the interact screen + post-proceed frames.

Saves per-frame: PNG (full dual-screen), PNG of each screen (top/bottom), the raw
RGB framebuffer (.npy), and a metadata JSON (RAM state, action, frame index).

Usage: python3 dev/capture_stairs.py [--out tests/frames/stairs] [--state exp_0300]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402

CORE = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM = HERE.parent / "roms" / "pmdsky.us.nds"
BASE = HERE.parent / "tests" / "scr"
DIRS = {"u": "UP", "d": "DOWN", "l": "LEFT", "r": "RIGHT", "a": "A"}


def save_frame(env, out: Path, tag: str, meta: dict, seq: int) -> None:
    img = env.frame_image()
    if img is None:
        return
    img.save(out / f"{tag}_{seq:04d}.png")
    arr = np.asarray(img.convert("RGB"))
    np.save(out / f"{tag}_{seq:04d}.npy", arr)
    Image.fromarray(arr[:192]).save(out / f"{tag}_{seq:04d}_top.png")
    Image.fromarray(arr[192:]).save(out / f"{tag}_{seq:04d}_bottom.png")
    with open(out / "meta.jsonl", "a") as fh:
        fh.write(json.dumps({"seq": seq, "tag": tag, **meta}) + "\n")
    print(f"[capture] {tag}_{seq:04d}: {meta}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/frames/stairs")
    ap.add_argument("--state", default="exp_0300.state")
    ap.add_argument("--walk", default="l l l l l d d", help="walk to stairs")
    args = ap.parse_args()

    out = HERE.parent / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.jsonl").unlink(missing_ok=True)

    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state((BASE / args.state).read_bytes())
        env.run_frames(3)
        reader = GameStateReader(env.memory)
        g = env.gamepad
        seq = 0

        def snap(tag: str):
            nonlocal seq
            s = reader.read_state()
            meta = {
                "leader": [s.leader_x, s.leader_y],
                "stairs": [s.stairs_x, s.stairs_y],
                "dist": s.stairs_dist,
                "stepped": s.stepped_on_stairs,
                "end_floor": s.end_floor,
                "hunger": s.hunger_tracker,
                "in_dungeon": s.in_dungeon,
            }
            save_frame(env, out, tag, meta, seq)
            seq += 1

        # 1) walk to the stairs, capturing each step
        for step, c in enumerate(args.walk.split()):
            btn = DIRS[c]
            g.press(btn)
            env.run_frames(16)
            g.release_all()
            env.run_frames(10)
            snap(f"walk{step + 1}")

        # 2) the interact screen (stairs menu animating in) — hold still, capture a few
        for i in range(20):
            env.run_frames(8)
            snap("interact")

        # 3) press A (proceed/descend), capture the aftermath
        g.press("A")
        env.run_frames(12)
        g.release_all()
        for i, wait in enumerate([0, 30, 60, 120, 240]):
            env.run_frames(wait)
            snap("proceed")

    print(f"[capture] done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
