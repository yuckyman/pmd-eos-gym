"""Milestone 2: inject controller input and observe the frame change.

Boots to the title screen, then presses START and watches the screen change
(title -> main menu). Also prints the core's own input descriptors so we know
exactly what each RetroPad button maps to on melonDS DS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from libretro.api.input import DeviceIdJoypad
from PIL import Image

from emulator import Emulator

ROM_PATH = Path("/app/roms/pmdsky.us.nds")
OUT_DIR = Path("/app/tests/m2")
BOOT_FRAMES = 1800  # enough to reach the title screen


def _diff(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB")).astype(int)
    b = np.asarray(img_b.convert("RGB")).astype(int)
    return float(np.abs(a - b).mean())


def main() -> int:
    if not ROM_PATH.is_file():
        print(f"[m2] ERROR: ROM not found at {ROM_PATH}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with Emulator(rom_path=ROM_PATH) as env:
        print("[m2] booting to title...")
        env.run_frames(BOOT_FRAMES)
        title = env.frame_image()
        title.save(OUT_DIR / "01_title.png")
        print(f"[m2] title captured: {title.size}")

        # What does the core say its buttons are?
        descs = env.session.input.descriptors
        print("[m2] core input descriptors:")
        for d in descs or []:
            print(f"      id={d.id:<3} {d.description!r}")
        print(f"[m2] device capabilities: {env.session.input.device_capabilities}")

        baseline = np.asarray(title.convert("RGB")).astype(int)

        # Press START for ~10 frames (a tap), then watch the aftermath.
        # The title runs through a fade-to-black (~1s) before the main menu.
        print("[m2] pressing START...")
        env.gamepad.press(DeviceIdJoypad.START)
        env.run_frames(10)
        env.gamepad.release(DeviceIdJoypad.START)
        env.run_frames(300)

        after = env.frame_image()
        after.save(OUT_DIR / "02_after_start.png")
        mean_diff = float(np.abs(np.asarray(after.convert("RGB")).astype(int) - baseline).mean())
        menu_std = float(np.asarray(after.convert("RGB")).astype(int).std())
        print(f"[m2] mean abs pixel diff after START: {mean_diff:.1f}")
        print(f"[m2] post-press frame std (content-richness): {menu_std:.1f}")
        changed = mean_diff > 2.0 and menu_std > 5.0
        print(f"[m2] RESULT: {'FRAME CHANGED - input injection works' if changed else 'no visible change'}")

        if not changed:
            print("[m2] note: if the title requires a different button, try A/B/START combos.")

    return 0 if changed else 2


if __name__ == "__main__":
    sys.exit(main())
