"""Milestone 3: savestate round-trip + emulator determinism.

1. Boot to the title screen, save the state.
2. Progress the game (START -> main menu) so the state is "ahead".
3. Restore the saved state -> should be back at the title.
4. Determinism check: from the same savestate, run the same frames twice;
   the two resulting frames must be pixel-identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from emulator import Emulator

ROM_PATH = Path("/app/roms/pmdsky.us.nds")
OUT_DIR = Path("/app/tests/m3")
BOOT_FRAMES = 1800


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB")).astype(int)


def _diff(a: Image.Image, b: Image.Image) -> float:
    return float(np.abs(_arr(a) - _arr(b)).mean())


def main() -> int:
    if not ROM_PATH.is_file():
        print(f"[m3] ERROR: ROM not found at {ROM_PATH}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True

    with Emulator(rom_path=ROM_PATH) as env:
        print("[m3] booting to title...")
        env.run_frames(BOOT_FRAMES)
        env.run_frames(2)
        title_a = env.frame_image()
        title_a.save(OUT_DIR / "01_title_a.png")

        # -- save state ------------------------------------------------
        state = env.save_state()
        if state is None:
            print("[m3] FAIL: core returned no serialized state")
            return 2
        print(f"[m3] savestate size: {len(state)} bytes")

        # -- progress the game forward ----------------------------------
        print("[m3] advancing to main menu (START)...")
        env.gamepad.press("START")
        env.run_frames(10)
        env.gamepad.release("START")
        env.run_frames(300)
        menu = env.frame_image()
        menu.save(OUT_DIR / "02_menu.png")
        print(f"[m3] advanced; title-vs-menu diff: {_diff(title_a, menu):.1f}")

        # -- restore -----------------------------------------------------
        # NOTE: after load_state, run exactly 1 frame, then capture — the
        # first post-restore frame reproduces the saved moment exactly.
        # (The title screen does one one-shot animation frame then sits static,
        # and auto-advances to the intro movie after ~5s idle — so always
        # compare frames at the same emulated time, and don't assume the
        # title screen is a stable idle state.)
        restored = env.load_state(state)
        if not restored:
            print("[m3] FAIL: load_state returned False")
            return 2
        env.run_frames(1)
        title_b = env.frame_image()
        title_b.save(OUT_DIR / "03_title_restored.png")
        d = _diff(title_a, title_b)
        print(f"[m3] title vs restored-title (same emulated time) diff: {d:.4f}")
        round_trip_ok = d < 1.0
        print(f"[m3] round-trip: {'OK' if round_trip_ok else 'MISMATCH'}")
        ok = ok and round_trip_ok

        # -- determinism -------------------------------------------------
        def run_sixty() -> Image.Image:
            env.load_state(state)
            env.run_frames(62)
            return env.frame_image()

        x1 = run_sixty()
        x2 = run_sixty()
        d = _diff(x1, x2)
        print(f"[m3] determinism: same state+frames twice -> diff {d:.4f}")
        det_ok = d < 0.01
        print(f"[m3] determinism: {'OK' if det_ok else 'NONDETERMINISTIC'}")
        ok = ok and det_ok
        x1.save(OUT_DIR / "04_det_run1.png")

    print(f"[m3] RESULT: {'ALL PASS' if ok else 'SOME CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
