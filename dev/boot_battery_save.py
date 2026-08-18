"""Boot the 100% battery save (not a libretro savestate) and reach the main menu.

For manual play / walk to crossroads, use dev/play.py instead.

Keeps the original dump in roms/; working copy is a 128KB .srm under roms/saves/.
Usage: PYTHONPATH=src:dev python3 dev/boot_battery_save.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from battery_save import default_src_sav, prepare_srm
from emulator import Emulator
from rl.lock import agent_lock

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = Path("roms/pmdsky.us.nds")
SAVE_DIR = Path("roms/saves")
OUT = Path("tests/frames/boot_100pct")
BOOT_FRAMES = 1800
SRC_SAV = default_src_sav(Path("roms"))


def _shot(env: Emulator, name: str):
    img = env.frame_image()
    if img is None:
        print(f"  {name}: no frame")
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    img.save(path)
    print(f"  saved {path} size={img.size}")
    return img


def main() -> int:
    if SRC_SAV is None:
        raise SystemExit("no battery dump in roms/ (NO$GBA .SAV or pmdsky.us.sav)")
    sram = prepare_srm(SRC_SAV, SAVE_DIR)
    print(f"prepared srm from {SRC_SAV.name} ({len(sram)} bytes)")
    with agent_lock():
        with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True,
                      save_dir=SAVE_DIR) as env:
            n = env.load_battery_save(sram)
            print(f"save_dir={env.session.save_dir} injected {n} SRAM bytes")
            print(f"booting {BOOT_FRAMES} frames...")
            step = 60
            left = BOOT_FRAMES
            while left > 0:
                n = min(step, left)
                env.run_frames(n)
                left -= n
            _shot(env, "01_after_boot.png")

            print("settle 300f (menu window)")
            env.run_frames(300)
            _shot(env, "02_settled.png")

            print("A tap")
            env.gamepad.press("A")
            env.run_frames(8)
            env.gamepad.release_all()
            env.run_frames(240)
            _shot(env, "03_after_a.png")
            env.run_frames(300)
            _shot(env, "04_after_a_wait.png")
    print("done. look at tests/frames/boot_100pct/ for Continue vs New Game")
    return 0


if __name__ == "__main__":
    sys.exit(main())
