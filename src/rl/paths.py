"""Resolve ROM and libretro core paths.

Canonical module: ``emulator.paths``. This shim keeps older imports working.
"""

from emulator.paths import (  # noqa: F401
    _RL,
    battery_srm,
    pick_core,
    pick_rom,
    rl_dir,
    save_dir,
    scr,
    scr_dir,
)
