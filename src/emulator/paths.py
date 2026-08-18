"""Resolve ROM and libretro core paths (container vs macOS dev)."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent

_CORE_CANDIDATES = (
    Path("/opt/cores/melondsds_libretro.so"),
    _ROOT / "dev/core-macos/melondsds_libretro.dylib",
)
_ROM_CANDIDATES = (
    Path("/app/roms/pmdsky.us.nds"),
    _ROOT / "roms/pmdsky.us.nds",
)
_SCR = _ROOT / "tests" / "scr"
_RL = _ROOT / "tests" / "rl"  # checkpoints / logs; imported by trainers
_SAVES = _ROOT / "roms" / "saves"


def scr_dir() -> Path:
    return _SCR


def rl_dir() -> Path:
    return _RL


def save_dir() -> Path:
    return _SAVES


def battery_srm() -> Path | None:
    """Working 128KB .srm (libretro SRAM). Original 512KB dump stays in roms/."""
    p = _SAVES / "pmdsky.us.srm"
    return p if p.is_file() else None


def pick_core() -> str:
    for p in _CORE_CANDIDATES:
        if p.exists():
            return str(p)
    return str(_CORE_CANDIDATES[0])


def pick_rom() -> str:
    for p in _ROM_CANDIDATES:
        if p.exists():
            return str(p)
    return str(_ROM_CANDIDATES[0])


def scr(name: str) -> str:
    return str(_SCR / name)
