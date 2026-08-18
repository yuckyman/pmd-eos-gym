"""Prepare libretro .srm from a NO$GBA-style 512KB dump or raw .sav."""

from __future__ import annotations

from pathlib import Path

SRAM_SIZE = 131072  # EoS EEPROM save in melonDS DS


def default_src_sav(roms: Path) -> Path | None:
    for name in (
        "pokemon-mystery-dungeon-explorers.29093.duc.(NO$GBA_512KB).SAV",
        "pmdsky.us.sav",
    ):
        p = roms / name
        if p.is_file():
            return p
    return None


def prepare_srm(
    src_sav: Path,
    save_dir: Path,
    rom_stem: str = "pmdsky.us",
) -> bytes:
    """Copy first 128KB into save_dir/*.srm paths melonDS expects."""
    if not src_sav.is_file():
        raise FileNotFoundError(f"missing battery dump: {src_sav}")
    raw = src_sav.read_bytes()
    sram = raw[:SRAM_SIZE]
    save_dir.mkdir(parents=True, exist_ok=True)
    melon = save_dir / "melonDS DS"
    melon.mkdir(parents=True, exist_ok=True)
    paths = [
        save_dir / f"{rom_stem}.srm",
        melon / f"{rom_stem}.srm",
    ]
    for dest in paths:
        dest.write_bytes(sram)
    return sram
