"""Read emulated DS memory through the libretro memory API.

Main RAM is exposed as ``RETRO_MEMORY_SYSTEM_RAM`` with base 0x02000000
(4 MB). All pmdsky-debug symbol addresses (e.g. DUNGEON_PTR @ 0x2353538)
are offsets into this region.

This is the foundation for RAM-state observations: instead of feeding the RL
agent raw pixels (CNN-heavy, too slow for $30 hardware), we read the game
state directly (position, belly, HP, stairs...) as a compact vector.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

MAIN_RAM_BASE = 0x02000000
RETRO_MEMORY_SYSTEM_RAM = 2


class MemoryReader:
    """Typed reads from the emulated DS main RAM via a libretro core."""

    def __init__(self, get_memory: Callable[[int], memoryview | None]) -> None:
        self._get_memory = get_memory
        self._cache: memoryview | None = None

    @property
    def _ram(self) -> memoryview | None:
        if self._cache is None:
            self._cache = self._get_memory(RETRO_MEMORY_SYSTEM_RAM)
        return self._cache

    def invalidate(self) -> None:
        """Drop the cached buffer (call if the core reinitializes memory)."""
        self._cache = None

    def read(self, addr: int, size: int) -> bytes | None:
        """Read ``size`` raw bytes at an absolute DS address (or None if unavailable)."""
        ram = self._ram
        if ram is None:
            return None
        off = addr - MAIN_RAM_BASE
        if off < 0 or off + size > len(ram):
            return None
        return bytes(ram[off : off + size])

    def u8(self, addr: int) -> int | None:
        return None if (b := self.read(addr, 1)) is None else b[0]

    def u16(self, addr: int) -> int | None:
        return None if (b := self.read(addr, 2)) is None else struct.unpack("<H", b)[0]

    def u32(self, addr: int) -> int | None:
        return None if (b := self.read(addr, 4)) is None else struct.unpack("<I", b)[0]

    def s8(self, addr: int) -> int | None:
        return None if (b := self.read(addr, 1)) is None else struct.unpack("<b", b)[0]

    def s16(self, addr: int) -> int | None:
        return None if (b := self.read(addr, 2)) is None else struct.unpack("<h", b)[0]

    def ptr(self, addr: int) -> int | None:
        """Read a 32-bit pointer value; treat 0/None as null."""
        return self.u32(addr)
