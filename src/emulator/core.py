"""Core emulator wrapper: melonDS DS libretro core + framebuffer + savestates.

This is the layer the plan calls the "artificial retina + motor system":
  - run N emulated frames
  - capture the framebuffer as a PIL image
  - inject RetroPad input
  - save/load emulator savestates

Pixel format note: we never assume the core's native pixel format.
:class:`ArrayVideoDriver.screenshot` normalizes every supported format
to 4 bytes-per-pixel RGBA (alpha always 255), which we slice to RGB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from libretro import Session
from libretro.drivers import ArrayVideoDriver
from PIL import Image

from .input import GamepadDriver
from .memory import MemoryReader

CORE_PATH = "/opt/cores/melondsds_libretro.so"


class SilentLogDriver:
    """Discard core log messages (melonDS is chatty during boot)."""

    def log(self, level, fmt: bytes) -> None:  # protocol: LogDriver.log
        pass

# Option value strings verified against melonds-ds src/libretro/config/constants.hpp.
DEFAULT_OPTIONS: dict[str, str] = {
    "melonds_render_mode": "software",       # headless: no OpenGL context needed
    "melonds_screen_layout1": "top-bottom",  # both DS screens, stacked
}


class Emulator:
    """A headless melonDS DS session for one ROM."""

    def __init__(
        self,
        rom_path: str | Path,
        core_path: str | Path = CORE_PATH,
        options: dict[str, str] | None = None,
        quiet_logs: bool = False,
    ) -> None:
        self.core_path = Path(core_path)
        self.rom_path = Path(rom_path)
        self.video = ArrayVideoDriver()
        self.gamepad = GamepadDriver()
        self.memory = MemoryReader(self._get_memory)
        opts = {**DEFAULT_OPTIONS, **(options or {})}
        self.session = Session(
            str(self.core_path),
            self.rom_path,
            video=self.video,
            input=self.gamepad,
            options=opts,
            log=SilentLogDriver() if quiet_logs else None,
        )

    def _get_memory(self, mem_id: int):
        """Deferred accessor so the MemoryReader works after Session init."""
        return self.session.core.get_memory(mem_id) if self.session else None

    # -- lifecycle -----------------------------------------------------

    def __enter__(self) -> "Emulator":
        self.session.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self.session.__exit__(exc_type, exc_val, exc_tb)

    def close(self) -> None:
        """Unload the game and deinitialize the core."""
        self.session.__exit__(None, None, None)

    # -- simulation ----------------------------------------------------

    def run_frames(self, n: int) -> None:
        """Advance the emulator by ``n`` frames (one frame == one DS frame at 60 Hz)."""
        for _ in range(n):
            self.session.run()

    # -- observation ---------------------------------------------------

    def frame_image(self) -> Image.Image | None:
        """Return the most recent framebuffer as an RGB PIL image, or None if none yet."""
        shot = self.video.screenshot(prerotate=False)
        if shot is None:
            return None
        nbytes = shot.width * shot.height * 4
        raw = np.frombuffer(shot.data, dtype=np.uint8)[:nbytes]
        rgba = raw.reshape(shot.height, shot.width, 4)
        return Image.fromarray(np.ascontiguousarray(rgba[:, :, :3]), mode="RGB")

    # -- savestates ----------------------------------------------------

    def save_state(self) -> bytes | None:
        """Serialize the current emulator state. Returns None if unsupported."""
        size = self.session.core.serialize_size()
        if size == 0:
            return None
        buf = bytearray(size)
        if not self.session.core.serialize(buf):
            return None
        return bytes(buf)

    def load_state(self, state: bytes) -> bool:
        """Restore a previously saved state. Returns False on failure."""
        return self.session.core.unserialize(state)
