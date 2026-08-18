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

import time
from pathlib import Path

import numpy as np
from libretro import Session
from libretro.drivers import ArrayVideoDriver
from PIL import Image

from .input import GamepadDriver
from .memory import MemoryReader
from .sdl_view import ViewClosed
from .video import framebuffer_rgb

CORE_PATH = "/opt/cores/melondsds_libretro.so"
DS_FPS = 59.826  # native DS refresh; speed=1.0 paces run_frames to this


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
        save_dir: str | Path | None = None,
    ) -> None:
        self.core_path = Path(core_path)
        self.rom_path = Path(rom_path)
        self.video = ArrayVideoDriver()
        self.gamepad = GamepadDriver()
        self.memory = MemoryReader(self._get_memory)
        self._frame_cache: Image.Image | None = None
        self._speed: float | None = None
        self._pace_t0 = 0.0
        self._pace_frames = 0
        self._on_frame = None  # optional () -> None after each DS frame
        self._view = None  # optional SdlView; blit after every DS frame
        opts = {**DEFAULT_OPTIONS, **(options or {})}
        session_kw = dict(
            video=self.video,
            input=self.gamepad,
            options=opts,
            log=SilentLogDriver() if quiet_logs else None,
        )
        if save_dir is not None:
            from libretro.drivers import ExplicitPathDriver
            save = Path(save_dir).resolve()
            save.mkdir(parents=True, exist_ok=True)
            # melonDS needs a system dir (BIOS/firmware). keep it off the save
            # dir so a .sav sitting there is not scanned as NDS firmware.
            system = save / "system"
            system.mkdir(parents=True, exist_ok=True)
            session_kw["path"] = ExplicitPathDriver(
                corepath=str(self.core_path),
                save=str(save),
                system=str(system),
            )
        self.session = Session(
            str(self.core_path),
            self.rom_path,
            **session_kw,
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
        if self.session is None:
            return
        try:
            self.session.__exit__(None, None, None)
        finally:
            self.memory.invalidate()
            self._frame_cache = None
            self.session = None

    # -- simulation ----------------------------------------------------

    def set_speed(self, speed: float | None) -> None:
        """Pace ``run_frames`` to DS realtime. ``1.0`` = 1x, ``None``/0 = uncapped."""
        self._speed = float(speed) if speed and speed > 0 else None
        self.sync_clock()

    def sync_clock(self) -> None:
        """Reset the realtime clock (call after load_state so we don't catch up)."""
        self._pace_t0 = time.perf_counter()
        self._pace_frames = 0

    def set_frame_hook(self, fn) -> None:
        """Called after each DS frame (cache already invalidated). Keep it cheap."""
        self._on_frame = fn

    def attach_view(self, view) -> None:
        """Blit each DS frame to an SDL window. None detaches (headless again)."""
        self._view = view

    def run_frames(self, n: int) -> None:
        """Advance the emulator by ``n`` frames (one frame == one DS frame at ~60 Hz)."""
        for _ in range(n):
            self.session.run()
            self._frame_cache = None
            if self._view is not None:
                if not self._view.present_driver(self.video):
                    raise ViewClosed("sdl window closed")
            if self._on_frame is not None:
                self._on_frame()
            if self._speed:
                self._pace_frames += 1
                target = self._pace_t0 + self._pace_frames / (DS_FPS * self._speed)
                delay = target - time.perf_counter()
                if delay > 0.0005:
                    time.sleep(delay)

    # -- observation ---------------------------------------------------

    def frame_image(self) -> Image.Image | None:
        """Return the most recent framebuffer as an RGB PIL image, or None if none yet."""
        if self._frame_cache is not None:
            return self._frame_cache
        shot = self.video.screenshot(prerotate=False)
        if shot is None:
            return None
        nbytes = shot.width * shot.height * 4
        raw = np.frombuffer(shot.data, dtype=np.uint8)[:nbytes]
        rgba = raw.reshape(shot.height, shot.width, 4)
        rgb = rgba[:, :, :3]
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        self._frame_cache = Image.fromarray(rgb, mode="RGB")
        return self._frame_cache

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

    def load_battery_save(self, data: bytes) -> int:
        """Inject cartridge SRAM into ``RETRO_MEMORY_SAVE_RAM``.

        melonDS DS exposes an empty SRAM buffer; RetroArch normally fills it
        from a ``.srm``. libretro.py does not, so callers must inject.
        Reset first (clears the buffer to 0xFF), then write, then run frames.
        Returns bytes written.
        """
        self.session.core.reset()
        mv = self.session.core.get_memory(0)  # RETRO_MEMORY_SAVE_RAM
        if mv is None:
            raise RuntimeError("SAVE_RAM unavailable")
        n = min(len(data), len(mv))
        mv[:n] = data[:n]
        self.memory.invalidate()
        self._frame_cache = None
        return n

    def load_state(self, state: bytes) -> bool:
        """Restore a previously saved state. Returns False on failure."""
        ok = self.session.core.unserialize(state)
        if ok:
            self.memory.invalidate()
            self._frame_cache = None
            self.sync_clock()
        return ok
