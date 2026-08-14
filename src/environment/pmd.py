"""PMDSkyEnv: the environment interface (plan sections 10, 20-22).

Protects the boundary between the emulator and any agent:

    reset() -> Observation, info
    step(action) -> Observation, reward, terminated, truncated, info
    render() -> dict(top=..., bottom=...)
    save_state() -> bytes | None
    load_state(state) -> bool

Design choices (from the plan):
- Action repeat: one agent step == ``action_repeat`` emulated frames (section 10).
- Dual screens stay separate in the observation (section 22) — never concat them.
- No gymnasium dependency yet (section 5): we use the same return tuple shape
  so swapping in gymnasium later is trivial.
- Rewards are 0.0 for now (deferred until we build in-game objectives).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from emulator import Emulator

SCREEN_H = 192  # one DS screen
SCREEN_W = 256


@dataclass(frozen=True)
class Observation:
    """One agent observation: the two DS screens as uint8 RGB arrays + metadata."""

    top: np.ndarray  # (192, 256, 3) uint8
    bottom: np.ndarray  # (192, 256, 3) uint8
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "top", np.ascontiguousarray(self.top, dtype=np.uint8))
        object.__setattr__(self, "bottom", np.ascontiguousarray(self.bottom, dtype=np.uint8))


class PMDSkyEnv:
    """Headless Pokemon Mystery Dungeon: Explorers of Sky environment."""

    # Buttons step() accepts (any of the 12 DS buttons, singly or combined).
    BUTTONS: tuple[str, ...] = (
        "A", "B", "X", "Y", "L", "R", "START", "SELECT", "UP", "DOWN", "LEFT", "RIGHT",
    )
    # The plan's baseline action space (section 12).
    ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "A", "B")

    def __init__(
        self,
        rom_path: str | Path = "/app/roms/pmdsky.us.nds",
        core_path: str | Path = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = 8,
        boot_frames: int = 1800,
        quiet_logs: bool = True,
    ) -> None:
        self.rom_path = Path(rom_path)
        self.core_path = Path(core_path)
        self.action_repeat = int(action_repeat)
        self.boot_frames = int(boot_frames)
        self.quiet_logs = quiet_logs
        self._emulator: Emulator | None = None
        self._frame_count = 0

    # -- lifecycle -----------------------------------------------------

    def reset(self) -> tuple[Observation, dict]:
        """(Re)boot the game and return the first observation."""
        self.close()
        emu = Emulator(
            rom_path=self.rom_path,
            core_path=self.core_path,
            quiet_logs=self.quiet_logs,
        )
        emu.__enter__()
        self._emulator = emu
        self._frame_count = 0
        emu.run_frames(self.boot_frames)
        self._frame_count += self.boot_frames
        obs = self._observe()
        return obs, {"frame_count": self._frame_count}

    def close(self) -> None:
        """Shut down the emulator, if any."""
        if self._emulator is not None:
            try:
                self._emulator.close()
            except Exception:
                pass
            self._emulator = None

    # -- interaction ---------------------------------------------------

    def step(
        self, action: str | tuple[str, ...] | list[str]
    ) -> tuple[Observation, float, bool, bool, dict]:
        """Apply one action for ``action_repeat`` frames.

        ``action`` is one button name (e.g. "A") or a tuple of buttons held
        together (e.g. ("DOWN", "A")). Returns (obs, 0.0, False, False, info).
        """
        if self._emulator is None:
            raise RuntimeError("call reset() before step()")
        buttons = self._coerce_action(action)
        gpad = self._emulator.gamepad
        gpad.press(*buttons)
        try:
            self._emulator.run_frames(self.action_repeat)
        finally:
            gpad.release_all()
        self._frame_count += self.action_repeat
        obs = self._observe()
        info = {
            "frame_count": self._frame_count,
            "action": buttons,
            "action_repeat": self.action_repeat,
        }
        return obs, 0.0, False, False, info

    @staticmethod
    def _coerce_action(action: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
        names = action if isinstance(action, (tuple, list)) else (action,)
        out = tuple(str(b).upper() for b in names)
        for b in out:
            if b not in PMDSkyEnv.BUTTONS:
                raise ValueError(f"unknown button {b!r}; valid: {PMDSkyEnv.BUTTONS}")
        return out

    # -- observation ---------------------------------------------------

    def _observe(self) -> Observation:
        img = self._emulator.frame_image()
        if img is None:
            # No framebuffer yet: return blank screens.
            blank = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
            return Observation(blank, blank, {"frame_count": self._frame_count})
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)  # (384, 256, 3)
        return Observation(
            top=arr[:SCREEN_H],
            bottom=arr[SCREEN_H:],
            metadata={"frame_count": self._frame_count},
        )

    def render(self) -> dict[str, np.ndarray]:
        """Return {'top': ..., 'bottom': ...} as uint8 RGB arrays."""
        obs = self._observe()
        return {"top": obs.top, "bottom": obs.bottom}

    # -- savestates ----------------------------------------------------

    def save_state(self) -> bytes | None:
        if self._emulator is None:
            raise RuntimeError("call reset() before save_state()")
        return self._emulator.save_state()

    def load_state(self, state: bytes) -> bool:
        if self._emulator is None:
            raise RuntimeError("call reset() before load_state()")
        return self._emulator.load_state(state)
