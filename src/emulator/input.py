"""Joypad (RetroPad) input for the emulator.

Wraps libretro.py's :class:`IterableInputDriver` (which implements the full
InputDriver protocol) with a simple "set of held buttons" API. Each frame's
poll yields a :class:`PortState` snapshot of the currently held buttons.
"""

from __future__ import annotations

from collections.abc import Iterator

from libretro.api.input import (
    DeviceIdJoypad,
    JoypadState,
    Pointer,
    PointerState,
)
from libretro.drivers import IterableInputDriver
from libretro.drivers.input.iterable import PortState

# Pointer space is [-32767, 32767] in melonDS DS (screenlayout.hpp); framebuffer
# pixels map linearly to it. Use framebuffer coordinates with touch_fb().
POINTER_MAX = 32767
FRAMEBUFFER_W = 256
FRAMEBUFFER_H = 384  # both screens stacked (top 192 + bottom 192)

# DeviceIdJoypad enum names (A, UP, L2, ...) lowercase to JoypadState fields (a, up, l2, ...).
_BUTTON_FIELDS = {
    btn: btn.name.lower()
    for btn in DeviceIdJoypad
    if btn.name != "MASK"
}


class GamepadDriver(IterableInputDriver):
    """Virtual RetroPad whose buttons are held/released programmatically."""

    def __init__(self) -> None:
        self._held: set[DeviceIdJoypad] = set()
        self._touch: Pointer | None = None
        super().__init__(input_generator=self._state_feed())

    def _state_feed(self) -> Iterator[PortState]:
        while True:
            yield PortState(
                joypad=JoypadState(**{_BUTTON_FIELDS[b]: True for b in self._held}),
                pointer=(
                    PointerState(pointers=(self._touch,)) if self._touch else None
                ),
            )

    # -- control API ---------------------------------------------------

    def press(self, *buttons: DeviceIdJoypad | str) -> None:
        """Press (hold) one or more buttons until released."""
        for b in buttons:
            self._held.add(self._coerce(b))

    def release(self, *buttons: DeviceIdJoypad | str) -> None:
        """Release one or more buttons."""
        for b in buttons:
            self._held.discard(self._coerce(b))

    def set(self, button: DeviceIdJoypad | str, value: bool) -> None:
        """Set a single button's state."""
        if value:
            self._held.add(self._coerce(button))
        else:
            self._held.discard(self._coerce(button))

    def release_all(self) -> None:
        """Release every button (touch state is untouched)."""
        self._held.clear()

    # -- touch ---------------------------------------------------------

    def touch(self, x: int, y: int) -> None:
        """Press the touch screen at pointer-space coordinates (x, y)."""
        self._touch = Pointer(x=int(x), y=int(y), pressed=True, is_offscreen=False)

    def touch_fb(self, px: int, py: int) -> None:
        """Press the touch screen at a framebuffer pixel (0..255, 0..383)."""
        x = round(px / FRAMEBUFFER_W * 2 * POINTER_MAX) - POINTER_MAX
        y = round(py / FRAMEBUFFER_H * 2 * POINTER_MAX) - POINTER_MAX
        self.touch(x, y)

    def release_touch(self) -> None:
        """Lift the stylus."""
        self._touch = Pointer(x=0, y=0, pressed=False, is_offscreen=False)

    @property
    def held(self) -> tuple[DeviceIdJoypad, ...]:
        return tuple(sorted(self._held, key=lambda b: b.value))

    @staticmethod
    def _coerce(button: DeviceIdJoypad | str) -> DeviceIdJoypad:
        if isinstance(button, DeviceIdJoypad):
            return button
        return DeviceIdJoypad[str(button).upper()]
