"""RAM dialogue / level-up window detection — no emulator."""

from __future__ import annotations

import struct

from emulator.memory import MAIN_RAM_BASE, MemoryReader
from environment.game_state import (
    ALERT_BOX_PTR_OFF,
    ALERT_FRAMES_OFF,
    ALERT_LOADING_STATUS_OFF,
    DIALOGUE_WINDOW_ID_OFF,
    DUNGEON_DIALOGUE_INFO_PTR_ADDR,
    MENU_WINDOW_ID_OFF,
    MESSAGE_LOG_INFO_ADDR,
    PORTRAIT_WINDOW_ID_OFF,
    GameStateReader,
)
from environment.actuators import dismiss_messages

INFO = 0x02300000


def _ram() -> bytearray:
    return bytearray(4 * 1024 * 1024)


def _reader(ram: bytearray) -> GameStateReader:
    return GameStateReader(MemoryReader(lambda _id: memoryview(ram)))


def _put_u32(ram: bytearray, addr: int, val: int) -> None:
    struct.pack_into("<I", ram, addr - MAIN_RAM_BASE, val)


def _put_s8(ram: bytearray, addr: int, val: int) -> None:
    ram[addr - MAIN_RAM_BASE] = val & 0xFF


def _ids(ram, dlg=-1, menu=-1, port=-1) -> GameStateReader:
    _put_u32(ram, DUNGEON_DIALOGUE_INFO_PTR_ADDR, INFO)
    _put_s8(ram, INFO + DIALOGUE_WINDOW_ID_OFF, dlg)
    _put_s8(ram, INFO + MENU_WINDOW_ID_OFF, menu)
    _put_s8(ram, INFO + PORTRAIT_WINDOW_ID_OFF, port)
    return _reader(ram)


def test_idle_not_blocking() -> None:
    r = _ids(_ram())
    r.note_ui_idle()
    assert r.dialogue_open() is False


def test_level_up_portrait_blocks() -> None:
    ram = _ram()
    r = _ids(ram)
    r.note_ui_idle()
    _put_s8(ram, INFO + DIALOGUE_WINDOW_ID_OFF, 3)
    _put_s8(ram, INFO + PORTRAIT_WINDOW_ID_OFF, 4)
    assert r.dialogue_open() is True


def test_idle_snapshot_ignores_slot_zero() -> None:
    """Minimap occupying window 0 is not a textbox if that's the load-time UI."""
    ram = _ram()
    r = _ids(ram, dlg=0, menu=-1, port=-1)
    r.note_ui_idle()
    assert r.dialogue_open() is False
    _put_s8(ram, INFO + DIALOGUE_WINDOW_ID_OFF, 3)
    assert r.dialogue_open() is True
    _put_s8(ram, INFO + DIALOGUE_WINDOW_ID_OFF, 0)
    assert r.dialogue_open() is False


def test_alert_box_does_not_count_as_dialogue() -> None:
    ram = _ram()
    r = _ids(ram)
    r.note_ui_idle()
    ab = 0x02310000
    _put_u32(ram, MESSAGE_LOG_INFO_ADDR + ALERT_BOX_PTR_OFF, ab)
    _put_u32(ram, ab + ALERT_LOADING_STATUS_OFF, 2)
    struct.pack_into("<h", ram, ab + ALERT_FRAMES_OFF - MAIN_RAM_BASE, 100)
    assert r.dialogue_open() is False
    assert r.alert_busy() is True


class _Emu:
    def run_frames(self, n: int) -> None:
        return None


def test_dismiss_taps_once_per_box() -> None:
    class Boxes:
        def __init__(self, n: int) -> None:
            self.left = n

        def dialogue_open(self) -> bool:
            return self.left > 0

        def alert_busy(self) -> bool:
            return False

        def ack(self) -> None:
            self.left = max(0, self.left - 1)

    boxes = Boxes(3)
    n = dismiss_messages(_Emu(), boxes, tap_fn=boxes.ack)
    assert n == 3, n
    n0 = dismiss_messages(_Emu(), Boxes(0), tap_fn=lambda: None)
    assert n0 == 0, n0


if __name__ == "__main__":
    test_idle_not_blocking()
    test_level_up_portrait_blocks()
    test_idle_snapshot_ignores_slot_zero()
    test_alert_box_does_not_count_as_dialogue()
    test_dismiss_taps_once_per_box()
    print("test_dialogue: ok")
