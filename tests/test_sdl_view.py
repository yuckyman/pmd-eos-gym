"""Framebuffer RGB conversion — no window, no emulator."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from emulator.video import framebuffer_rgb, crop_framebuffer


def test_xrgb8888_bgrx_to_rgb() -> None:
    # one pixel: B=10 G=20 R=30 X=255
    frame = bytearray([10, 20, 30, 255])
    dims = SimpleNamespace(width=1, height=1, pitch=4)
    driver = SimpleNamespace(_frame=frame, _frame_dims=dims, _pixel_format=1)
    rgb = framebuffer_rgb(driver)
    assert rgb is not None
    assert rgb.shape == (1, 1, 3)
    assert list(rgb[0, 0]) == [30, 20, 10]


def test_rgb565_red() -> None:
    # RGB565 red ~ 0xF800 little-endian
    frame = bytearray([0x00, 0xF8])
    dims = SimpleNamespace(width=1, height=1, pitch=2)
    driver = SimpleNamespace(_frame=frame, _frame_dims=dims, _pixel_format=2)
    rgb = framebuffer_rgb(driver)
    assert rgb is not None
    assert rgb[0, 0, 0] >= 240
    assert rgb[0, 0, 1] < 16
    assert rgb[0, 0, 2] < 16


def test_empty() -> None:
    assert framebuffer_rgb(SimpleNamespace(_frame=None, _frame_dims=None)) is None


def test_crop_bottom_screen() -> None:
    rgb = np.zeros((384, 256, 3), dtype=np.uint8)
    rgb[192:, :, 0] = 255
    bottom = crop_framebuffer(rgb, "bottom")
    assert bottom.shape == (192, 256, 3)
    assert bottom[0, 0, 0] == 255
    assert crop_framebuffer(rgb, "both").shape == (384, 256, 3)


def main() -> int:
    test_xrgb8888_bgrx_to_rgb()
    print("[sdl] PASS xrgb8888")
    test_rgb565_red()
    print("[sdl] PASS rgb565")
    test_empty()
    print("[sdl] PASS empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
