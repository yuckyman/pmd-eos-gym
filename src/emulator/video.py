"""Libretro software framebuffer → packed RGB (no PIL, no window).

melonDS DS is a software core. ``ArrayVideoDriver`` already holds the last
``retro_video_refresh`` buffer; this just unpacks it with numpy so a viewer
can blit. Headless training never calls this.
"""

from __future__ import annotations

import numpy as np

# libretro PixelFormat values (keep numeric so we don't import libretro here)
_FMT_RGB1555 = 0
_FMT_XRGB8888 = 1
_FMT_RGB565 = 2


def framebuffer_rgb(driver) -> np.ndarray | None:
    """Return a contiguous ``(H, W, 3)`` uint8 RGB copy of ``driver``'s last frame.

    ``driver`` is an ``ArrayVideoDriver`` (or a test double with ``_frame``,
    ``_frame_dims``, ``_pixel_format``). Returns None if no frame yet.
    """
    frame = getattr(driver, "_frame", None)
    dims = getattr(driver, "_frame_dims", None)
    if frame is None or dims is None:
        return None
    w, h, pitch = int(dims.width), int(dims.height), int(dims.pitch)
    if w <= 0 or h <= 0 or pitch <= 0:
        return None
    fmt = int(getattr(driver, "_pixel_format", _FMT_RGB1555))
    buf = np.frombuffer(frame, dtype=np.uint8, count=h * pitch).reshape(h, pitch)
    if fmt == _FMT_XRGB8888:
        bgra = buf[:, : w * 4].reshape(h, w, 4)
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return rgb
    packed = buf[:, : w * 2]
    lo = packed[:, 0::2].astype(np.uint16)
    hi = packed[:, 1::2].astype(np.uint16)
    u16 = lo | (hi << 8)
    if fmt == _FMT_RGB565:
        r = ((u16 >> 11) & 31) << 3
        g = ((u16 >> 5) & 63) << 2
        b = (u16 & 31) << 3
        r |= r >> 5
        g |= g >> 6
        b |= b >> 5
        return np.ascontiguousarray(np.dstack((r, g, b)).astype(np.uint8))
    # RGB1555 (default libretro)
    r = ((u16 >> 10) & 31) << 3
    g = ((u16 >> 5) & 31) << 3
    b = (u16 & 31) << 3
    r |= r >> 5
    g |= g >> 5
    b |= b >> 5
    return np.ascontiguousarray(np.dstack((r, g, b)).astype(np.uint8))


def crop_framebuffer(rgb: np.ndarray, screen: str = "both") -> np.ndarray:
    """Return one DS screen from a stacked top+bottom framebuffer."""
    if screen == "both":
        return rgb
    h = int(rgb.shape[0])
    if h < 384:
        return rgb
    if screen == "bottom":
        return np.ascontiguousarray(rgb[192:384, :, :])
    if screen == "top":
        return np.ascontiguousarray(rgb[0:192, :, :])
    return rgb
