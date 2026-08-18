"""OS window that blits the libretro software framebuffer.

No kitty, no pty, no base64. SDL2's renderer picks the native backend
(Metal on macOS, GLES/KMSDRM on a Pi, D3D on Windows). The agent stays
headless until you attach a view.

System lib only — no pip wheel:

    macOS:  brew install sdl2
    Pi/Debian: sudo apt install libsdl2-2.0-0
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_uint32,
    c_void_p,
)

import numpy as np

from .video import framebuffer_rgb, crop_framebuffer

# --- SDL2 constants (SDL_video.h / SDL_render.h / SDL_events.h / SDL_pixels.h)

_SDL_INIT_VIDEO = 0x00000020
_SDL_WINDOWPOS_CENTERED = 0x2FFF0000
_SDL_WINDOW_RESIZABLE = 0x00000020
_SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
_SDL_RENDERER_ACCELERATED = 0x00000002
_SDL_RENDERER_PRESENTVSYNC = 0x00000004
_SDL_TEXTUREACCESS_STREAMING = 1
_SDL_QUIT = 0x100
_SDL_KEYDOWN = 0x300
_SDL_KEYUP = 0x301
_SDL_HINT_RENDER_SCALE_QUALITY = b"SDL_RENDER_SCALE_QUALITY"

# SDL_DEFINE_PIXELFORMAT(ARRAYU8=7, RGB=1, layout=0, bits=24, bytes=3)
_SDL_PIXELFORMAT_RGB24 = 0x17101803

_SDL_SCANCODE_A = 4
_SDL_SCANCODE_C = 6
_SDL_SCANCODE_M = 16
_SDL_SCANCODE_P = 19
_SDL_SCANCODE_Q = 20
_SDL_SCANCODE_V = 25
_SDL_SCANCODE_X = 27
_SDL_SCANCODE_Z = 29
_SDL_SCANCODE_RETURN = 40
_SDL_SCANCODE_ESCAPE = 41
_SDL_SCANCODE_TAB = 43
_SDL_SCANCODE_RIGHT = 79
_SDL_SCANCODE_LEFT = 80
_SDL_SCANCODE_DOWN = 81
_SDL_SCANCODE_UP = 82

# play.py / PMD buttons
_SCAN_TO_BTN = {
    _SDL_SCANCODE_UP: "UP",
    _SDL_SCANCODE_DOWN: "DOWN",
    _SDL_SCANCODE_LEFT: "LEFT",
    _SDL_SCANCODE_RIGHT: "RIGHT",
    _SDL_SCANCODE_Z: "A",
    _SDL_SCANCODE_X: "B",
    _SDL_SCANCODE_C: "X",
    _SDL_SCANCODE_V: "Y",
    _SDL_SCANCODE_RETURN: "START",
    _SDL_SCANCODE_TAB: "SELECT",
}


class ViewClosed(Exception):
    """User closed the SDL window."""


class _SDL_Event(Structure):
    _fields_ = [("type", c_uint32), ("data", ctypes.c_uint8 * 52)]


class _SDL_DisplayMode(Structure):
    _fields_ = [
        ("format", c_uint32),
        ("w", c_int),
        ("h", c_int),
        ("refresh_rate", c_int),
        ("driverdata", c_void_p),
    ]


def _load_sdl():
    names = []
    found = ctypes.util.find_library("SDL2")
    if found:
        names.append(found)
    names.extend(
        [
            "libSDL2-2.0.so.0",
            "libSDL2-2.0.dylib",
            "SDL2",
            "/opt/homebrew/lib/libSDL2-2.0.0.dylib",
            "/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0",
            "/usr/lib/arm-linux-gnueabihf/libSDL2-2.0.so.0",
        ]
    )
    last = None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError as e:
            last = e
            continue
        return lib
    raise OSError(
        "libSDL2 not found (brew install sdl2 / sudo apt install libsdl2-2.0-0)"
        + (f": {last}" if last else "")
    )


def _bind(lib) -> None:
    lib.SDL_Init.argtypes = [c_uint32]
    lib.SDL_Init.restype = c_int
    lib.SDL_Quit.argtypes = []
    lib.SDL_GetError.restype = c_char_p
    lib.SDL_SetHint.argtypes = [c_char_p, c_char_p]
    lib.SDL_SetHint.restype = c_int
    lib.SDL_CreateWindow.argtypes = [c_char_p, c_int, c_int, c_int, c_int, c_uint32]
    lib.SDL_CreateWindow.restype = c_void_p
    lib.SDL_DestroyWindow.argtypes = [c_void_p]
    lib.SDL_CreateRenderer.argtypes = [c_void_p, c_int, c_uint32]
    lib.SDL_CreateRenderer.restype = c_void_p
    lib.SDL_DestroyRenderer.argtypes = [c_void_p]
    lib.SDL_CreateTexture.argtypes = [c_void_p, c_uint32, c_int, c_int, c_int]
    lib.SDL_CreateTexture.restype = c_void_p
    lib.SDL_DestroyTexture.argtypes = [c_void_p]
    lib.SDL_UpdateTexture.argtypes = [c_void_p, c_void_p, c_void_p, c_int]
    lib.SDL_UpdateTexture.restype = c_int
    lib.SDL_RenderClear.argtypes = [c_void_p]
    lib.SDL_RenderCopy.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
    lib.SDL_RenderPresent.argtypes = [c_void_p]
    lib.SDL_RenderSetLogicalSize.argtypes = [c_void_p, c_int, c_int]
    lib.SDL_RenderSetIntegerScale.argtypes = [c_void_p, c_int]
    lib.SDL_PollEvent.argtypes = [POINTER(_SDL_Event)]
    lib.SDL_PollEvent.restype = c_int
    lib.SDL_GetDesktopDisplayMode.argtypes = [c_int, POINTER(_SDL_DisplayMode)]
    lib.SDL_GetDesktopDisplayMode.restype = c_int
    lib.SDL_SetWindowTitle.argtypes = [c_void_p, c_char_p]


class SdlView:
    """One resizable window. ``present(rgb)`` uploads a frame and vsyncs."""

    def __init__(
        self,
        lib,
        window,
        renderer,
        vsync: bool,
        *,
        screen: str = "both",
    ) -> None:
        self._lib = lib
        self._window = window
        self._renderer = renderer
        self._tex = None
        self._tex_size = (0, 0)
        self.vsync = vsync
        self.screen = screen
        self.closed = False
        self.buttons_down: set[str] = set()
        self.pressed: list[str] = []  # edge-triggered this pump (incl. QUIT as "QUIT")

    @classmethod
    def open(
        cls,
        title: str = "pmd",
        *,
        vsync: bool = True,
        size: tuple[int, int] | None = None,
        screen: str = "both",
    ) -> "SdlView | None":
        """Create a window, or None if there is no display / no libSDL2.

        ``screen``: ``both`` (stacked DS), ``top``, or ``bottom`` (dungeon view).
        """
        if screen not in ("both", "top", "bottom"):
            screen = "both"
        try:
            lib = _load_sdl()
        except OSError as e:
            print(f"[sdl] {e}", file=sys.stderr)
            return None
        _bind(lib)
        if lib.SDL_Init(_SDL_INIT_VIDEO) != 0:
            err = lib.SDL_GetError() or b"SDL_Init failed"
            print(f"[sdl] {err.decode(errors='replace')}", file=sys.stderr)
            return None
        lib.SDL_SetHint(_SDL_HINT_RENDER_SCALE_QUALITY, b"0")  # nearest
        if size is not None:
            w, h = int(size[0]), int(size[1])
        else:
            base_w = 256
            base_h = 384 if screen == "both" else 192
            w, h = base_w * 3, base_h * 3
            mode = _SDL_DisplayMode()
            if lib.SDL_GetDesktopDisplayMode(0, byref(mode)) == 0 and mode.w > 0:
                scale = max(1, min(mode.w // base_w, mode.h // base_h, 8))
                w, h = base_w * scale, base_h * scale
        flags = _SDL_WINDOW_RESIZABLE | _SDL_WINDOW_ALLOW_HIGHDPI
        window = lib.SDL_CreateWindow(
            title.encode(),
            _SDL_WINDOWPOS_CENTERED,
            _SDL_WINDOWPOS_CENTERED,
            w,
            h,
            flags,
        )
        if not window:
            err = lib.SDL_GetError() or b"CreateWindow failed"
            print(f"[sdl] {err.decode(errors='replace')}", file=sys.stderr)
            lib.SDL_Quit()
            return None
        rflags = _SDL_RENDERER_ACCELERATED
        if vsync:
            rflags |= _SDL_RENDERER_PRESENTVSYNC
        renderer = lib.SDL_CreateRenderer(window, -1, rflags)
        if not renderer and vsync:
            renderer = lib.SDL_CreateRenderer(
                window, -1, _SDL_RENDERER_ACCELERATED,
            )
            vsync = False
            print("[sdl] vsync unavailable — software 1x pace still applies", file=sys.stderr)
        if not renderer:
            err = lib.SDL_GetError() or b"CreateRenderer failed"
            print(f"[sdl] {err.decode(errors='replace')}", file=sys.stderr)
            lib.SDL_DestroyWindow(window)
            lib.SDL_Quit()
            return None
        print(
            f"[sdl] window {w}x{h} vsync={int(vsync)} screen={screen} title={title!r} "
            f"(libSDL2, nearest integer scale)",
            file=sys.stderr,
        )
        return cls(lib, window, renderer, vsync, screen=screen)

    def present(self, rgb: np.ndarray) -> bool:
        """Blit ``(H, W, 3)`` uint8 RGB. False if the window was closed."""
        if self.closed:
            return False
        self.pump()
        if self.closed:
            return False
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        lib = self._lib
        if self._tex is None or self._tex_size != (w, h):
            if self._tex:
                lib.SDL_DestroyTexture(self._tex)
            self._tex = lib.SDL_CreateTexture(
                self._renderer,
                _SDL_PIXELFORMAT_RGB24,
                _SDL_TEXTUREACCESS_STREAMING,
                w,
                h,
            )
            if not self._tex:
                print("[sdl] CreateTexture failed", file=sys.stderr)
                return False
            self._tex_size = (w, h)
            lib.SDL_RenderSetLogicalSize(self._renderer, w, h)
            lib.SDL_RenderSetIntegerScale(self._renderer, 1)
        pix = np.ascontiguousarray(rgb, dtype=np.uint8)
        lib.SDL_UpdateTexture(self._tex, None, pix.ctypes.data, w * 3)
        lib.SDL_RenderClear(self._renderer)
        lib.SDL_RenderCopy(self._renderer, self._tex, None, None)
        lib.SDL_RenderPresent(self._renderer)
        return True

    def present_driver(self, driver) -> bool:
        rgb = framebuffer_rgb(driver)
        if rgb is None:
            self.pump()
            return not self.closed
        rgb = crop_framebuffer(rgb, self.screen)
        return self.present(rgb)

    def pump(self) -> None:
        if self.closed:
            return
        self.pressed.clear()
        ev = _SDL_Event()
        lib = self._lib
        while lib.SDL_PollEvent(byref(ev)):
            if ev.type == _SDL_QUIT:
                self.closed = True
                self.pressed.append("QUIT")
                return
            if ev.type in (_SDL_KEYDOWN, _SDL_KEYUP):
                # SDL_KeyboardEvent: type, timestamp, windowID, state, repeat, pad, pad, scancode
                scancode = int.from_bytes(bytes(ev.data[12:16]), "little")
                btn = _SCAN_TO_BTN.get(scancode)
                if ev.type == _SDL_KEYDOWN:
                    if scancode == _SDL_SCANCODE_ESCAPE or scancode == _SDL_SCANCODE_Q:
                        self.closed = True
                        self.pressed.append("QUIT")
                        return
                    if btn:
                        self.buttons_down.add(btn)
                        self.pressed.append(btn)
                elif btn:
                    self.buttons_down.discard(btn)

    def set_title(self, title: str) -> None:
        if not self.closed:
            self._lib.SDL_SetWindowTitle(self._window, title.encode())

    def close(self) -> None:
        if self.closed and self._window is None:
            return
        lib = self._lib
        if self._tex:
            lib.SDL_DestroyTexture(self._tex)
            self._tex = None
        if self._renderer:
            lib.SDL_DestroyRenderer(self._renderer)
            self._renderer = None
        if self._window:
            lib.SDL_DestroyWindow(self._window)
            self._window = None
        lib.SDL_Quit()
        self.closed = True
