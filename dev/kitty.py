"""Minimal kitty graphics protocol implementation (pure Python, no deps).

Implements just enough of https://sw.kovidgoyal.net/kitty/graphics-protocol.html
for live video: support query, chunked PNG transmit+display (a=T, f=100), and
deleting all images (a=d) between frames to avoid placement pile-up.
"""

from __future__ import annotations

import base64
import os
import re
import select
import sys
import time

_ESC = "\x1b"
_G_START = f"{_ESC}_G"
_G_END = f"{_ESC}\\"

# kitty requires each chunk's payload to be <= 4096 bytes (base64 text).
_CHUNK = 4096


def _write(text: str) -> None:
    os.write(sys.stdout.fileno(), text.encode())


def supports_kitty(timeout: float = 0.6) -> bool:
    """Probe the terminal for graphics protocol support via the a=q query.

    The terminal replies with ``<ESC>_Gi=31;OK<ESC>\\`` when supported.
    The pty must be in raw mode while probing: in canonical mode the reply
    (which has no newline) never makes the fd readable, so the probe would
    always time out. We restore the terminal state afterwards.
    """
    import termios
    import tty

    fd = sys.stdin.fileno()
    try:
        old = termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):
        return False
    tty.setraw(fd)
    try:
        probe = f"{_ESC}_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA{_G_END}{_ESC}[c"
        _write(probe)
        buf = b""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                try:
                    data = os.read(fd, 4096)
                except (OSError, ValueError):
                    break
                if not data:
                    break
                buf += data
                if b"\x1b\\" in buf:  # full graphics response frame received
                    break
        return b"Gi=31;OK" in buf
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except (termios.error, OSError, ValueError):
            pass


def _b64_chunks(data: bytes) -> list[str]:
    enc = base64.b64encode(data)
    return [enc[i : i + _CHUNK].decode() for i in range(0, len(enc), _CHUNK)] or [""]


def png_escape(png: bytes, image_id: int | None = None) -> str:
    """Return the full escape text that transmits+displays a PNG (no write).

    The caller composes this into a single write() alongside other escapes so
    the terminal can never repaint between the pieces of one frame.
    """
    id_part = f",i={image_id}" if image_id is not None else ""
    parts: list[str] = []
    first = True
    for chunk in _b64_chunks(png):
        if first:
            parts.append(f"{_G_START}a=T{id_part},f=100,m=1;{chunk}{_G_END}")
            first = False
        else:
            parts.append(f"{_G_START}m=1;{chunk}{_G_END}")
    parts.append(f"{_G_START}m=0;{_G_END}")
    return "".join(parts)


def delete_escape(image_id: int | None = None) -> str:
    """Escape text to delete an image (by id), composed into a larger write."""
    id_part = f",i={image_id}" if image_id is not None else ""
    return f"{_G_START}a=d{id_part}{_G_END}"


def transmit_png(png: bytes, image_id: int | None = None) -> None:
    """Transmit a PNG and display it at the current cursor position."""
    _write(png_escape(png, image_id))


def delete_id(image_id: int) -> None:
    """Delete every image bearing the given image_id."""
    _write(delete_escape(image_id))


def clear_all() -> None:
    """Delete every image currently displayed (previous frame)."""
    _write(delete_escape())


def hide_cursor() -> None:
    _write("\x1b[?25l")


def show_cursor() -> None:
    _write("\x1b[?25h")


def home() -> None:
    _write("\x1b[H")


def term_pixel_size(timeout: float = 1.0) -> tuple[int, int] | None:
    """Query the terminal for its text-area pixel size (XTerm CSI 14t), with
    cell-size fallback (CSI 16t): returns (width_px, height_px) or None.

    The terminal replies ``<ESC>[4;<h>;<w>t`` (text-area pixels) and/or
    ``<ESC>[6;<h>;<w>t`` (cell size). When only the cell size is reported we
    multiply it by ``os.get_terminal_size()``. Returns None when the query
    fails or times out (callers fall back to an estimate).

    Like :func:`supports_kitty`, the pty must be in raw mode while probing;
    the replies carry no newline so canonical mode would swallow them.
    """
    import termios
    import tty

    fd = sys.stdin.fileno()
    try:
        old = termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):
        return None
    tty.setraw(fd)
    try:
        _write(f"{_ESC}[14t{_ESC}[16t")
        buf = b""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                try:
                    data = os.read(fd, 4096)
                except (OSError, ValueError):
                    break
                if not data:
                    break
                buf += data
                if b"\x1b[4;" in buf and b"\x1b[6;" in buf:
                    break  # both replies arrived
        m14 = re.search(rb"\x1b\[4;(\d+);(\d+)t", buf)
        if m14:
            h, w = int(m14.group(1)), int(m14.group(2))
            if w > 0 and h > 0:
                return w, h
        m16 = re.search(rb"\x1b\[6;(\d+);(\d+)t", buf)
        if m16:
            ch, cw = int(m16.group(1)), int(m16.group(2))
            if cw > 0 and ch > 0:
                try:
                    cols, rows = os.get_terminal_size()
                except (OSError, ValueError):
                    cols, rows = 80, 24
                return cols * cw, rows * ch
        return None
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except (termios.error, OSError, ValueError):
            pass
