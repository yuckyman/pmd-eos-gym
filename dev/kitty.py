"""Minimal kitty graphics protocol implementation (pure Python, no deps).

Implements enough of https://sw.kovidgoyal.net/kitty/graphics-protocol.html
for live video: support query, RGB (f=24) and PNG (f=100) transmit+display,
and deleting images (a=d) between frames.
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


def _chunked_escape(head: str, data: bytes) -> str:
    """Kitty graphics: last chunk has m=0 *and* leftover payload (never empty m=0)."""
    chunks = _b64_chunks(data)
    parts: list[str] = []
    last = len(chunks) - 1
    for i, chunk in enumerate(chunks):
        more = i < last
        if i == 0:
            m = ",m=1" if more else ""
            parts.append(f"{_G_START}{head}{m};{chunk}{_G_END}")
        else:
            parts.append(f"{_G_START}m={1 if more else 0};{chunk}{_G_END}")
    return "".join(parts)


def png_escape(
    png: bytes,
    image_id: int | None = None,
    placement_id: int | None = None,
    columns: int | None = None,
    rows: int | None = None,
    cursor_override: bool = True,
    quiet: bool = True,
) -> str:
    """Return the full escape text that transmits+displays a PNG (no write).

    The caller composes this into a single write() alongside other escapes so
    the terminal can never repaint between the pieces of one frame.

    C=1 (cursor_override): do NOT move the cursor after displaying the image.
    Without it the terminal advances the cursor past the image and scrolls,
    carrying the placement off-screen — the frame vanishes right after it
    paints (ghostty: display() -> cursor_movement.after -> terminal.index()).

    q=2 (quiet=errors only): kitty's quietness key is inverted from intuition.
    q=0 = *always* ack (that's the default — we used this by mistake and
    Ghostty injected ``Gi=1;OK`` every frame; with echo on those lines
    scroll the placement off-screen). q=1 = never ack. q=2 = ack on error
    only. Streaming must use 1 or 2.

    Re-transmitting the SAME image_id replaces the image data and its
    placement in place — the flicker-free streaming pattern (ghostty keeps
    repeated redraws bounded at one placement, verified in their tests).
    """
    opts = ["a=T"]
    if image_id is not None:
        opts.append(f"i={image_id}")
    if placement_id is not None:
        opts.append(f"p={placement_id}")
    if columns is not None and rows is not None:
        opts.append(f"c={columns},r={rows}")
    if cursor_override:
        opts.append("C=1")
    if quiet:
        opts.append("q=2")
    opts.append("f=100")
    head = ",".join(opts)
    return _chunked_escape(head, png)


def rgb_escape(
    rgb: bytes,
    width: int,
    height: int,
    image_id: int | None = None,
    placement_id: int | None = None,
    columns: int | None = None,
    rows: int | None = None,
    cursor_override: bool = True,
    quiet: bool = True,
) -> str:
    """Return escape text for raw 24-bit RGB transmit+display (f=24)."""
    opts = ["a=T", "f=24", f"s={width}", f"v={height}"]
    if image_id is not None:
        opts.append(f"i={image_id}")
    if placement_id is not None:
        opts.append(f"p={placement_id}")
    if columns is not None and rows is not None:
        opts.append(f"c={columns},r={rows}")
    if cursor_override:
        opts.append("C=1")
    if quiet:
        opts.append("q=2")
    head = ",".join(opts)
    return _chunked_escape(head, rgb)


def transmit_rgb(
    rgb: bytes,
    width: int,
    height: int,
    image_id: int | None = None,
    placement_id: int | None = None,
    columns: int | None = None,
    rows: int | None = None,
    cursor_override: bool = True,
    quiet: bool = True,
) -> None:
    """Transmit raw RGB bytes and display at the current cursor position."""
    _write(
        rgb_escape(
            rgb, width, height, image_id, placement_id, columns, rows,
            cursor_override, quiet,
        )
    )


def delete_escape(image_id: int | None = None) -> str:
    """Escape text to delete an image (by id), composed into a larger write."""
    id_part = f",i={image_id}" if image_id is not None else ""
    return f"{_G_START}a=d{id_part}{_G_END}"


def transmit_png(
    png: bytes,
    image_id: int | None = None,
    placement_id: int | None = None,
    columns: int | None = None,
    rows: int | None = None,
    cursor_override: bool = True,
    quiet: bool = True,
) -> None:
    """Transmit a PNG and display it at the current cursor position."""
    _write(png_escape(png, image_id, placement_id, columns, rows,
                      cursor_override, quiet))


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


def no_echo() -> bool:
    """Turn OFF terminal echo (keep canonical mode + signal handling).

    Some terminals (Ghostty) acknowledge every a=T kitty-graphics frame by
    injecting ``<ESC>_Gi=<id>;OK<ESC>\\`` into stdin. With echo on, those
    acks are echoed to the screen as visible ``^[_Gi=...;OK`` garbage. We
    never read stdin, so echo must be off for the whole rendering session
    (raw mode would also break Ctrl-C). Returns True when changed.
    """
    import termios
    try:
        fd = sys.stdin.fileno()
        a = termios.tcgetattr(fd)
        a[3] &= ~termios.ECHO  # lflag
        termios.tcsetattr(fd, termios.TCSADRAIN, a)
        return True
    except Exception:
        return False


def restore_echo() -> None:
    """Re-enable terminal echo if it was disabled by :func:`no_echo`."""
    import termios
    try:
        fd = sys.stdin.fileno()
        a = termios.tcgetattr(fd)
        a[3] |= termios.ECHO
        termios.tcsetattr(fd, termios.TCSADRAIN, a)
    except Exception:
        pass


def drain_input() -> None:
    """Discard ALL pending terminal input (non-blocking).

    Do not call this while interactive keyboard input is active — use
    :func:`drain_graphics_acks` instead so user keypresses are preserved."""
    import select
    fd = sys.stdin.fileno()
    try:
        while select.select([fd], [], [], 0)[0]:
            try:
                if not os.read(fd, 65536):
                    break
            except OSError:
                break
    except (ValueError, OSError):
        pass


# Bytes read by drain_graphics_acks that were not kitty acks — consumed by RawKeys.
_stdin_stash: bytes = b""
_GRAPHICS_ACK_RE = re.compile(rb"\x1b_Gi=\d+;OK\x1b\\")


def pop_stashed_byte() -> bytes | None:
    """Return one byte from the stdin stash (used by interactive play input)."""
    global _stdin_stash
    if not _stdin_stash:
        return None
    b = _stdin_stash[:1]
    _stdin_stash = _stdin_stash[1:]
    return b


def drain_graphics_acks() -> None:
    """Discard kitty graphics OK acks without consuming user keypresses.

    Non-ack bytes are pushed into an internal stash for :func:`pop_stashed_byte`.
    """
    global _stdin_stash
    import select
    fd = sys.stdin.fileno()
    new = b""
    try:
        while select.select([fd], [], [], 0)[0]:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            new += chunk
    except (ValueError, OSError):
        return
    if not new:
        return
    cleaned = _GRAPHICS_ACK_RE.sub(b"", new)
    if cleaned:
        _stdin_stash += cleaned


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
