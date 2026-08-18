"""Non-blocking keyboard input for unified play (raw tty, no curses)."""

from __future__ import annotations

import os
import select
import sys
import termios
import tty


class RawKeys:
    """Context manager: raw stdin for game keys; restores on exit."""

    def __init__(self) -> None:
        self._fd = sys.stdin.fileno()
        self._old: list | None = None

    def __enter__(self) -> "RawKeys":
        try:
            self._old = termios.tcgetattr(self._fd)
            tty.setraw(self._fd)
        except (termios.error, OSError, ValueError):
            self._old = None
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

    def restore(self) -> None:
        if self._old is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
            except (termios.error, OSError, ValueError):
                pass

    def activate(self) -> None:
        if self._old is not None:
            try:
                tty.setraw(self._fd)
            except (termios.error, OSError, ValueError):
                pass

    def _read_byte(self, timeout: float = 0.0) -> bytes | None:
        from kitty import pop_stashed_byte

        b = pop_stashed_byte()
        if b is not None:
            return bytes(b)
        if not select.select([self._fd], [], [], timeout)[0]:
            return None
        try:
            return os.read(self._fd, 1)
        except OSError:
            return None

    def read(self, timeout: float = 0.0) -> str | None:
        """Return a logical key name, or None if no key within timeout."""
        if self._old is None:
            return None

        b = self._read_byte(timeout)
        if not b:
            return None
        if b == b"\x1b":
            seq = b
            while True:
                nxt = self._read_byte(0.02)
                if not nxt:
                    break
                seq += nxt
                if len(seq) >= 3:
                    break
            return _decode_escape(seq)
        if b in (b"\r", b"\n"):
            return "ENTER"
        if b == b"\t":
            return "TAB"
        try:
            ch = b.decode("utf-8", errors="replace")
        except Exception:
            return None
        return ch if len(ch) == 1 else None


def _decode_escape(seq: bytes) -> str | None:
    if seq.startswith(b"\x1b[A"):
        return "UP"
    if seq.startswith(b"\x1b[B"):
        return "DOWN"
    if seq.startswith(b"\x1b[C"):
        return "RIGHT"
    if seq.startswith(b"\x1b[D"):
        return "LEFT"
    if seq in (b"\x1b", b"\x1b\x1b"):
        return "ESC"
    return None


KEY_TO_BUTTON = {
    "UP": "UP",
    "DOWN": "DOWN",
    "LEFT": "LEFT",
    "RIGHT": "RIGHT",
    "h": "LEFT",
    "j": "DOWN",
    "k": "UP",
    "l": "RIGHT",
    "z": "A",
    " ": "A",
    "x": "B",
    "c": "X",
    "v": "Y",
    "q": "L",
    "n": "L",
    "e": "R",
    "w": "R",
    "ENTER": "START",
    "TAB": "SELECT",
}
