#!/usr/bin/env python3
"""pmd_watch — consolidated emulator viewer + exploration/driving tool.

Merges watch_herdr.py, observe_env.py, watch_live.py (+) into one CLI for
simulating exploration and watching decisions live. Streams the emulation,
drives input (autonomous or scripted), and logs RAM game state + decisions.

Input modes:
  --explore N    stochastic explorer: presses a button every N frames, A-heavy in
                 dialogue, RIGHT-biased walking in control (escapes Yes/No loops)
  --script S     deterministic sequence of directions/buttons, space-separated
                 (u/d/l/r/a/b/x), held --hold frames each
  (omit both)    watch only, no input

Perf notes (measured on this machine, pane wE:p21):
  - herdr was capped at ~2fps because stream_send_frame waited a full 500ms
    read-timeout per frame for an ack that never comes (herdr acks with
    silence). With wait_ms=10 and raw RGB frames: ~73fps (NEAREST) / ~62fps
    (LANCZOS) client-side. The host-terminal repaint is the remaining cap.
  - ghostty: PNG compress_level=0, fixed image id + in-place retransmit
    (C=1, q=2) -> no flicker, no scroll-away, no per-frame OK acks. Client
    encode: ~150fps at 4x, ~72fps at 6x fullscreen scale.

Engines (--engine; default: auto):
  auto     detect the environment: herdr pane -> kitty-graphics terminal ->
           spawn a new render window (see "Auto-detection" below)
  herdr    stream frames into a herdr pane via pane.graphics.stream
  ghostty  raw kitty-graphics escape stream (ghostty/kitty/wezterm/...)
  blocks   half-block truecolor ANSI fallback (works in any terminal)
  none     no rendering (text/log only)

Auto-detection (running with no --engine flag):
  1. inside a herdr pane (herdr exports HERDR_ENV / HERDR_PANE_ID) with a
     live, graphics-capable server -> herdr, streaming into the pane you are
     running in (override with --pane);
  2. otherwise a terminal that speaks the kitty graphics protocol
     (TERM_PROGRAM=ghostty|kitty|wezterm fast-path, or an active a=q probe)
     -> ghostty, drawn in place;
  3. otherwise the terminal cannot render the emulator -> a NEW window is
     opened (macOS: Ghostty via `open -na`; Linux: the first kitty-graphics
     terminal on PATH) and the same command re-execs inside it. The child is
     marked PMD_WATCH_FS_CHILD=1 so it renders in place and never respawns,
     and re-detects inside ITS terminal. If no render-capable terminal
     exists (e.g. a headless Pi over SSH) pmd_watch falls back to the blocks
     engine in place.

Usage (host):
  python3 dev/pmd_watch.py --pane wE:p21 --state tests/scr/exp_0300.state --explore 30
  python3 dev/pmd_watch.py --pane wE:p21 --state exp_0300 --script "l l l l l d d"
  python3 dev/pmd_watch.py --engine blocks --state exp_0300 --explore 30
  python3 dev/pmd_watch.py --fullscreen --state exp_0300 --explore 20   # NEW maximized Ghostty window
  python3 dev/pmd_watch.py --fullscreen --screen bottom --state exp_0300 --explore 20  # bottom screen only
  python3 dev/pmd_watch.py --follow tests/rl/maze_run.log        # monitor an RL run
  python3 dev/pmd_watch.py --detect                             # print the resolved engine, then exit
  # (no --engine needed anywhere above: auto-detection picks the renderer)

Fullscreen:
  --fullscreen re-execs the same command inside a NEW, maximized Ghostty
  window (opened via `open -na Ghostty.app --args --maximize -e ...`), with
  the emulated screen scaled to fill the window as much as possible (aspect
  preserved). The window is sized from the terminal's reported pixel size
  (XTerm CSI 14t/16t) with a cols*8/rows*16 fallback. --screen top|bottom
  crops to one DS screen (default: both, stacked). The spawned child is
  marked with PMD_WATCH_FS_CHILD=1 so it renders in place instead of
  spawning again; the caller's terminal is left untouched.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402

CORE = HERE / "core-macos" / "melondsds_libretro.dylib"
ROM = HERE.parent / "roms" / "pmdsky.us.nds"
BASE = HERE.parent / "tests" / "scr"
KEYS = {"u": "UP", "d": "DOWN", "l": "LEFT", "r": "RIGHT",
        "a": "A", "b": "B", "x": "X", "y": "Y"}

# stochastic input distributions
DLG = ("A", "A", "A", "A", "UP", "UP", "DOWN", "B")      # dialogue: A-heavy + cursor
CTL = ("RIGHT", "RIGHT", "RIGHT", "RIGHT", "UP", "DOWN", "LEFT", "A", "A", "B")  # walk

HERRD_WAIT_MS = 10  # catch error lines without blocking; 500ms stalled frames to ~2fps

# ---------------------------------------------------------------------------
# Terminal-environment detection (--engine auto)
#
# Strategy mirrors chafa/viu/notcurses: env vars first (cheap, no side
# effects), an active a=q probe second, graceful degradation last. herdr
# exports HERDR_ENV + HERDR_PANE_ID into every pane it hosts, which is the
# authoritative "we are inside herdr" signal; TERM_PROGRAM identifies the
# emulator; the kitty graphics a=q query (kitty.supports_kitty) proves
# protocol support for anything else.
# ---------------------------------------------------------------------------

# Fast-path: emulators we trust to speak the kitty graphics protocol without
# probing. Everything else gets the active a=q query (authoritative; ~10ms
# when supported, 0.6s timeout when not) so unknown-but-capable terminals
# (konsole, warp, iTerm2, Terminal.app, foot, ...) still get raw escapes.
KITTY_TERMINALS = {"ghostty", "kitty", "wezterm"}

# Linux terminals that can render the emulator, most preferred first. The
# spawned child re-detects inside whichever one we open and falls back to the
# blocks engine if the terminal turns out not to support graphics, so picking
# any of these is always a win.
LINUX_RENDER_TERMINALS = [
    ("ghostty",   ["ghostty", "+new-window", "--title={title}",
                   "--working-directory={cwd}", "-e", "bash", "-lc", "{cmd}"]),
    ("kitty",     ["kitty", "-T", "{title}", "bash", "-lc", "{cmd}"]),
    ("wezterm",   ["wezterm", "start", "--", "bash", "-lc", "{cmd}"]),
    ("konsole",   ["konsole", "-e", "bash", "-lc", "{cmd}"]),
    ("foot",      ["foot", "bash", "-lc", "{cmd}"]),
    ("alacritty", ["alacritty", "-e", "bash", "-lc", "{cmd}"]),
]


def _in_herdr_pane() -> bool:
    """True when this process runs inside a herdr pane (herdr exports these
    env vars into every pane it hosts)."""
    return os.environ.get("HERDR_ENV") == "1" or bool(os.environ.get("HERDR_PANE_ID"))


def _herdr_usable(timeout: float = 1.5) -> bool:
    """True when the herdr server answers over its socket AND can serve the
    pane we are sitting in. pane.graphics.info needs a graphics-enabled client
    (the same call the herdr engine relies on), so this doubles as a
    capability check, not just a liveness probe."""
    try:
        from herdr_graphics import HerdrGraphics
        pane = os.environ.get("HERDR_PANE_ID")
        if not pane:
            return False
        HerdrGraphics(timeout=timeout).info(pane)
        return True
    except Exception:
        return False


def _term_program() -> str:
    return os.environ.get("TERM_PROGRAM", "").lower()


def _kitty_probe(timeout: float = 0.6) -> bool:
    """Ask the terminal (a=q) whether it speaks the kitty graphics protocol.
    Meaningless without a pty on stdin (returns False)."""
    try:
        from kitty import supports_kitty
        return supports_kitty(timeout=timeout)
    except Exception:
        return False


def detect_engine() -> tuple[str, str | None, str]:
    """Pick the renderer for the current terminal environment (--engine auto).

    Returns (engine, pane_id, reason):
      ("herdr",  <HERDR_PANE_ID>, ...)  inside herdr, server usable
      ("ghostty", None, ...)            kitty-graphics terminal: draw in place
      ("launch", None, ...)             terminal cannot render: open a new
                                         window (see _spawn_render_window)
    """
    if _in_herdr_pane() and _herdr_usable():
        return "herdr", os.environ.get("HERDR_PANE_ID"), \
            "herdr pane (HERDR_ENV + live socket)"
    if _term_program() in KITTY_TERMINALS:
        return "ghostty", None, f"TERM_PROGRAM={os.environ.get('TERM_PROGRAM')}"
    if _kitty_probe():
        return "ghostty", None, "kitty graphics a=q probe"
    return "launch", None, "no kitty-graphics terminal detected"


# ---------------------------------------------------------------------------
# ANSI helpers (lightweight; display-width aware so colored rows never wrap)
# ---------------------------------------------------------------------------

class C:
    DIM = "\033[2m"; BOLD = "\033[1m"; GREY = "\033[90m"
    RED = "\033[31m"; GREEN = "\033[32m"; YELLOW = "\033[33m"
    CYAN = "\033[36m"; MAG = "\033[35m"; RST = "\033[0m"

    @staticmethod
    def p(s, code):
        return f"{code}{s}{C.RST}" if code else str(s)


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _disp_w(s: str) -> int:
    """Visible display width of a (possibly ANSI-colored) string."""
    return len(_ANSI_RE.sub("", s))


def _pad(s: str, w: int) -> str:
    """Pad (or ANSI-width-truncate) a colored string to exactly w columns."""
    plain = _ANSI_RE.sub("", s)
    if len(plain) >= w:
        # walk chars, drop ANSI codes, cut at display width
        out = []
        n = 0
        for m in re.finditer(r"(\x1b\[[0-9;?]*[ -/]*[@-~])|(.)", s):
            if m.group(1):
                out.append(m.group(1))
            else:
                if n >= w:
                    break
                out.append(m.group(2)); n += 1
        return "".join(out)
    return s + " " * (w - len(plain))


def _kv(k: str, v, color=C.BOLD) -> str:
    return f"{C.p(k, C.GREY)} {C.p(str(v), color)}"


def _parse_kv(line: str) -> list[tuple[str, str]]:
    """Pull k=v tokens out of a log line (e.g. 'epoch=12 episode=3 avg_reward=88')."""
    return [(m.group(1), m.group(2))
            for m in re.finditer(r"([A-Za-z_][\w]*)=([-\d.]+)", line)]


class Box:
    """A tidy bordered text box (inbox-agent style), width-safe for ANSI."""

    def __init__(self, title: str, width: int):
        self.width = max(width, 12)
        inner = self.width - 2
        tl = _disp_w(title)
        dashes = max(inner - 2 - tl, 1)  # "┌─ " + title + "─"*dashes + "┐"
        self.top = C.p("┌─ " + title + "─" * dashes + "┐", C.GREY)
        self.mid = C.p("├" + "─" * inner + "┤", C.GREY)
        self.bot = C.p("└" + "─" * inner + "┘", C.GREY)

    def row(self, content: str = "") -> str:
        return C.p("│", C.GREY) + _pad(content, self.width - 2) + C.p("│", C.GREY)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class Renderer:
    """Streams frames via the chosen engine. No-op if img is None.

    margin_cols reserves the left N columns of the pane for the text-log panel;
    the image is placed to the RIGHT of them so the overlay never blocks text.
    """

    def __init__(self, engine: str, pane: str | None = None,
                 margin_cols: int | None = None, halign: str = "right",
                 fullscreen: bool = False, fmt: str = "rgb",
                 resize: str = "nearest", clear_pane: bool = True,
                 stream: bool = True, screen: str = "both"):
        """stream=False: passive mode (--follow / --view-only) — draw the text
        panel or clear the screen but do NOT open a pane.graphics.stream, so
        pmd_watch can sit in the SAME pane as an RL run's own frame renderer
        without a stream_conflict.

        screen: which DS screen(s) to render — "both" (stacked, default),
        "top", or "bottom" (crop the emulator framebuffer before rendering).
        In ghostty fullscreen mode the fill target is the terminal's real
        pixel size (queried once; falls back to cols*8 x rows*16)."""
        self.engine = engine
        self._halign = halign
        self._fullscreen = fullscreen
        self._screen = screen
        self._fmt = fmt
        self._resize = Image.LANCZOS if resize == "lanczos" else Image.NEAREST
        self._pane_id = pane
        self._stream = stream
        self._g = None
        self._sock = None
        self._seq = 0
        self._rect = None
        self._cw = self._ch = 16
        self._margin_cols = 0
        self._margin_right = 0
        self._gid = 0  # kitty image id counter (draw-then-delete = no flicker)
        # ghostty fullscreen: terminal pixel size (None -> cols*8 x rows*16 est.)
        self._term_px: tuple[int, int] | None = None
        # fps accounting
        self._nframes = 0
        self._total_frames = 0
        self._fps_t0 = time.time()
        self._t0 = time.time()
        self.fps_now = 0.0

        if engine == "ghostty":
            from kitty import clear_all, hide_cursor, term_pixel_size
            # Do NOT disable ECHO (Ghostty paints a lock for Secure Keyboard
            # Entry). Do NOT use q=0 — that means *always ack*. q=2 = errors
            # only so Gi=1;OK never hits the tty. Drain leftovers anyway.
            hide_cursor()
            clear_all()
            self._wipe_stdout()
            if fullscreen:
                try:
                    self._term_px = term_pixel_size()
                except Exception:
                    self._term_px = None
            if margin_cols is None:
                try:
                    width = os.get_terminal_size().columns
                except Exception:
                    width = 80
                margin_cols = max(int(width * 0.45) + 8, 28)
            self._margin_cols = max(int(margin_cols), 0)
            self._margin_right = 0
        if engine == "herdr":
            from herdr_graphics import HerdrGraphics
            if not pane:
                raise ValueError("--pane is required for the herdr engine "
                                 "(or let --engine auto fill it in)")
            self._g = HerdrGraphics()
            try:
                info = self._g.info(pane)
                self._cw, self._ch = info["cell_width_px"], info["cell_height_px"]
                self._rect = self._g.pane_rect(pane)
                # wipe the pane's terminal text the moment we launch
                if clear_pane:
                    self._herdr_clear_pane(pane)
                if self._stream:
                    self._sock = self._g.stream_open(pane)
                text_cols = max(int(self._rect.get("width", 40) * 0.45) + 8, 28)
                self._margin_cols = max(int(margin_cols) if margin_cols is not None else text_cols, 0)
                # right safety margin (~10% of pane width: 5% clip safety + 5%
                # inset so the image sits clear of the pane edge, proportionate
                # to the pane size)
                self._margin_right = max(int(self._rect.get("width", 40) * 0.10), 2)
            except Exception as e:
                print(f"[pmd_watch] herdr stream failed ({e}); disabling rendering "
                      f"(try --engine auto or --engine ghostty/blocks)", file=sys.stderr)
                self._g = None

    # -- launch ---------------------------------------------------------

    @staticmethod
    def _wipe_stdout() -> None:
        """Clear the current terminal screen + home the cursor."""
        os.write(sys.stdout.fileno(), b"\x1b[2J\x1b[H")

    @staticmethod
    def _herdr_clear_pane(pane: str) -> None:
        """Best-effort screen wipe of the target herdr pane (runs `clear`)."""
        try:
            subprocess.run(["herdr", "pane", "run", pane, "clear"],
                           capture_output=True, timeout=5)
        except Exception:
            pass

    def clear(self) -> None:
        """Screen wipe the moment the stream starts."""
        if self.engine == "ghostty":
            from kitty import clear_all, hide_cursor
            hide_cursor()
            clear_all()
            self._wipe_stdout()
        elif self.engine == "herdr" and self._g is not None:
            self._herdr_clear_pane(self._pane_id)
            try:
                self._g.clear(self._pane_id)  # drop the previous image layer
            except Exception:
                pass
        elif self.engine == "blocks":
            self._wipe_stdout()

    # -- fps ------------------------------------------------------------

    def _tick(self) -> None:
        self._nframes += 1
        self._total_frames += 1
        now = time.time()
        dt = now - self._fps_t0
        if dt >= 1.0:
            self.fps_now = self._nframes / dt
            self._nframes = 0
            self._fps_t0 = now

    # -- per-frame --------------------------------------------------------

    def frame(self, pil: Image.Image | None) -> None:
        if pil is None or self.engine == "none":
            return
        if self._screen in ("top", "bottom"):
            w, h = pil.size
            pil = (pil.crop((0, 0, w, h // 2)) if self._screen == "top"
                   else pil.crop((0, h // 2, w, h)))
        if self.engine == "ghostty":
            try:
                self._ghostty(pil)
            except Exception as e:
                if not getattr(self, "_ghostty_logged_err", False):
                    print(f"[pmd_watch] ghostty frame err: {e!r}", file=sys.stderr)
                    self._ghostty_logged_err = True
        elif self.engine == "blocks":
            self._blocks(pil)
        elif self.engine == "herdr" and self._g is not None:
            self._herdr(pil)
        self._tick()

    def _ghostty(self, pil):
        # Ghostty drops direct RGB over ~10MB; filling a retina maximized
        # window at 1:1 pixels blows that. Also: never print to this tty —
        # stdout is the kitty stream, stderr is the same pty unless detached.
        import numpy as np
        from kitty import drain_graphics_acks, transmit_rgb

        MAX_RGB = 8 * 1024 * 1024
        MAX_SCALE = 4.0
        try:
            cols, rows = os.get_terminal_size()
        except Exception:
            cols, rows = 80, 24
        if self._fullscreen:
            if self._term_px:
                max_w, max_h = self._term_px
            else:
                max_w, max_h = cols * 8, rows * 16 - 1
            scale = min(max_w / pil.width, max_h / pil.height)
        else:
            avail = max(cols - self._margin_cols, 1)
            max_w, max_h = avail * 8, (rows - 1) * 16
            scale = min(max_w / pil.width, max_h / pil.height)
        scale = min(scale, MAX_SCALE)
        iscale = max(int(scale), 1)
        if iscale * pil.width <= max_w and iscale * pil.height <= max_h:
            scale = float(iscale)
        w = max(int(pil.width * scale), 1)
        h = max(int(pil.height * scale), 1)
        if w * h * 3 > MAX_RGB:
            s = math.sqrt(MAX_RGB / 3.0 / (pil.width * pil.height))
            scale = min(scale, s)
            w = max(int(pil.width * scale), 1)
            h = max(int(pil.height * scale), 1)
        # Layout size fills the window; transmit stays small so 1x emu
        # pacing isn't eaten by a 4.7MB kitty write every frame. Ghostty
        # scales the pixels via c/r. 2x nearest keeps the pixel grid.
        TX_SCALE = 2
        tx = min(TX_SCALE, max(int(round(scale)), 1))
        tw, th = pil.width * tx, pil.height * tx
        disp = pil.resize((tw, th), self._resize)
        gc = gr = None
        if self._fullscreen:
            cw, ch = max_w / max(cols, 1), max_h / max(rows, 1)
            gc = max(math.ceil(w / cw), 1)
            gr = max(math.ceil(h / ch), 1)
            col0 = 1 + max((cols - gc) // 2, 0)
            row0 = 1 + max((rows - gr) // 2, 0)
            os.write(sys.stdout.fileno(), f"\x1b[{row0};{col0}H".encode())
        else:
            os.write(sys.stdout.fileno(), f"\x1b[1;{self._margin_cols + 1}H".encode())
        rgb = np.ascontiguousarray(np.asarray(disp.convert("RGB"), dtype=np.uint8)).tobytes()
        expect = disp.width * disp.height * 3
        if len(rgb) != expect:
            print(
                f"[pmd_watch] rgb size {len(rgb)} != {expect} "
                f"({disp.width}x{disp.height})",
                file=sys.stderr,
            )
            return
        if self._seq == 0:
            print(
                f"[pmd_watch] first rgb frame {disp.width}x{disp.height} "
                f"bytes={len(rgb)} display={w}x{h} cells={gc}x{gr} "
                f"term_px={self._term_px} term={cols}x{rows}",
                file=sys.stderr,
            )
        transmit_rgb(
            rgb, disp.width, disp.height, image_id=1,
            columns=gc, rows=gr,
        )
        drain_graphics_acks()
        self._seq += 1

    def _herdr(self, pil):
        try:
            from herdr_graphics import fit_placement, fit_size
            # size to the AVAILABLE region (pane minus text margin and right
            # inset) so fit_placement places it with NO clipping (an image
            # sized for the full pane and placed into a smaller box is clipped
            # by herdr -> zoomed crop). fit_size mirrors fit_placement's grid.
            if self._fullscreen:
                w, h = fit_size(self._rect, self._cw, self._ch, pil.width, pil.height)
            else:
                w, h = fit_size(self._rect, self._cw, self._ch, pil.width, pil.height,
                                margin_cols_left=self._margin_cols,
                                margin_cols_right=self._margin_right)
            disp = pil.resize((w, h), self._resize)
            if self._fmt == "rgb":
                data = np.asarray(disp).tobytes()  # no PNG encode: fast
            else:
                buf = io.BytesIO(); disp.save(buf, format="PNG", compress_level=0)
                data = buf.getvalue()
            if self._fullscreen:
                # image-only: no margin, centered (fills the pane)
                placement = fit_placement(self._rect, self._cw, self._ch,
                                          disp.width, disp.height, halign="center")
            else:
                placement = fit_placement(self._rect, self._cw, self._ch, disp.width, disp.height,
                                          margin_cols_left=self._margin_cols,
                                          margin_cols_right=self._margin_right, halign=self._halign)
            self._seq += 1
            self._g.stream_send_frame(self._sock, self._fmt, disp.width, disp.height,
                                      data, placement=placement,
                                      sequence=self._seq, revision=self._seq,
                                      wait_ms=HERRD_WAIT_MS)
        except Exception as e:
            print(f"[pmd_watch] frame err: {e}", file=sys.stderr)

    def _blocks(self, pil):
        a = np.asarray(pil.convert("RGB")).astype(np.uint8)
        h, w = a.shape[:2]
        try:
            cols, rows = os.get_terminal_size().columns, os.get_terminal_size().lines
        except OSError:
            cols, rows = 80, 24
        cw, ch = max(min(cols - 1, w), 16), max(min((rows - 2) * 2, h), 8)
        sy, sx = h / ch, w / cw
        out = []
        for y in range(0, ch, 2):
            cells = []
            for x in range(cw):
                r1, g1, b1 = a[int(y * sy)][int(x * sx)]
                r2, g2, b2 = a[min(int((y + 1) * sy), h - 1)][int(x * sx)]
                cells.append(f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀")
            out.append("".join(cells))
        sys.stdout.write("\x1b[H" + "\n".join(out) + "\x1b[0m")
        sys.stdout.flush()

    # -- text panel --------------------------------------------------------

    def text_panel(self, lines: list[str]) -> None:
        """Draw a bordered status box + the log tail. herdr/ghostty: left
        margin columns; blocks: bottom status rows. Disabled in fullscreen."""
        if not lines or self._fullscreen:
            return
        if self.engine == "blocks":
            self._blocks_panel(lines)
            return
        if self.engine not in ("ghostty", "herdr"):
            return
        try:
            rows = os.get_terminal_size().lines if self.engine == "ghostty" \
                else max(int(self._rect.get("height", 20)), 3)
        except Exception:
            rows = 24
        cols = self._margin_cols
        if cols <= 0:
            return
        shown = lines[-(rows - 1):]
        # write the box lines, then clear any rows below the box so stale
        # panel content never lingers
        out = []
        for i in range(1, rows):
            out.append(f"\x1b[{i};1H\x1b[K")
            if i - 1 < len(shown):
                out.append(shown[i - 1])
        sys.stdout.write("".join(out) + "\x1b[0m")
        sys.stdout.flush()

    def _blocks_panel(self, lines) -> None:
        try:
            cols, rows = os.get_terminal_size()
        except Exception:
            cols, rows = 80, 24
        status = lines[-1] if lines else ""
        s = _pad(_ANSI_RE.sub("", status)[:cols - 1], cols - 1)
        sys.stdout.write(f"\x1b[{rows};1H\x1b[K{s}\x1b[0m")
        sys.stdout.flush()

    # -- status box ---------------------------------------------------------

    def status_box(self, title: str, metrics: list[tuple[str, str]],
                   tail: list[str], width: int, height: int) -> list[str]:
        """Build a bordered status box (metrics rows + log tail) as panel lines.

        Returns a list of ANSI-colored lines, ready for text_panel. width and
        height are the panel box's cell size.
        """
        box = Box(title, width)
        out = [box.top]
        for k, v in metrics:
            out.append(box.row(_kv(k, v)))
        if tail:
            out.append(box.mid)
            for ln in tail[-(max(height - len(out) - 1, 0)):]:
                out.append(box.row(C.p(ln, C.DIM)))
        out.append(box.bot)
        return out

    def close(self):
        if self.engine == "ghostty":
            try:
                from kitty import clear_all, restore_echo, show_cursor
                clear_all()
                show_cursor()
                restore_echo()
            except Exception:
                pass
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        wall = max(time.time() - self._t0, 1e-6)
        print(f"[pmd_watch] render fps={self.fps_now:.1f} (avg {self._total_frames / wall:.1f} over {wall:.1f}s, {self._total_frames} frames)", file=sys.stderr)


def detect_dialogue(img) -> bool:
    if img is None:
        return False
    band = np.asarray(img.convert("RGB")).astype(int)[300:, :, :]
    return (band.mean(axis=2) < 70).mean() > 0.30 and (band.mean(axis=2) > 180).mean() > 0.01


_STOP = False


def _sigterm(signum, frame):
    """SIGTERM (pkill) sets a flag; the drive loop turns it into a clean
    KeyboardInterrupt once it is back in Python (raising directly from the
    handler is swallowed when the core is inside a ctypes callback)."""
    global _STOP
    _STOP = True


def _open_terminal(cmd: str, title: str, cwd: str,
                   maximize: bool) -> tuple[str, list[str]] | None:
    """Return (label, argv) that opens a terminal window running `cmd`, or
    None when no suitable terminal emulator is installed.

    macOS: `open -na <app> --args ...` (launching the ghostty CLI from a
    terminal is actions-only on macOS; open -na is the supported path).
    Linux: the first kitty-graphics terminal found on PATH (the child
    re-detects inside it and drops to blocks if it cannot render)."""
    if sys.platform == "darwin":
        if os.path.isdir("/Applications/Ghostty.app"):
            argv = ["open", "-na", "Ghostty.app", "--args"]
            if maximize:
                argv.append("--maximize")
            argv += [f"--title={title}", f"--working-directory={cwd}",
                     "-e", "bash", "-lc", cmd]
            return "Ghostty", argv
        if os.path.isdir("/Applications/kitty.app"):
            return "kitty", ["open", "-na", "kitty.app", "--args",
                              f"--title={title}", "bash", "-lc", cmd]
        if os.path.isdir("/Applications/Terminal.app"):
            # Apple Terminal: do script runs the string in a shell; the child
            # re-detects inside it regardless.
            esc = cmd.replace("\\", "\\\\").replace('"', '\\"')
            return "Terminal.app", ["osascript", "-e",
                                    f'tell application "Terminal" to do script "{esc}"']
        return None
    for name, tmpl in LINUX_RENDER_TERMINALS:
        if shutil.which(name):
            argv = [t.format(title=title, cwd=cwd, cmd=cmd) for t in tmpl]
            if maximize and name == "kitty":
                argv.insert(1, "--start-as=maximized")
            return name, argv
    return None


def _spawn_render_window(args, maximize: bool, reason: str = "") -> bool | None:
    """Re-exec the current command in a NEW terminal window that can render the
    emulator frames (the current terminal cannot).

    macOS: Ghostty via `open -na Ghostty.app --args ... -e bash -lc <cmd>`
    (the ghostty CLI is actions-only on macOS, so `open -na` is the supported
    launcher; --maximize only when asked). Linux: the first kitty-graphics
    terminal on PATH (ghostty +new-window / kitty / wezterm / konsole / foot /
    alacritty). The spawned child runs the same pmd_watch command with
    PMD_WATCH_FS_CHILD=1 so it renders in place and never respawns. --engine
    is dropped when it was auto so the child re-detects inside ITS terminal
    (which may differ from ours); explicit engines are kept. This caller's
    terminal is left untouched (no screen clear, no renderer).

    Returns True when a window was launched (caller should exit); False when
    nothing was launched and the caller should render in place (no launcher
    found, or follow/view-only); None when the caller should abort — the
    emulator lock is held, so a window would open and instantly die with
    "another emulator process is running" (ghostty renders that as a scary
    "failed to launch" toast; better to say it in the caller's own terminal).
    """
    if os.environ.get("PMD_WATCH_FS_CHILD") == "1":
        return False  # we ARE the spawned child: render in place
    if args.follow or args.view_only:
        return False  # text-only / external streamer: nothing to show here
    # Passive followers (--follow) may spawn even if the emulator lock is held.
    skip_lock = False
    if not skip_lock:
        try:
            from rl.lock import LockHeld, agent_lock
            with agent_lock():
                pass  # acquire + release: is the emulator free right now?
        except LockHeld as e:
            print(f"[pmd_watch] {e}", file=sys.stderr)
            print("[pmd_watch] not opening a render window while the emulator is "
                  "busy — tail the run with `pmd_watch --follow` instead", file=sys.stderr)
            return None
    root = str(HERE.parent)
    argv = []
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--engine":
            try:
                nxt = next(it)
            except StopIteration:
                break
            if nxt != "auto":
                argv += ["--engine", nxt]  # explicit choice survives
            continue
        argv.append(a)
    inner = shlex.join([sys.executable, str(HERE / "pmd_watch.py")] + argv)
    cmd = f"cd {shlex.quote(root)} && PMD_WATCH_FS_CHILD=1 {inner}"
    opener = _open_terminal(cmd, "pmd-watch", root, maximize)
    if opener is None:
        print("[pmd_watch] no render-capable terminal to launch; "
              "falling back to in-place blocks rendering", file=sys.stderr)
        return False
    label, launch_argv = opener
    why = f" ({reason})" if reason else ""
    print(f"[pmd_watch] launching {label} render window{why}: "
          f"{shlex.join(launch_argv)}", flush=True)
    try:
        subprocess.Popen(launch_argv)
    except OSError as e:
        print(f"[pmd_watch] failed to launch {label}: {e}", file=sys.stderr)
        return False
    return True


def main() -> int:
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["auto", "herdr", "blocks", "ghostty", "none"],
                    default="auto",
                    help="renderer: auto = detect from the terminal environment "
                         "(default), herdr = herdr pane stream, ghostty = raw "
                         "kitty-graphics escapes, blocks = half-block ANSI "
                         "fallback, none = text only")
    ap.add_argument("--detect", action="store_true",
                    help="resolve the engine for this terminal, print the "
                         "result, and exit (no emulator, no rendering)")
    ap.add_argument("--pane", default=None,
                    help="herdr pane id to stream into (auto-detection uses the "
                         "pane you are running in)")
    ap.add_argument("--state", default="exp_0300.state", help="savestate in tests/scr/ (or a path)")
    ap.add_argument("--explore", type=int, default=0, metavar="N", help="press a button every N frames")
    ap.add_argument("--script", default=None, help="deterministic sequence, space-separated (u/d/l/r/a/b/x/y)")
    ap.add_argument("--hold", type=int, default=16)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log", default="tests/rl/pmd_watch.log")
    ap.add_argument("--columns", type=int, default=None,
                    help="reserve this many left columns for the text-log panel "
                         "(default: ~45% of the pane width); image right-aligned beside it")
    ap.add_argument("--fullscreen", action="store_true",
                    help="open a NEW maximized Ghostty window (via `open -na "
                         "Ghostty.app --args --maximize`) and re-exec the same "
                         "command in it, with the emulated screen scaled to fill "
                         "the window (aspect preserved). Also triggered when "
                         "--engine auto finds a terminal that cannot render. "
                         "Combine with --screen top|bottom to crop to one screen.")
    ap.add_argument("--screen", choices=["both", "top", "bottom"], default="both",
                    help="which DS screen(s) to render: both = both stacked "
                         "(default), bottom = only the bottom screen (fills more "
                         "of the window), top = only the top screen")
    ap.add_argument("--view-only", action="store_true",
                    help="fullscreen display only: clear the terminal and do NOT open a "
                         "stream (an external RL agent streams into the pane instead)")
    ap.add_argument("--format", choices=["png", "rgb"], default="rgb",
                    help="herdr frame format (rgb = raw bytes, no PNG encode; default)")
    ap.add_argument("--resize", choices=["nearest", "lanczos"], default="nearest",
                    help="resize filter (nearest = max fps, lanczos = smoother)")
    ap.add_argument("--no-clear", action="store_true",
                    help="do NOT run `clear` in the target herdr pane at launch "
                         "(use when the pane is not a plain shell)")
    ap.add_argument("--follow", default=None, metavar="LOGFILE",
                    help="passive mode: do NOT drive an emulator; tail the given log file "
                         "(e.g. the single RL agent's) into the text panel live. "
                         "Honors the one-at-a-time rule (never drives an emulator).")
    args = ap.parse_args()

    if args.engine == "herdr" and args.pane is None:
        args.pane = os.environ.get("HERDR_PANE_ID")  # explicit herdr inside herdr

    if args.detect:
        if args.engine != "auto":
            print(f"[pmd_watch] engine={args.engine} (explicit) pane={args.pane or '-'}")
        else:
            engine, pane, why = detect_engine()
            print(f"[pmd_watch] auto engine={engine} pane={pane or '-'} ({why})")
        return 0

    # --engine auto: resolve the renderer from the terminal environment.
    # terminal that cannot render gets a NEW window with the same command
    # re-exec'd inside it (the child re-detects; PMD_WATCH_FS_CHILD stops
    # recursion) — or the blocks fallback when nothing launchable exists.
    detect_note = ""
    if args.engine == "auto":
        args.engine, auto_pane, detect_note = detect_engine()
        if args.engine == "launch":
            if args.follow:
                args.engine = "blocks"  # text-only: blocks draws the panel fine
            else:
                r = _spawn_render_window(args, maximize=args.fullscreen,
                                         reason=detect_note)
                if r is True:
                    return 0
                if r is None:
                    return 2        # emulator busy: message already printed
                args.engine = "blocks"  # nothing launchable: render in place
        elif args.pane is None:
            args.pane = auto_pane       # herdr pane id from the environment

    if args.fullscreen:
        args.fps = 0.0  # render every iteration (max fps)
        if args.engine == "ghostty":
            # spawn a maximized render window; the child renders fullscreen in
            # place. explicit herdr/blocks/none fullscreen: old in-pane behaviour.
            r = _spawn_render_window(args, maximize=True, reason=detect_note)
            if r is True:
                return 0
            if r is None:
                return 2        # emulator busy: message already printed

    if not args.follow:
        state = Path(args.state) if os.sep in args.state else BASE / args.state
        if not state.suffix:
            state = state.with_suffix(".state")
        if not state.is_file():
            print(f"state not found: {state}", file=sys.stderr)
            return 1
    log = open(Path(__file__).parent.parent / args.log, "w", buffering=1)
    rng = random.Random(args.seed)
    script = [KEYS[c] for c in args.script.split()] if args.script else None

    renderer = Renderer(args.engine, args.pane, margin_cols=args.columns,
                        fullscreen=args.fullscreen, fmt=args.format, resize=args.resize,
                        clear_pane=not args.no_clear,
                        stream=not (args.follow or args.view_only),
                        screen=args.screen)
    renderer.clear()  # screen wipe the moment we launch
    panel_lines: list[str] = []

    # -- passive follower: tail the single RL agent's log, no emulator -------------
    if args.follow:
        print(f"[pmd_watch] FOLLOWING {args.follow} (passive; no emulator)", flush=True)
        try:
            while True:
                try:
                    with open(args.follow) as fh:
                        text = fh.read()
                except (OSError, FileNotFoundError):
                    text = ""
                raw = [l.rstrip() for l in text.splitlines()][-120:]
                metrics: list[tuple[str, str]] = []
                if raw:
                    kv = _parse_kv(raw[-1])
                    if kv:
                        metrics = [(k, v) for k, v in kv[:8]]
                if not args.fullscreen:
                    width = renderer._margin_cols or 40
                    height = max(int((renderer._rect or {}).get("height", 20)), 6)
                    panel_lines = renderer.status_box(
                        f"pmd_watch · follow {Path(args.follow).name} · fps {renderer.fps_now:.0f}",
                        metrics, raw, width, height)
                    renderer.text_panel(panel_lines)
                time.sleep(0.4)
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()
        return 0

    why = f" ({detect_note})" if detect_note else ""
    pane = f" pane={args.pane}" if (args.engine == "herdr" and args.pane) else ""
    start_msg = (f"[pmd_watch] engine={args.engine}{why}{pane} state={state} "
                 f"fps={args.fps}{' fullscreen' if args.fullscreen else ''}"
                 f"{' view-only' if args.view_only else ''}"
                 f"{' explore' if args.explore else ''}"
                 f"{' script=' + ' '.join(script or []) if script else ''}")
    if args.fullscreen:
        # keep the window pristine: the startup line goes to the log, and
        # stray warnings (libretro RuntimeWarning etc.) are silenced — any
        # text would sit in the letterbox around the centered image.
        log.write(start_msg + "\n")
        import warnings
        warnings.filterwarnings("ignore")
    else:
        print(start_msg, flush=True)

    if args.view_only:
        # external agent streams into the pane; we just cleared the screen
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()
        return 0

    try:
        from rl.lock import LockHeld, agent_lock
        with agent_lock():  # enforce one-at-a-time emulator ownership
            _drive(renderer, script, rng, state, args, log, panel_lines)
    except LockHeld as e:
        print(f"[pmd_watch] {e}", file=sys.stderr)
        return 2
    finally:
        renderer.close()
        log.close()
    return 0


def _drive(renderer, script, rng, state, args, log, panel_lines):
    log_tail: list[str] = []  # actual log lines, kept for the panel tail
    try:
        with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
            env.load_state(state.read_bytes())
            env.run_frames(5)
            reader = GameStateReader(env.memory)
            g = env.gamepad
            steps = 0
            frames_run = 0
            last_frame = 0.0
            script_i = 0
            last_btn = None
            while True:
                if _STOP:
                    raise KeyboardInterrupt
                btn = None
                if script is not None and script_i < len(script):
                    btn = script[script_i]; script_i += 1
                elif args.explore > 0 and frames_run >= args.explore:
                    btn = rng.choice(DLG if detect_dialogue(env.frame_image()) else CTL)
                    frames_run = 0
                if btn:
                    last_btn = btn
                    g.press(btn); env.run_frames(6); g.release_all()
                    env.run_frames(max(args.hold - 6, 0))
                else:
                    env.run_frames(args.hold)
                steps += 1
                frames_run += args.hold

                if time.time() - last_frame > (1.0 / args.fps if args.fps > 0 else 0.0):
                    renderer.frame(env.frame_image())
                    s = reader.read_state()
                    on_stairs = s.valid and s.stairs_dist == 0
                    line = (f"step={steps} action={last_btn or '-'} "
                            f"leader=({s.leader_x},{s.leader_y}) "
                            f"stairs=({s.stairs_x},{s.stairs_y}) d={s.stairs_dist} "
                            f"belly={s.belly}/{s.max_belly} hp={s.hp} "
                            f"on_stairs={int(on_stairs)}")
                    log.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")
                    log_tail.append(line)
                    log_tail = log_tail[-40:]
                    if not args.fullscreen:
                        metrics = [
                            ("step", steps), ("action", last_btn or "-"),
                            ("fps", f"{renderer.fps_now:.0f}"),
                            ("leader", f"({s.leader_x},{s.leader_y})"),
                            ("stairs", f"({s.stairs_x},{s.stairs_y})"), ("dist", s.stairs_dist),
                            ("belly", f"{s.belly}/{s.max_belly}"), ("hp", s.hp),
                            ("stairs?", "✓" if on_stairs else "✗"),
                        ]
                        width = renderer._margin_cols or 40
                        height = max(int((renderer._rect or {}).get("height", 20)), 6)
                        panel_lines = renderer.status_box(
                            f"pmd_watch · {args.engine} · {renderer._pane_id or ''}",
                            metrics, log_tail, width, height)
                        renderer.text_panel(panel_lines)
                        print(line, flush=True)
                    if on_stairs:
                        if not args.fullscreen:
                            print(f"[pmd_watch] ON STAIRS after {steps} steps", flush=True)
                        else:
                            log.write("ON STAIRS\n")
                    last_frame = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        renderer.close(); log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
