"""Render/metadata verbosity for RL runs.

Frames stream as **raw RGB** — default backend is Ghostty (kitty graphics).
Optional herdr pane when ``--engine herdr --pane`` is set.

Render modes:
    bare     -- emulation frames only, no debug/metadata
    minimal  -- emulation + epoch/episode/avg-reward/epsilon
    full     -- everything (minimal + RAM game state, action, per-step reward, …)
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent.parent


def detach_stderr_from_tty(log_path: str | Path | None = None) -> Path | None:
    """Point stderr at a file when it shares the kitty-graphics tty.

    Ghostty/kitty draw on stdout. stderr is the *same pty*, so log lines
    scroll the image off-screen (or replace it with text). Call this before
    any prints when rendering in-window.
    """
    try:
        if not sys.stderr.isatty():
            return None
    except Exception:
        return None
    path = Path(log_path) if log_path else (_ROOT / "tests/rl/render_child.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.dup2(fd, sys.stderr.fileno())
    finally:
        os.close(fd)
    return path


def _ensure_dev_path() -> None:
    dev = _ROOT / "dev"
    sdev = str(dev)
    if sdev not in sys.path:
        sys.path.insert(0, sdev)
    src = str(_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


# --------------------------------------------------------------------------
# render modes


class RenderMode(str, Enum):
    NONE = "none"
    BARE = "bare"
    MINIMAL = "minimal"
    FULL = "full"

    @staticmethod
    def parse(v) -> "RenderMode":
        try:
            return RenderMode(str(v).lower())
        except ValueError:
            raise SystemExit(
                f"unknown --render {v!r}; use none|bare|minimal|full"
            ) from None


# --------------------------------------------------------------------------
# renderer


class Renderer:
    """Streams emulation frames (raw RGB) to Ghostty or a herdr pane."""

    def __init__(
        self,
        mode: RenderMode = RenderMode.NONE,
        pane: str | None = None,
        socket_path: str | None = os.environ.get("HERDR_SOCKET_PATH"),
        log_path: str | None = None,
        max_hz: float | None = None,
        backend: str = "ghostty",
        fullscreen: bool = True,
    ) -> None:
        self.mode = RenderMode(mode)
        self._backend = backend
        self._g = None
        self._sock = None
        self._pane = pane
        self._seq = 0
        self._rect = None
        self._cw = self._ch = 16
        self._log = None
        self._last_meta_t = 0.0
        self._last_frame_t = 0.0
        self._ghostty = None
        try:
            self._max_hz = float(
                max_hz if max_hz is not None else os.environ.get("PMD_RENDER_HZ", "20")
            )
        except ValueError:
            self._max_hz = 20.0

        if self.mode != RenderMode.NONE:
            if self._backend == "herdr" and pane:
                try:
                    from herdr_graphics import HerdrGraphics  # dev/ on PYTHONPATH

                    g = HerdrGraphics(socket_path=socket_path)
                    info = g.info(pane)
                    self._g = g
                    self._cw, self._ch = info["cell_width_px"], info["cell_height_px"]
                    self._rect = g.pane_rect(pane)
                except Exception as e:
                    print(
                        f"[render] WARN: herdr unavailable ({e}); falling back to ghostty",
                        file=sys.stderr,
                    )
                    self._backend = "ghostty"

            if self._backend == "ghostty":
                detach_stderr_from_tty(log_path)
                _ensure_dev_path()
                from pmd_watch import Renderer as WatchRenderer

                self._ghostty = WatchRenderer(
                    "ghostty",
                    None,
                    fullscreen=fullscreen,
                    fmt="rgb",
                    resize="nearest",
                    clear_pane=False,
                    stream=False,
                )

        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(log_path, "a", buffering=1)

    # -- frames (emulation) --------------------------------------------

    @staticmethod
    def _margin_from_env(name: str, rect: dict | None, default: int = 0) -> int:
        v = (os.environ.get(name) or "").strip()
        if not v:
            return default
        if v.endswith("%"):
            try:
                frac = float(v[:-1]) / 100.0
            except ValueError:
                return default
            if rect:
                return max(int(rect.get("width", 0) * frac), 0)
            return default
        try:
            return max(int(v), 0)
        except ValueError:
            return default

    def _margin_left(self) -> int:
        return self._margin_from_env("PMD_VIEW_MARGIN_COLS_LEFT", self._rect)

    def _margin_right(self) -> int:
        return self._margin_from_env("PMD_VIEW_MARGIN_COLS_RIGHT", self._rect)

    def frame(self, pil: Image.Image) -> None:
        """Stream one frame (raw RGB). Throttled by PMD_RENDER_HZ."""
        if self._max_hz > 0:
            now = time.time()
            if now - self._last_frame_t < 1.0 / self._max_hz:
                return
            self._last_frame_t = now

        if self._backend == "herdr" and self._g is not None and self._pane:
            self._frame_herdr(pil)
        elif self._ghostty is not None:
            self._ghostty.frame(pil)

    def _frame_herdr(self, pil: Image.Image) -> None:
        try:
            from herdr_graphics import fit_placement, fit_size

            w, h = fit_size(
                self._rect, self._cw, self._ch, pil.width, pil.height,
                margin_cols_left=self._margin_left(),
                margin_cols_right=self._margin_right(),
            )
            disp = pil.resize((w, h), Image.NEAREST)
            data = np.asarray(disp).tobytes()
            placement = fit_placement(
                self._rect, self._cw, self._ch, disp.width, disp.height,
                margin_cols_left=self._margin_left(),
                margin_cols_right=self._margin_right(),
                halign=os.environ.get("PMD_VIEW_HALIGN", "center"),
            )
            self._seq += 1
            self._g.stream_send_frame(
                self._sock or self._open_stream(),
                "rgb",
                disp.width,
                disp.height,
                data,
                placement=placement,
                sequence=self._seq,
                revision=self._seq,
            )
        except Exception as e:
            print(f"[render] herdr frame error: {e}", file=sys.stderr)

    def _open_stream(self):
        self._sock = self._g.stream_open(self._pane)
        return self._sock

    # -- metadata -------------------------------------------------------

    def meta(self, force: bool = False, **fields) -> None:
        FIELDS = {
            RenderMode.MINIMAL: ("epoch", "episode", "avg_reward", "epsilon"),
            RenderMode.FULL: (
                "epoch", "episode", "avg_reward", "epsilon", "steps",
                "action", "reward", "leader", "stairs", "dist",
                "hunger", "fps", "elapsed",
            ),
        }
        if self.mode == RenderMode.NONE:
            return
        now = time.time()
        if not force and now - self._last_meta_t < 0.35:
            return
        allowed = FIELDS.get(self.mode, ())
        shown = {k: v for k, v in fields.items() if k in allowed}
        if shown:
            self._last_meta_t = now
            line = " ".join(f"{k}={v}" for k, v in shown.items())
            print(f"[rl-meta] {line}", flush=True, file=sys.stderr)
            if self._log:
                self._log.write(f"{time.time():.3f} " + line + "\n")

    def close(self) -> None:
        if self._log:
            self._log.close()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        if self._ghostty is not None:
            try:
                self._ghostty.close()
            except Exception:
                pass


def resolve_backend(engine: str, pane: str | None) -> str:
    """Pick ghostty vs herdr. Ghostty is default; herdr only if asked."""
    eng = (engine or "auto").lower()
    if eng == "herdr":
        return "herdr"
    return "ghostty"


def make_stream_renderer(
    mode: RenderMode,
    pane: str | None = None,
    engine: str = "auto",
    log_path: str | None = None,
    fullscreen: bool = True,
) -> Renderer:
    backend = resolve_backend(engine, pane)
    if mode == RenderMode.NONE:
        backend = "ghostty"
    r = Renderer(
        mode=mode,
        pane=pane if backend == "herdr" else None,
        log_path=log_path,
        backend=backend,
        fullscreen=fullscreen,
    )
    if mode != RenderMode.NONE:
        print(f"[render] streaming raw RGB via {backend}", flush=True, file=sys.stderr)
    return r


def maybe_spawn_ghostty_for_render(
    argv: list[str],
    engine: str = "auto",
    *,
    module: str = "run_train",
    title: str = "pmd-train",
) -> bool:
    """Spawn Ghostty only for ``--engine ghostty`` (opt-in). SDL is in-process."""
    if (engine or "auto").lower() != "ghostty":
        return False
    if os.environ.get("PMD_RENDER_CHILD") == "1":
        return False

    _ensure_dev_path()
    from pmd_watch import _open_terminal, detect_engine

    de, _, note = detect_engine()
    if de == "ghostty":
        return False

    inner = shlex.join([sys.executable, "-u", "-m", module] + argv)
    err_log = _ROOT / "tests/rl" / "render_child.log"
    err_log.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"cd {shlex.quote(str(_ROOT))} && "
        f"PMD_RENDER_CHILD=1 PYTHONPATH=src:dev {inner} "
        f"2>>{shlex.quote(str(err_log))}"
    )
    opener = _open_terminal(cmd, title, str(_ROOT), maximize=True)
    if opener is None:
        print(
            "[render] no Ghostty found — will run without video "
            "(install Ghostty or use --engine herdr --pane)",
            file=sys.stderr,
        )
        return False
    label, launch_argv = opener
    print(
        f"[render] launching {label} for RGB video ({note}): "
        f"{shlex.join(launch_argv)}",
        flush=True,
    )
    try:
        subprocess.Popen(launch_argv)
    except OSError as e:
        print(f"[render] launch failed: {e}", file=sys.stderr)
        return False
    return True


def reject_deprecated_live_view() -> None:
    """Exit when obsolete PNG-file live view env vars are set."""
    legacy = os.environ.get("PMD_LIVE_VIEW", "")
    if legacy not in ("", "0", "off", "false"):
        print(
            "[render] PMD_LIVE_VIEW / live_frame.png was removed — use "
            "run_train --render (Ghostty RGB) or --render --engine herdr --pane …",
            file=sys.stderr,
        )
        sys.exit(2)
