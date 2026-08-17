"""Render/metadata verbosity for RL runs (run inside the docker-compose agent).

The RL environment optionally RENDERS the emulation and emits metadata at one of
three levels:

    bare     -- emulation frames only, no debug/metadata
    minimal  -- emulation + epoch/episode/avg-reward/epsilon/weights
    full     -- everything (minimal + RAM game state, action, per-step
                reward, steps, fps, elapsed)

Frames are streamed to a herdr pane via pane.graphics.stream when a pane is
given (socket reachable through HERDR_SOCKET_PATH). Metadata is always written
to a log file; the verbosity level controls which fields are emitted and shown.

Designed to run from the container with the host herdr socket mounted at a
known path (see docker-compose.yml -> HERDR_SOCKET_PATH).
"""

from __future__ import annotations

import io
import os
import sys
import time
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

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
    """Streams emulation frames to a herdr pane and emits metadata at a verbosity."""

    def __init__(
        self,
        mode: RenderMode = RenderMode.NONE,
        pane: str | None = None,
        socket_path: str | None = os.environ.get("HERDR_SOCKET_PATH"),
        log_path: str | None = None,
    ) -> None:
        self.mode = RenderMode(mode)
        self._g = None
        self._sock = None
        self._seq = 0
        self._rect = None
        self._cw = self._ch = 16
        self._log = None
        self._last_meta_t = 0.0

        if self.mode != RenderMode.NONE and pane:
            try:
                from herdr_graphics import HerdrGraphics  # dev/ on PYTHONPATH

                g = HerdrGraphics(socket_path=socket_path)
                info = g.info(pane)
                self._g = g
                self._pane = pane
                self._cw, self._ch = info["cell_width_px"], info["cell_height_px"]
                self._rect = g.pane_rect(pane)
            except Exception as e:  # rendering is best-effort; never kill training
                print(f"[render] WARN: herdr graphics unavailable ({e}); "
                      f"frames not streamed (metadata log still active)", file=sys.stderr)
                self._g = None
        else:
            self._g = None

        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(log_path, "w", buffering=1)

    # -- frames (emulation) --------------------------------------------

    @staticmethod
    def _margin_from_env(name: str, rect: dict | None, default: int = 0) -> int:
        """PMD_VIEW_MARGIN_COLS_LEFT/RIGHT env: fixed count or "N%" of the
        pane width (proportionate to pane size), matching fit_placement."""
        import os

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
        if self._g is None:
            return
        try:
            # size the frame to the AVAILABLE region (pane minus the debug-mode
            # text-panel margins) so fit_placement places it with NO clipping.
            # Sizing to the full pane and placing into a smaller box makes
            # herdr clip the image (zoomed crop).
            from herdr_graphics import fit_size

            w, h = fit_size(self._rect, self._cw, self._ch, pil.width, pil.height,
                            margin_cols_left=self._margin_left(),
                            margin_cols_right=self._margin_right())
            disp = pil.resize((w, h), Image.LANCZOS)
            buf = io.BytesIO()
            disp.save(buf, format="PNG", compress_level=0)
            from herdr_graphics import fit_placement

            placement = fit_placement(
                self._rect, self._cw, self._ch, disp.width, disp.height,
                margin_cols_left=self._margin_left(),
                margin_cols_right=self._margin_right(),
                halign=os.environ.get("PMD_VIEW_HALIGN", "center"),
            )
            self._seq += 1
            self._g.stream_send_frame(
                self._sock or self._open_stream(),
                "png", disp.width, disp.height, buf.getvalue(),
                placement=placement, sequence=self._seq, revision=self._seq,
            )
        except Exception as e:
            print(f"[render] frame error: {e}", file=sys.stderr)

    def _open_stream(self):
        from herdr_graphics import HerdrGraphics

        self._sock = self._g.stream_open(self._pane)
        return self._sock

    # -- metadata -------------------------------------------------------

    def meta(self, force: bool = False, **fields) -> None:
        """Emit metadata, filtered by verbosity. Per-step calls are throttled
        to a readable cadence (the agent acts far faster than a human can read);
        episode-level calls should pass force=True."""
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
            print(f"[rl-meta] {line}", flush=True)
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
