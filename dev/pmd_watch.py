#!/usr/bin/env python3
"""pmd_watch — consolidated emulator viewer + exploration/driving tool.

Merges watch_herdr.py, observe_env.py, watch_live.py (+) into one CLI for
simulating exploration and watching decisions live. Streams the emulation,
drives input (autonomous or scripted), and logs RAM game state + decisions.

Engines:
  herdr    stream frames into a herdr pane via pane.graphics.stream (default)
  blocks   half-block truecolor ANSI fallback (no herdr needed)
  ghostty  raw kitty-graphics escape stream (plain terminal)

Input modes:
  --explore N    stochastic explorer: presses a button every N frames, A-heavy in
                 dialogue, RIGHT-biased walking in control (escapes Yes/No loops)
  --script S     deterministic sequence of directions/buttons, space-separated
                 (u/d/l/r/a/b/x), held --hold frames each
  (omit both)    watch only, no input

Usage (host):
  python3 dev/pmd_watch.py --pane wE:p1X --state tests/scr/exp_0300.state --explore 30
  python3 dev/pmd_watch.py --pane wE:p1X --state exp_0300 --script "l l l l l d d"
  python3 dev/pmd_watch.py --engine blocks --state exp_0300 --explore 30
"""

from __future__ import annotations

import argparse
import io
import os
import random
import signal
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


class Renderer:
    """Streams frames via the chosen engine. No-op if img is None.

    margin_cols reserves the left N columns of the pane for a text-log panel;
    the image is placed to the RIGHT of them so the overlay never blocks text.
    """

    def __init__(self, engine: str, pane: str | None, margin_cols: int | None = None,
                 halign: str = "right", fullscreen: bool = False):
        self.engine = engine
        self._halign = halign
        self._fullscreen = fullscreen
        self._g = None
        self._sock = None
        self._seq = 0
        self._rect = None
        self._cw = self._ch = 16
        self._margin_cols = 0
        self._margin_right = 0
        self._gid = 0  # kitty image id counter (draw-then-delete = no flicker)
        if engine == "ghostty":
            from kitty import clear_all, hide_cursor
            hide_cursor()
            clear_all()
            os.write(sys.stdout.fileno(), b"\x1b[2J\x1b[H")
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
            self._g = HerdrGraphics()
            try:
                info = self._g.info(pane)
                self._cw, self._ch = info["cell_width_px"], info["cell_height_px"]
                self._rect = self._g.pane_rect(pane)
                self._sock = self._g.stream_open(pane)
                # auto margin: video column ~55% of the pane (DS is portrait; the
                # right-aligned image leaves little dead space), text gets the rest.
                text_cols = max(int(self._rect.get("width", 40) * 0.45) + 8, 28)
                self._margin_cols = max(int(margin_cols) if margin_cols is not None else text_cols, 0)
                # right safety margin so a right-aligned image isn't clipped (~5%)
                self._margin_right = max(int(self._rect.get("width", 40) * 0.05), 2)
            except Exception as e:
                print(f"[pmd_watch] herdr stream failed ({e}); disabling rendering", file=sys.stderr)
                self._g = None

    def frame(self, pil: Image.Image | None) -> None:
        if pil is None or self.engine == "none":
            return
        if self.engine == "ghostty":
            self._ghostty(pil)
        elif self.engine == "blocks":
            self._blocks(pil)
        elif self.engine == "herdr" and self._g is not None:
            self._herdr(pil)

    def _ghostty(self, pil):
        import io
        from kitty import delete_id, transmit_png
        try:
            cols, rows = os.get_terminal_size()
        except Exception:
            cols, rows = 80, 24
        out = sys.stdout.buffer
        if self._fullscreen:
            # maximized image-only: fill the whole terminal
            max_w, max_h = cols * 8, rows * 16 - 1
            scale = min(max_w / pil.width, max_h / pil.height, 8.0)
            out.write(b"\x1b[H")
        else:
            # two-column: image placed right of the text margin, at the top
            avail = max(cols - self._margin_cols, 1)
            max_w, max_h = avail * 8, (rows - 1) * 16
            scale = min(max_w / pil.width, max_h / pil.height, 4.0)
            out.write(f"\x1b[1;{self._margin_cols + 1}H".encode())
        disp = pil.resize((max(int(pil.width * scale), 1), max(int(pil.height * scale), 1)),
                          Image.LANCZOS)
        buf = io.BytesIO()
        disp.save(buf, format="PNG", compress_level=0)
        self._gid += 1
        gid = self._gid
        transmit_png(buf.getvalue(), image_id=gid)
        if self._gid > 1:
            delete_id(self._gid - 1)  # delete previous AFTER drawing new -> no blank gap
        self._seq += 1

    def _herdr(self, pil):
        try:
            from herdr_graphics import fit_placement
            scale = min(
                (self._rect or {}).get("width", 40) * self._cw / max(pil.width, 1),
                (self._rect or {}).get("height", 20) * self._ch / max(pil.height, 1), 4.0)
            w = max(int(pil.width * scale), 1)
            h = max(int(pil.height * scale), 1)
            disp = pil.resize((w, h), Image.LANCZOS)
            buf = io.BytesIO(); disp.save(buf, format="PNG", compress_level=0)
            placement = fit_placement(self._rect, self._cw, self._ch, disp.width, disp.height,
                                      margin_cols_left=self._margin_cols,
                                      margin_cols_right=self._margin_right, halign=self._halign)
            self._seq += 1
            self._g.stream_send_frame(self._sock, "png", disp.width, disp.height,
                                      buf.getvalue(), placement=placement,
                                      sequence=self._seq, revision=self._seq)
        except Exception as e:
            print(f"[pmd_watch] frame err: {e}", file=sys.stderr)

    def _blocks(self, pil):
        a = np.asarray(pil.convert("RGB")).astype(np.uint8)
        h, w = a.shape[:2]
        cols, rows = os.get_terminal_size().columns, os.get_terminal_size().lines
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

    def text_panel(self, lines: list[str]) -> None:
        """Draw the last (rows-1) log lines. herdr/ghostty: left margin columns;
        blocks: bottom status rows. Disabled in fullscreen (image only)."""
        if not lines or self._fullscreen:
            return
        if self.engine == "ghostty":
            try:
                rows = os.get_terminal_size().lines
            except Exception:
                rows = 24
            cols = max(self._margin_cols, 1)
            shown = lines[-(rows - 1):]
            out = [f"\x1b[{i + 1};1H\x1b[K{ln[:cols - 1].ljust(cols - 1)}" for i, ln in enumerate(shown)]
            sys.stdout.write("".join(out) + "\x1b[0m")
            sys.stdout.flush()
            return
        if not self._margin_cols or not self._rect or self.engine != "herdr":
            return
        cols = min(self._margin_cols, max(int(self._rect.get("width", 40)), 1))
        rows = max(int(self._rect.get("height", 20)), 3)
        shown = lines[-(rows - 1):]
        out = [f"\x1b[{i + 1};1H\x1b[K{ln[:cols - 1].ljust(cols - 1)}" for i, ln in enumerate(shown)]
        sys.stdout.write("".join(out) + "\x1b[0m")
        sys.stdout.flush()

    def close(self):
        if self.engine == "ghostty":
            try:
                from kitty import clear_all, show_cursor
                clear_all()
                show_cursor()
            except Exception:
                pass
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass


def detect_dialogue(img) -> bool:
    if img is None:
        return False
    band = np.asarray(img.convert("RGB")).astype(int)[300:, :, :]
    return (band.mean(axis=2) < 70).mean() > 0.30 and (band.mean(axis=2) > 180).mean() > 0.01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["herdr", "blocks", "ghostty", "none"], default="herdr")
    ap.add_argument("--pane", default=None)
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
                    help="demo: maximize the terminal, show ONLY the emulated screen at "
                         "max fps (no metadata/logs/panel). Implies --engine ghostty.")
    ap.add_argument("--follow", default=None, metavar="LOGFILE",
                    help="passive mode: do NOT drive an emulator; tail the given log file "
                         "(e.g. the single RL agent's) into the text panel live. "
                         "Honors the one-at-a-time rule (never drives an emulator).")
    args = ap.parse_args()

    if args.fullscreen:
        args.engine = "ghostty"
        args.fps = 0.0  # render every iteration (max fps)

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

    renderer = Renderer(args.engine, args.pane, margin_cols=args.columns, fullscreen=args.fullscreen)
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
                renderer.text_panel([l.rstrip() for l in text.splitlines()][-120:])
                time.sleep(0.4)
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()
        return 0

    print(f"[pmd_watch] engine={args.engine} state={state} "
          f"fps={args.fps}{' explore' if args.explore else ''}"
          f"{' script=' + ' '.join(script or []) if script else ''}", flush=True)

    try:
        from rl.lock import agent_lock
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
                    line = (f"[pmd_watch] step={steps} action={last_btn or '-'} "
                            f"leader=({s.leader_x},{s.leader_y}) "
                            f"stairs=({s.stairs_x},{s.stairs_y}) d={s.stairs_dist} "
                            f"belly={s.belly}/{s.max_belly} hp={s.hp} "
                            f"on_stairs={s.valid and s.stairs_dist == 0}")
                    log.write(line + "\n")
                    # fullscreen: image only, no terminal clutter (log file only)
                    if not args.fullscreen:
                        print(line, flush=True)
                        panel_lines.append(line.split("] ", 1)[1] if "] " in line else line)
                        renderer.text_panel(panel_lines)
                    if s.valid and s.stairs_dist == 0:
                        print(f"[pmd_watch] ON STAIRS after {steps} steps", flush=True) if not args.fullscreen else log.write("ON STAIRS\n")
                    last_frame = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        renderer.close(); log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())