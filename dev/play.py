#!/usr/bin/env python3
"""Interactive melonDS play — SDL window + keyboard (default).

One process: headless libretro + optional OS window blit.

  PYTHONPATH=src python3 dev/play.py --battery --boot 1800

Controls in the SDL window:
  arrows move   z=A x=B c=X v=Y   enter=START tab=SELECT
  q/esc quit

Kitty/ghostty path is opt-in: --engine ghostty
Split mode (curses, no video): --split
"""

from __future__ import annotations

import argparse
import curses
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from battery_save import default_src_sav, prepare_srm
from emulator import Emulator, SdlView, ViewClosed
from environment.game_state import GameStateReader
from environment.actuators import (
    POST_LOAD_FRAMES,
    frame_summary,
    load_state_file,
    save_state_file,
    tap,
)
from rl.lock import agent_lock
from rl.paths import pick_core, pick_rom, scr_dir
from term_input import KEY_TO_BUTTON, RawKeys

ROM = HERE.parent / "roms" / "pmdsky.us.nds"
SAVE_DIR = HERE.parent / "roms" / "saves"
SCR = scr_dir()
ROOT = HERE.parent


def _state_path(name: str) -> Path:
    p = Path(name)
    if not p.suffix:
        p = SCR / f"{name}.state"
    return p


def _png_path(name: str) -> Path:
    p = Path(name)
    if not p.suffix:
        p = SCR / f"{name}.png"
    return p


class PlaySession:
    def __init__(self, rom: Path, core: str, save_dir: Path | None) -> None:
        kw = {"quiet_logs": True}
        if save_dir is not None:
            kw["save_dir"] = save_dir
        self._emu = Emulator(rom_path=rom, core_path=core, **kw)
        self._emu.__enter__()
        self._reader: GameStateReader | None = None
        self.frames = 0

    def close(self) -> None:
        self._emu.close()

    @property
    def emu(self) -> Emulator:
        return self._emu

    def reader(self) -> GameStateReader:
        if self._reader is None:
            self._reader = GameStateReader(self._emu.memory)
        return self._reader

    def run(self, n: int) -> None:
        self._emu.run_frames(n)
        self.frames += n

    def load_battery(self, sram: bytes) -> None:
        n = self._emu.load_battery_save(sram)
        self._reader = GameStateReader(self._emu.memory)
        print(f"[play] injected {n} bytes SRAM", flush=True)

    def load_state(self, path: Path) -> bool:
        ok = load_state_file(self._emu, path)
        self._reader = GameStateReader(self._emu.memory)
        self.frames += POST_LOAD_FRAMES
        return ok

    def tap_button(self, btn: str, hold: int, gap: int) -> None:
        self.frames += tap(self._emu, btn, hold=hold, gap=gap)

    def set_hold(self, buttons: set[str]) -> None:
        g = self._emu.gamepad
        g.release_all()
        for b in buttons:
            g.press(b)

    def release_all(self) -> None:
        self._emu.gamepad.release_all()

    def frame_image(self):
        return self._emu.frame_image()

    def ram_line(self) -> str:
        s = self.reader().read_state()
        return (
            f"leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
            f"hp={s.hp}/{s.max_hp} belly={s.belly} "
            f"stairs=({s.stairs_x},{s.stairs_y}) d={s.stairs_dist} "
            f"in_dungeon={s.in_dungeon} money={s.money}"
        )

    def screenshot(self, path: Path) -> None:
        img = self._emu.frame_image()
        if img is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
        print(f"[play] cap {path} {frame_summary(img)}", flush=True)

    def save_state(self, path: Path) -> int:
        n = save_state_file(self._emu, path)
        print(f"[play] saved {path} ({n} bytes)", flush=True)
        return n


def _make_renderer(fullscreen: bool):
    from pmd_watch import Renderer, detect_engine

    engine, pane, note = detect_engine()
    if engine == "launch":
        engine = "ghostty"
    print(f"[play] display engine={engine} ({note})", flush=True)
    return Renderer(
        engine,
        pane,
        fullscreen=fullscreen,
        fmt="rgb",
        resize="nearest",
        clear_pane=False,
        stream=True,
        screen="both",
    )


def _need_spawn_window() -> bool:
    """Spawn a new Ghostty only when this terminal cannot render inline."""
    if os.environ.get("PMD_PLAY_CHILD") == "1":
        return False
    from pmd_watch import detect_engine

    engine, _, _ = detect_engine()
    return engine == "launch"


def _spawn_fullscreen_play(extra_argv: list[str]) -> bool:
    """Open Ghostty (or similar) running this script; return True if parent should exit."""
    from pmd_watch import _open_terminal

    inner = shlex.join([sys.executable, str(HERE / "play.py")] + extra_argv)
    cmd = f"cd {shlex.quote(str(ROOT))} && PMD_PLAY_CHILD=1 PYTHONPATH=src:dev {inner}"
    opener = _open_terminal(cmd, "pmd-play", str(ROOT), maximize=True)
    if opener is None:
        print("[play] no Ghostty/kitty found — rendering in this terminal", flush=True)
        return False
    label, launch_argv = opener
    print(f"[play] launching {label} window: {shlex.join(launch_argv)}", flush=True)
    try:
        subprocess.Popen(launch_argv)
    except OSError as e:
        print(f"[play] launch failed: {e}", file=sys.stderr)
        return False
    return True


def _run_cmd(session: PlaySession, renderer, line: str, hold: int, settle: int) -> None:
    parts = line.strip().split()
    if not parts:
        return
    op = parts[0].lower()
    if op == "quit":
        raise KeyboardInterrupt
    if op == "wait" and len(parts) > 1:
        session.run(int(parts[1]))
    elif op == "boot" and len(parts) > 1:
        session.run(int(parts[1]))
    elif op == "tap" and len(parts) >= 4:
        session.tap_button(parts[1].upper(), int(parts[2]), int(parts[3]))
    elif op == "load" and len(parts) > 1:
        session.load_state(_state_path(parts[1]))
    elif op == "save" and len(parts) > 1:
        session.save_state(_state_path(parts[1]))
    elif op == "cap" and len(parts) > 1:
        session.screenshot(_png_path(parts[1]))
    elif op == "ram":
        print(f"[play] {session.ram_line()}", flush=True)
    if renderer is not None:
        img = session.frame_image()
        if img is not None:
            renderer.frame(img)


def _sdl_loop(
    session: PlaySession,
    view: SdlView,
    hold_frames: int,
    settle_frames: int,
    speed: int,
) -> None:
    print(
        "[play] keys in the SDL window — arrows z=A x=B c=X v=Y enter=start q=quit",
        flush=True,
    )
    try:
        session.run(1)
        while not view.closed:
            if "QUIT" in view.pressed:
                break
            for btn in view.pressed:
                if btn == "QUIT":
                    continue
                session.tap_button(btn, hold_frames, settle_frames)
            if view.buttons_down:
                session.set_hold(set(view.buttons_down))
                session.run(max(speed, 1))
                session.release_all()
            else:
                session.run(max(speed, 1))
    except (KeyboardInterrupt, ViewClosed):
        pass
    view.close()


def _unified_loop(
    session: PlaySession,
    renderer,
    hold_frames: int,
    settle_frames: int,
    speed: int,
) -> None:
    hold_mode = False
    held: set[str] = set()

    def show() -> None:
        img = session.frame_image()
        if img is not None:
            renderer.frame(img)

    def do_tap(btn: str) -> None:
        session.tap_button(btn, hold_frames, settle_frames)
        show()

    with RawKeys() as keys:
        def handle_key(key: str) -> bool:
            """Return True when the loop should exit."""
            nonlocal hold_mode, held
            if key in ("Q",):
                return True
            if key == "ESC":
                return False

            if key == "/":
                keys.restore()
                try:
                    line = input("play> ").strip()
                finally:
                    keys.activate()
                if line:
                    _run_cmd(session, renderer, line, hold_frames, settle_frames)
                return False

            if key == "m":
                hold_mode = not hold_mode
                if not hold_mode:
                    held.clear()
                    session.release_all()
                return False

            if key == "=":
                name = f"play_{int(time.time())}"
                session.save_state(_state_path(name))
                return False

            if key == "p":
                session.screenshot(_png_path(f"play_{session.frames:06d}"))
                return False

            btn = KEY_TO_BUTTON.get(key)
            if btn is None:
                return False

            if hold_mode:
                if btn in ("UP", "DOWN", "LEFT", "RIGHT"):
                    held = {btn}
                else:
                    held.clear()
                    do_tap(btn)
            else:
                do_tap(btn)
            return False

        print(
            "[play] controls in THIS window — arrows/hjkl z=A x=B m=hold =save /cmd Q=quit",
            flush=True,
        )
        try:
            quit_requested = False
            while not quit_requested:
                while True:
                    key = keys.read(0.0)
                    if key is None:
                        break
                    if handle_key(key):
                        quit_requested = True
                        break

                if quit_requested:
                    break

                if hold_mode and held:
                    session.set_hold(held)
                    session.run(speed)
                    session.release_all()
                else:
                    session.run(speed)
                show()
        except KeyboardInterrupt:
            pass
    renderer.close()


# --- split mode (curses, no inline video) -----------------------------------

KEY_BUTTONS: dict[int, str] = {}
for k, b in (
    (curses.KEY_UP, "UP"),
    (curses.KEY_DOWN, "DOWN"),
    (curses.KEY_LEFT, "LEFT"),
    (curses.KEY_RIGHT, "RIGHT"),
):
    KEY_BUTTONS[k] = b
CHAR_BUTTONS = dict(KEY_TO_BUTTON)


def _curses_loop(
    stdscr,
    session: PlaySession,
    hold_frames: int,
    settle_frames: int,
    speed: int,
) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)
    hold_mode = False
    held: set[str] = set()
    status = "SPLIT mode — arrows/hjkl z=A :=cmd Q=quit (use unified default next time)"

    def draw(msg: str = "") -> None:
        stdscr.erase()
        stdscr.addstr(0, 0, status[: max(curses.COLS - 1, 1)])
        stdscr.addstr(
            1, 0,
            f"frame={session.frames} hold={hold_mode} {msg}"[: max(curses.COLS - 1, 1)],
        )
        stdscr.refresh()

    def do_tap(btn: str) -> None:
        session.tap_button(btn, hold_frames, settle_frames)

    draw()
    try:
        while True:
            if hold_mode and held:
                session.set_hold(held)
                session.run(speed)
                session.release_all()
            else:
                session.run(speed)

            ch = stdscr.getch()
            if ch == -1:
                continue
            if ch == ord(":"):
                curses.echo()
                stdscr.nodelay(False)
                stdscr.addstr(3, 0, ":")
                raw = stdscr.getstr(4, 0, 120).decode("utf-8", errors="replace").strip()
                curses.noecho()
                stdscr.nodelay(True)
                if raw:
                    _run_cmd(session, None, raw, hold_frames, settle_frames)
                draw()
                continue
            if ch == ord("Q"):
                break
            if ch == ord("m"):
                hold_mode = not hold_mode
                if not hold_mode:
                    held.clear()
                    session.release_all()
                draw("hold toggled")
                continue
            btn = KEY_BUTTONS.get(ch)
            if btn is None and 0 <= ch < 256:
                btn = CHAR_BUTTONS.get(chr(ch))
            if ch in (curses.KEY_ENTER, 10, 13):
                btn = "START"
            if ch == 9:
                btn = "SELECT"
            if btn is None:
                continue
            if hold_mode and btn in ("UP", "DOWN", "LEFT", "RIGHT"):
                held = {btn}
            else:
                do_tap(btn)
            draw(f"tap {btn}")
    except KeyboardInterrupt:
        pass


def _run_repl(session: PlaySession, hold: int, settle: int) -> None:
    print("[play] repl — type help, quit to exit", flush=True)
    while True:
        try:
            line = input("play> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in ("quit", "q"):
            break
        if line.lower() == "help":
            print("wait N | tap B H A | load NAME | save NAME | cap NAME | ram | quit")
            continue
        try:
            _run_cmd(session, None, line, hold, settle)
        except KeyboardInterrupt:
            break


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive PMD play / savestate authoring")
    ap.add_argument("--battery", action="store_true", help="boot from battery save in roms/")
    ap.add_argument("--sav", type=Path, default=None, help="battery dump path")
    ap.add_argument("--state", type=Path, default=None, help="load savestate first")
    ap.add_argument("--boot", type=int, default=0, help="frames after start (1800 with --battery)")
    ap.add_argument("--hold", type=int, default=16, help="frames per tap")
    ap.add_argument("--settle", type=int, default=12, help="frames after tap")
    ap.add_argument("--speed", type=int, default=2, help="frames per tick in hold-walk mode")
    ap.add_argument(
        "--split",
        action="store_true",
        help="split UI: curses in this terminal (no inline video; use unified default)",
    )
    ap.add_argument(
        "--engine",
        choices=["auto", "sdl", "ghostty"],
        default="auto",
        help="watch: auto/sdl = OS window (default); ghostty = terminal graphics",
    )
    ap.add_argument("--repl", action="store_true", help="line-based repl (no live display)")
    args = ap.parse_args()

    unified = not args.split and not args.repl

    rom = Path(pick_rom())
    core = pick_core()
    if not rom.is_file():
        print(f"[play] ROM missing: {rom}", file=sys.stderr)
        return 1

    engine = "sdl" if args.engine == "auto" else args.engine

    # Ghostty spawn is opt-in. SDL opens an OS window in this process.
    if unified and engine == "ghostty" and _need_spawn_window():
        spawn_argv = [a for a in sys.argv[1:]]
        if _spawn_fullscreen_play(spawn_argv):
            print("[play] close any separate pmd_watch window — play is unified here", flush=True)
            return 0

    save_dir = SAVE_DIR if args.battery else None
    session = PlaySession(rom=rom, core=core, save_dir=save_dir)
    renderer = None
    view = None

    try:
        with agent_lock():
            if args.battery:
                src = args.sav or default_src_sav(rom.parent)
                if src is None:
                    print("[play] no battery dump in roms/", file=sys.stderr)
                    return 1
                sram = prepare_srm(src, SAVE_DIR)
                print(f"[play] srm from {src.name} ({len(sram)} bytes)", flush=True)
                session.load_battery(sram)
                if args.boot <= 0:
                    args.boot = 1800
            elif args.state:
                path = _state_path(str(args.state))
                if not path.is_file():
                    print(f"[play] state not found: {path}", file=sys.stderr)
                    return 1
                ok = session.load_state(path)
                print(f"[play] loaded {path} ok={ok}", flush=True)

            if unified and engine == "ghostty" and not args.repl:
                renderer = _make_renderer(fullscreen=True)

            if args.boot > 0:
                print(f"[play] boot {args.boot} frames...", flush=True)
                left = args.boot
                while left > 0:
                    n = min(120, left)
                    session.run(n)
                    if renderer is not None:
                        img = session.frame_image()
                        if img is not None:
                            renderer.frame(img)
                    left -= n
                print(f"[play] boot done frame={session.frames}", flush=True)

            if unified and engine == "sdl" and not args.repl:
                view = SdlView.open("pmd-play")
                if view is not None:
                    session.emu.attach_view(view)

            if args.repl:
                _run_repl(session, args.hold, args.settle)
            elif unified and view is not None:
                _sdl_loop(
                    session, view, args.hold, args.settle, max(args.speed, 1),
                )
                view = None  # closed inside loop
            elif unified:
                _unified_loop(
                    session,
                    renderer,
                    args.hold,
                    args.settle,
                    max(args.speed, 1),
                )
            else:
                curses.wrapper(
                    _curses_loop,
                    session,
                    args.hold,
                    args.settle,
                    max(args.speed, 1),
                )
    finally:
        if view is not None:
            try:
                view.close()
            except Exception:
                pass
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        session.close()

    print("[play] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
