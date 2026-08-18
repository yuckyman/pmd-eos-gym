"""Step-runner probe: scripted boot, tap, save/load for savestate authoring.

Uses the same Emulator session lifecycle as RL training and pmd_watch — one
core, load_state with memory invalidate, shared tap timings. No PMDSkyEnv
auto-boot (call boot:1800 for intro route, or load:NAME for mid-game).

Ops:
    boot:N          run N frames from current ROM session (use boot:1800 for intro)
    wait:N          run N frames
    tap:B:HELD:AFT  press B for HELD frames, release, wait AFT frames
    mash:B:N:GAP:CAP  press B N times (GAP between); cap every CAP-th press
    hold:B / release:B
    cap:NAME        save framebuffer PNG to tests/scr/NAME.png
    save:NAME       save_state to tests/scr/NAME.state
    load:NAME       load_state from tests/scr/NAME.state (+ post-load settle)
    touch:FX:FY:HOLD  stylus at framebuffer pixel
    explore:N:SEED  stochastic walk/dialogue (saves exp_NNNN.state every 60 steps)
    dlg             print dialogue-box detector stats
    ram             print compact RAM state (dungeon)
    desc            print framebuffer summary

Buttons: A B X Y L R START SELECT UP DOWN LEFT RIGHT.

Examples:
    PYTHONPATH=src python3 -m probe boot:1800 tap:START:10:300 cap:menu save:menu
    PYTHONPATH=src python3 -m probe load:exp_0300 mash:X:4:30:0 save:xmenu
    # 100% battery (injected on first boot: if roms/saves/pmdsky.us.srm exists)
    PYTHONPATH=src python3 -m probe boot:2700 tap:START:10:360 tap:START:10:480 cap:menu
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from emulator import Emulator
from environment.game_state import GameStateReader
from rl.emulator_macros import (
    EXPLORE_GAP,
    EXPLORE_PRESS,
    POST_LOAD_FRAMES,
    detect_dialogue,
    dialogue_stats,
    frame_summary,
    load_battery_file,
    load_state_file,
    save_state_file,
    tap,
)
from rl.lock import agent_lock
from rl.paths import battery_srm, pick_core, pick_rom, save_dir, scr_dir

OUT = scr_dir()


class ProbeSession:
    """One emulator session — same stack as run_train / verify_state / pmd_watch."""

    def __init__(self, rom_path: str | None = None, core_path: str | None = None) -> None:
        sdir = save_dir()
        self._emu = Emulator(
            rom_path=rom_path or pick_rom(),
            core_path=core_path or pick_core(),
            quiet_logs=True,
            save_dir=sdir if sdir.is_dir() else None,
        )
        self._emu.__enter__()
        self.frame_count = 0
        self._reader: GameStateReader | None = None
        self._battery_loaded = False

    @property
    def emu(self) -> Emulator:
        return self._emu

    def reader(self) -> GameStateReader:
        if self._reader is None:
            self._reader = GameStateReader(self._emu.memory)
        return self._reader

    def run(self, n: int) -> None:
        # chunk boot frames for long intros
        step = 60
        left = n
        while left > 0:
            chunk = min(step, left)
            self._emu.run_frames(chunk)
            self.frame_count += chunk
            self.maybe_live()
            left -= chunk

    def inject_battery(self) -> None:
        """Load the 100% .srm once, before intro frames. skipped on load:."""
        if self._battery_loaded:
            return
        path = battery_srm()
        if path is None:
            return
        n = load_battery_file(self._emu, path)
        self._battery_loaded = True
        print(f"[probe] battery {path.name} ({n} bytes)")

    def close(self) -> None:
        self._emu.close()
        self._reader = None

    def ram_line(self) -> str:
        s = self.reader().read_state()
        parts = [
            f"leader=({s.leader_x},{s.leader_y}) facing={s.facing}",
            f"hp={s.hp}/{s.max_hp} belly={s.belly}/{s.max_belly}",
            f"money={s.money} bag={s.bag_count}",
            f"stairs=({s.stairs_x},{s.stairs_y}) d={s.stairs_dist}",
            f"enemy={s.enemy_count} hp={s.enemy_hp} dist={s.enemy_dist}",
            f"items={s.item_count}",
        ]
        if s.item_count:
            parts.append(f"item=({s.item_x},{s.item_y}) id={s.item_id} qty={s.item_qty}")
        return " ".join(parts)


def _state_path(name: str) -> Path:
    p = Path(name)
    if p.suffix != ".state":
        p = OUT / f"{name}.state"
    return p


def _png_path(name: str) -> Path:
    p = Path(name)
    if p.suffix != ".png":
        p = OUT / f"{name}.png"
    return p


def run_op(session: ProbeSession, op: str, rest: list[str]) -> None:
    emu = session.emu
    if op == "boot":
        n = int(rest[0])
        session.inject_battery()
        session.run(n)
        print(f"[probe] boot {n}: frame={session.frame_count}")
    elif op == "wait":
        n = int(rest[0])
        session.run(n)
        print(f"[probe] wait {n}")
    elif op == "tap":
        b, held, aft = rest[0], int(rest[1]), int(rest[2])
        session.frame_count += tap(emu, b, hold=held, gap=aft)
        session.maybe_live()
        print(f"[probe] tap {b} held {held} + {aft}")
    elif op == "mash":
        b = rest[0]
        presses, gap, capevery = int(rest[1]), int(rest[2]), int(rest[3])
        for i in range(presses):
            session.frame_count += tap(emu, b, hold=EXPLORE_PRESS, gap=gap)
            if capevery and (i + 1) % capevery == 0:
                img = emu.frame_image()
                if img is not None:
                    img.save(OUT / f"mash_{b}_{i + 1:03d}.png")
        print(f"[probe] mashed {b} x{presses}")
    elif op == "hold":
        emu.gamepad.press(rest[0])
        print(f"[probe] hold {rest[0]}")
    elif op == "release":
        emu.gamepad.release(rest[0])
        print(f"[probe] release {rest[0]}")
    elif op == "cap":
        img = emu.frame_image()
        path = _png_path(rest[0])
        if img is not None:
            img.save(path)
        print(f"[probe] cap {path.name} -> {frame_summary(img)}")
    elif op == "save":
        path = _state_path(rest[0])
        nbytes = save_state_file(emu, path)
        print(f"[probe] saved {path.name} ({nbytes} bytes)")
    elif op == "load":
        path = _state_path(rest[0])
        ok = load_state_file(emu, path)
        session._reader = GameStateReader(emu.memory)
        session.frame_count += POST_LOAD_FRAMES
        print(f"[probe] loaded {path.name} ok={ok}")
    elif op == "touch":
        fx, fy, hold = int(rest[0]), int(rest[1]), int(rest[2])
        g = emu.gamepad
        g.touch_fb(fx, fy)
        session.run(hold)
        g.release_touch()
        session.run(10)
        print(f"[probe] touch ({fx},{fy}) held {hold}")
    elif op == "explore":
        n = int(rest[0])
        seed = int(rest[1]) if len(rest) > 1 else 42
        rng = random.Random(seed)
        dlg_btn = ("A", "A", "A", "A", "UP", "UP", "DOWN", "B")
        ctl_btn = ("RIGHT", "RIGHT", "RIGHT", "RIGHT", "UP", "DOWN", "LEFT", "A", "A", "B")
        for i in range(n):
            img = emu.frame_image()
            btn = rng.choice(dlg_btn if detect_dialogue(img) else ctl_btn)
            session.frame_count += tap(emu, btn, hold=EXPLORE_PRESS, gap=EXPLORE_GAP)
            if (i + 1) % 60 == 0:
                path = OUT / f"exp_{i + 1:04d}.state"
                nbytes = save_state_file(emu, path)
                img = emu.frame_image()
                print(
                    f"[probe] explore {i + 1}/{n}: saved {path.name} "
                    f"({nbytes} bytes) {frame_summary(img)}"
                )
        print(f"[probe] explore done ({n} decisions, seed {seed})")
    elif op == "dlg":
        dark, bright, is_dlg = dialogue_stats(emu.frame_image())
        print(
            f"[probe] dlg dark={dark:.2f} bright={bright:.2f} dialogue={is_dlg}"
        )
    elif op == "ram":
        print(f"[probe] {session.ram_line()}")
    elif op == "desc":
        print(f"[probe] {frame_summary(emu.frame_image())}")
    elif op == "live":
        raise SystemExit(
            "'live' removed — use dev/play.py or run_train --render"
        )
    else:
        print(f"[probe] unknown op {op}")


def main() -> int:
    from rl.render import reject_deprecated_live_view

    reject_deprecated_live_view()
    steps = sys.argv[1:]
    if not steps:
        print(__doc__)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    with agent_lock():
        session = ProbeSession()
        try:
            print("[probe] emulator ready (rom loaded; no auto-boot — use boot: or load:)")
            for step in steps:
                op, *rest = step.split(":")
                run_op(session, op, rest)
        finally:
            session.close()
    print("[probe] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
