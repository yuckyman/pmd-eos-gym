"""Shared emulator input macros — probe, pmd_watch, DungeonEnv, Pi deploy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from emulator import Emulator

MOVE_HOLD = 5
MOVE_GAP = 30
MOVE_SETTLE = 100
TURN_START_HOLD = 8
TURN_DIR_HOLD = 8
TURN_SETTLE = 20
ACTION_REPEAT = 16
SETTLE_FRAMES = 12
POST_LOAD_FRAMES = 8
DIR_BTN = ("DOWN", "RIGHT", "UP", "LEFT")

# pmd_watch explore cadence: short press + gap between decisions
EXPLORE_PRESS = 6
EXPLORE_GAP = 24


def tap(emu: Emulator, btn: str, hold: int = 8, gap: int = 15) -> int:
    """Press a button; return total frames advanced."""
    g = emu.gamepad
    g.press(btn)
    emu.run_frames(hold)
    g.release_all()
    emu.run_frames(gap)
    return hold + gap


def tap_b(emu: Emulator, count: int = 3, hold: int = 8, gap: int = 15) -> int:
    total = 0
    for _ in range(count):
        total += tap(emu, "B", hold=hold, gap=gap)
    return total


def tap_ab(emu: Emulator, hold: int = 90, gap: int = 24) -> int:
    """Wait in place (A+B). Passes a turn — HP regen and enemy movement."""
    g = emu.gamepad
    g.press("A", "B")
    emu.run_frames(hold)
    g.release_all()
    emu.run_frames(gap)
    return hold + gap


def dismiss_messages(
    emu: Emulator,
    reader,
    *,
    wait_spawn_frames: int = 0,
    max_taps: int = 24,
    tap_fn=None,
) -> int:
    """A once per open textbox. Never taps when the UI is idle.

    ``max_taps`` is only a runaway guard. After a kill, pass
    ``wait_spawn_frames`` so a late-spawning level-up window is still seen.
    Alert-box log lines auto-close — we wait those out, we don't mash A.
    """
    do_tap = tap_fn or (lambda: tap(emu, "A", hold=8, gap=16))
    waited = 0
    while wait_spawn_frames > 0 and waited < wait_spawn_frames:
        if reader.dialogue_open():
            break
        emu.run_frames(8)
        waited += 8
    taps = 0
    while taps < max_taps and reader.dialogue_open():
        do_tap()
        taps += 1
        emu.run_frames(8)
        if not reader.dialogue_open():
            emu.run_frames(12)
            if not reader.dialogue_open():
                break
    if wait_spawn_frames and hasattr(reader, "alert_busy"):
        idle = 0
        while idle < 240 and reader.alert_busy() and not reader.dialogue_open():
            emu.run_frames(8)
            idle += 8
    return taps


def use_move1(emu: Emulator) -> int:
    """Named MOVE1 via X×4 (cursor assumed at slot 1). Then settle.

    Explore / CombatEnv should not call this — use CombatPolicy so 0-PP
    slots are masked and regular attack is A / bump.
    """
    total = 0
    for _ in range(4):
        total += tap(emu, "X", hold=MOVE_HOLD, gap=MOVE_GAP)
    emu.run_frames(MOVE_SETTLE)
    return total + MOVE_SETTLE


def press_dir(
    emu: Emulator,
    btn: str,
    action_repeat: int = ACTION_REPEAT,
    settle_frames: int = SETTLE_FRAMES,
) -> int:
    g = emu.gamepad
    g.press(btn)
    emu.run_frames(action_repeat)
    g.release_all()
    emu.run_frames(settle_frames)
    return action_repeat + settle_frames


def load_state_file(
    emu: Emulator,
    path: Path,
    post_frames: int = POST_LOAD_FRAMES,
) -> bool:
    ok = emu.load_state(path.read_bytes())
    if ok:
        emu.run_frames(post_frames)
    return ok


def load_battery_file(emu: Emulator, path: Path) -> int:
    """Inject cartridge SRAM (libretro SAVE_RAM). Call before boot frames."""
    return emu.load_battery_save(path.read_bytes())


def save_state_file(emu: Emulator, path: Path) -> int:
    st = emu.save_state()
    path.write_bytes(st or b"")
    return len(st or b"")


def frame_summary(img) -> str:
    if img is None:
        return "no-frame"
    if isinstance(img, Image.Image):
        img = img.convert("RGB")
        a = np.asarray(img).astype(int)
        w, h = img.size
    else:
        a = np.asarray(img).astype(int)
        h, w = a.shape[:2]
    return (
        f"{w}x{h} mean=({a[..., 0].mean():.0f},{a[..., 1].mean():.0f},"
        f"{a[..., 2].mean():.0f}) std={a.std():.1f}"
    )


def detect_dialogue(img: Image.Image | None) -> bool:
    """Heuristic: dialogue box in the bottom ~25% of the stacked framebuffer."""
    if img is None:
        return False
    band = np.asarray(img.convert("RGB")).astype(int)[300:, :, :]
    dark = (band.mean(axis=2) < 70).mean() > 0.30
    bright = (band.mean(axis=2) > 180).mean() > 0.01
    return bool(dark and bright)


def dialogue_stats(img: Image.Image | None) -> tuple[float, float, bool]:
    if img is None:
        return 0.0, 0.0, False
    a = np.asarray(img.convert("RGB")).astype(int)
    band = a[300:, :, :]
    dark = float((band.mean(axis=2) < 70).mean())
    bright = float((band.mean(axis=2) > 180).mean())
    return dark, bright, dark > 0.30 and bright > 0.01
