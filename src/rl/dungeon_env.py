"""Canonical savestate-backed RL environment base.

All dungeon micro-tasks (maze, combat, loot, reach-stairs) share one emulator
session per process, load_state reset, combat macros, and optional RGB stream
publishing via :class:`rl.render.Renderer`. Task-specific reward/observation live
in subclasses.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from emulator import Emulator
from environment.game_state import GameStateReader
from rl.emulator_macros import (
    ACTION_REPEAT,
    DIR_BTN,
    MOVE_GAP,
    MOVE_HOLD,
    MOVE_SETTLE,
    POST_LOAD_FRAMES,
    SETTLE_FRAMES,
    TURN_DIR_HOLD,
    TURN_START_HOLD,
    TURN_SETTLE,
    load_state_file,
    press_dir as macro_press_dir,
    tap as macro_tap,
    tap_b as macro_tap_b,
)

MOVES_COUNT = 4
MOVE_ACTION_BASE = 4
TURN_ACTION_BASE = 8
TURN_ACTION_DIR = (2, 0, 3, 1)  # TURN_UP/DOWN/LEFT/RIGHT -> dir index


class DungeonEnv:
    """Gym-ish base: one emulator, savestate reset, shared input macros."""

    def __init__(
        self,
        state_path: str | Path,
        rom_path: str = "/app/roms/pmdsky.us.nds",
        core_path: str = "/opt/cores/melondsds_libretro.so",
        action_repeat: int = ACTION_REPEAT,
        settle_frames: int = SETTLE_FRAMES,
        post_load_frames: int = POST_LOAD_FRAMES,
    ) -> None:
        self.state_path = Path(state_path)
        self.action_repeat = int(action_repeat)
        self.settle_frames = int(settle_frames)
        self.post_load_frames = int(post_load_frames)
        self._rom = rom_path
        self._core = core_path
        self._emu: Emulator | None = None
        self._reader: GameStateReader | None = None
        self.steps = 0
        self._move_cursor = 0
        self._fainted: set[int] = set()
        self._kills = 0
        self._speed: float | None = None
        self._stream_renderer = None
        self._view = None

    # -- lifecycle -----------------------------------------------------

    def reset(self):
        self._ensure_emu()
        self._load_savestate()
        self._reader = GameStateReader(self._emu.memory)
        self.steps = 0
        self._move_cursor = 0
        self._fainted = set()
        self._kills = 0
        self._episode_init()
        self._after_load()
        self._maybe_publish()
        return self._observe()

    def _after_load(self) -> None:
        """Subclass hook: scripted kicks after savestate load (before observe)."""

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
            self._reader = None

    def _ensure_emu(self) -> None:
        if self._emu is not None:
            return
        emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
        emu.__enter__()
        if self._speed:
            emu.set_speed(self._speed)
        if self._view is not None:
            emu.attach_view(self._view)
        self._emu = emu

    def set_speed(self, speed: float | None) -> None:
        """1.0 = DS realtime. Applied on the live emulator (and later _ensure_emu)."""
        self._speed = speed if speed and speed > 0 else None
        if self._emu is not None:
            self._emu.set_speed(self._speed)

    def set_stream_renderer(self, renderer) -> None:
        """Attach a stream renderer (Ghostty RGB, or herdr if opted in)."""
        self._stream_renderer = renderer

    def set_view(self, view) -> None:
        """Attach an SDL window. Present happens inside ``run_frames``."""
        self._view = view
        if self._emu is not None:
            self._emu.attach_view(view)

    def _load_savestate(self) -> None:
        load_state_file(self._emu, self.state_path, self.post_load_frames)

    def _episode_init(self) -> None:
        """Subclass hook: per-episode counters after savestate load."""

    def _observe(self):
        raise NotImplementedError

    # -- input macros --------------------------------------------------

    def tap(self, btn: str, hold: int = 8, gap: int = 15) -> None:
        macro_tap(self._emu, btn, hold=hold, gap=gap)

    def tap_b(self, count: int = 3, hold: int = 8, gap: int = 15) -> None:
        macro_tap_b(self._emu, count=count, hold=hold, gap=gap)

    def press_dir(self, btn: str) -> None:
        macro_press_dir(
            self._emu,
            btn,
            action_repeat=self.action_repeat,
            settle_frames=self.settle_frames,
        )

    def turn_to(self, d: int) -> None:
        """Face direction index d (DOWN=0 RIGHT=1 UP=2 LEFT=3) without moving."""
        g = self._emu.gamepad
        g.press("START")
        self._emu.run_frames(TURN_START_HOLD)
        g.press(DIR_BTN[d])
        self._emu.run_frames(TURN_DIR_HOLD)
        g.release_all()

    def use_move(self, n: int) -> None:
        """Use move index n (0..3) via the X-menu. No-op if missing or 0 PP."""
        state = self._reader.read_state()
        if n < 0 or n >= MOVES_COUNT:
            return
        if not state.move_usable[n]:
            return
        n_existing = sum(1 for mid in state.move_ids if mid != 0)
        if n_existing == 0 or n >= n_existing:
            return
        g = self._emu.gamepad

        def tap(btn: str) -> None:
            g.press(btn)
            self._emu.run_frames(MOVE_HOLD)
            g.release_all()
            self._emu.run_frames(MOVE_GAP)

        ndowns = (n - self._move_cursor) % n_existing
        tap("X")
        tap("X")
        for _ in range(ndowns):
            tap("DOWN")
        tap("X")
        tap("X")
        self._move_cursor = n

    def settle_move_animation(self, detect_kills: bool = True) -> int:
        """Wait out a move animation; optionally sample kills during settle."""
        kills = 0
        chunk = 12
        for _ in range(MOVE_SETTLE // chunk):
            self._emu.run_frames(chunk)
            if detect_kills:
                kills += self.detect_kills(self._reader.enemies())
        self._emu.run_frames(MOVE_SETTLE % chunk)
        return kills

    def detect_kills(self, scan) -> int:
        """Credit kills for enemy entities with hp<=0 not yet credited."""
        new = 0
        for addr, hp, _x, _y in scan:
            if hp <= 0 and addr not in self._fainted:
                self._fainted.add(addr)
                new += 1
        self._kills += new
        return new

    # -- observation / stream render -----------------------------------

    def frame(self) -> Image.Image | None:
        return self._emu.frame_image() if self._emu else None

    def _maybe_publish(self) -> None:
        r = self._stream_renderer
        if r is None:
            return
        img = self.frame()
        if img is not None:
            r.frame(img)

    @property
    def reader(self) -> GameStateReader:
        if self._reader is None:
            raise RuntimeError("call reset() first")
        return self._reader

    @property
    def memory(self):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        return self._emu.memory
