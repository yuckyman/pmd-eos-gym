"""Live SDL dashboard for frontier and combat learning.

The emulator writes a tiny JSON snapshot.  This module runs in a separate
process so its SDL event queue and window lifecycle cannot interfere with the
game window.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emulator import SdlView

WIDTH = 900
HEIGHT = 650
DEFAULT_PATH = Path("tests/rl/learning_live.json")
LOG_PATH = Path("tests/rl/learning_view.log")

BG = (13, 17, 23)
PANEL = (24, 30, 39)
GRID = (49, 60, 75)
TEXT = (225, 232, 240)
MUTED = (139, 152, 169)
CYAN = (66, 211, 220)
GREEN = (91, 214, 132)
RED = (245, 105, 118)
YELLOW = (246, 196, 83)


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSansMono.ttf", size)
    except OSError:
        return ImageFont.load_default()


FONT = _font(15)
SMALL = _font(12)
TITLE = _font(22)


class LearningTelemetry:
    """Atomic JSON snapshots consumed by the dashboard process."""

    def __init__(self, path: str | Path = DEFAULT_PATH) -> None:
        self.path = Path(path)

    def publish(
        self,
        frontier,
        combat,
        state,
        *,
        step: int,
        event: str,
        goal: tuple[int, int] | None,
    ) -> None:
        data = {
            "time": time.time(),
            "step": int(step),
            "event": event,
            "floor": int(getattr(state, "floor", 0) or 0),
            "hp": getattr(state, "hp", None),
            "position": [
                int(getattr(state, "leader_x", 0)),
                int(getattr(state, "leader_y", 0)),
            ],
            "goal": list(goal) if goal is not None else None,
            "frontier": frontier.snapshot(),
            "combat": combat.snapshot(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        os.replace(tmp, self.path)


class LearningWindowProcess:
    def __init__(self, process: subprocess.Popen, log_fh) -> None:
        self.process = process
        self._log_fh = log_fh

    @classmethod
    def spawn(cls, path: str | Path = DEFAULT_PATH) -> "LearningWindowProcess":
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_fh = LOG_PATH.open("ab")
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "rl.learning_view",
                "--follow",
                str(path),
            ],
            stdout=log_fh,
            stderr=log_fh,
        )
        return cls(process, log_fh)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self._log_fh.close()


def _value_bar(draw, box, value: float, scale: float, color) -> None:
    x0, y0, x1, y1 = box
    mid = (x0 + x1) // 2
    draw.line((mid, y0, mid, y1), fill=GRID)
    amount = int((x1 - x0) * 0.48 * min(1.0, abs(value) / max(scale, 1e-9)))
    if value >= 0:
        draw.rectangle((mid, y0 + 2, mid + amount, y1 - 2), fill=color)
    else:
        draw.rectangle((mid - amount, y0 + 2, mid, y1 - 2), fill=RED)


def render_dashboard(data: dict | None) -> np.ndarray:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), "PMD // LIVE LEARNING", font=TITLE, fill=TEXT)
    if not data:
        draw.text((24, 58), "waiting for the first Q update...", font=FONT, fill=MUTED)
        return np.asarray(image)

    age = max(0.0, time.time() - float(data.get("time", 0)))
    goal = data.get("goal")
    status = (
        f"F{data.get('floor', 0)}  step {data.get('step', 0)}  "
        f"hp {data.get('hp', '-')}  pos {tuple(data.get('position', []))}  "
        f"goal {tuple(goal) if goal else '-'}"
    )
    draw.text((24, 52), status, font=FONT, fill=CYAN)
    draw.text(
        (24, 76),
        f"{data.get('event', '')}  snapshot {age:0.1f}s ago",
        font=SMALL,
        fill=MUTED,
    )

    frontier = data.get("frontier", {})
    combat = data.get("combat", {})
    draw.rounded_rectangle((18, 105, 440, 625), radius=10, fill=PANEL)
    draw.rounded_rectangle((456, 105, 882, 625), radius=10, fill=PANEL)

    draw.text((36, 122), "FRONTIER LINEAR Q", font=FONT, fill=YELLOW)
    draw.text(
        (36, 146),
        f"updates {frontier.get('updates', 0)}   decisions {frontier.get('decisions', 0)}"
        f"   eps {frontier.get('epsilon', 0):.2f}",
        font=SMALL,
        fill=MUTED,
    )
    draw.text(
        (36, 166),
        f"TD delta {frontier.get('last_delta', 0):+.3f}   "
        f"return {frontier.get('last_return', 0):+.3f}",
        font=SMALL,
        fill=MUTED,
    )
    names = frontier.get("feature_names", [])
    weights = frontier.get("weights", [])
    initial = frontier.get("initial_weights", [])
    scale = max([abs(float(v)) for v in weights] + [1.0])
    for i, (name, value) in enumerate(zip(names, weights)):
        y = 202 + i * 48
        delta = float(value) - float(initial[i] if i < len(initial) else 0)
        draw.text((36, y), f"{name:<16} {value:+7.3f}", font=SMALL, fill=TEXT)
        draw.text((347, y), f"d{delta:+.2f}", font=SMALL, fill=MUTED)
        _value_bar(draw, (36, y + 18, 414, y + 32), float(value), scale, GREEN)

    draw.text((474, 122), "COMBAT TABULAR Q // ACTIVE STATE", font=FONT, fill=YELLOW)
    draw.text(
        (474, 146),
        f"updates {combat.get('updates', 0)}   state {combat.get('state', -1)}"
        f"   visits {combat.get('state_visits', 0)}",
        font=SMALL,
        fill=MUTED,
    )
    draw.text(
        (474, 166),
        f"last {combat.get('action_name', '-')}   reward {combat.get('reward', 0):+.2f}"
        f"   TD delta {combat.get('delta', 0):+.3f}",
        font=SMALL,
        fill=MUTED,
    )
    actions = combat.get("action_names", [])
    q_row = combat.get("q_row", [])
    q_scale = max([abs(float(v)) for v in q_row] + [1.0])
    for i, (name, value) in enumerate(zip(actions, q_row)):
        y = 198 + i * 29
        active = i == int(combat.get("action", -1))
        color = CYAN if active else TEXT
        draw.text((474, y), f"{name:<10} {value:+7.3f}", font=SMALL, fill=color)
        _value_bar(draw, (630, y + 2, 858, y + 16), float(value), q_scale, CYAN)

    return np.asarray(image)


def _read_snapshot(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def follow(path: Path) -> int:
    view = SdlView.open("pmd-learning", vsync=False, size=(WIDTH, HEIGHT))
    if view is None:
        return 2
    data = None
    mtime = -1
    try:
        while not view.closed:
            try:
                stamp = path.stat().st_mtime_ns
            except OSError:
                stamp = -1
            if stamp != mtime:
                mtime = stamp
                data = _read_snapshot(path)
            view.present(render_dashboard(data))
            time.sleep(0.08)
    finally:
        view.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    return follow(args.follow)


if __name__ == "__main__":
    raise SystemExit(main())
