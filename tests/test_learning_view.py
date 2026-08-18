"""Learning telemetry JSON and dashboard rendering — no emulator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rl.learning_view import LearningTelemetry, render_dashboard


class _Snapshot:
    def __init__(self, data):
        self.data = data

    def snapshot(self):
        return self.data


def test_atomic_telemetry_snapshot() -> None:
    frontier = _Snapshot(
        {
            "feature_names": ["bias"],
            "weights": [1.25],
            "initial_weights": [0.0],
            "updates": 3,
            "decisions": 4,
            "epsilon": 0.1,
            "last_delta": 0.5,
            "last_return": 2.0,
        }
    )
    combat = _Snapshot(
        {
            "action_names": ["A"],
            "q_row": [2.5],
            "updates": 7,
            "state": 12,
            "action": 0,
            "action_name": "A",
            "reward": 3.0,
            "delta": 1.0,
            "state_visits": 2,
        }
    )
    state = SimpleNamespace(floor=2, hp=20, leader_x=5, leader_y=11)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "live.json"
        LearningTelemetry(path).publish(
            frontier, combat, state, step=42, event="combat", goal=(7, 9),
        )
        data = json.loads(path.read_text())
        assert data["floor"] == 2
        assert data["frontier"]["weights"] == [1.25]
        assert data["combat"]["action_name"] == "A"
        assert not path.with_suffix(".json.tmp").exists()


def test_dashboard_is_rgb_and_nonempty() -> None:
    waiting = render_dashboard(None)
    assert waiting.shape == (650, 900, 3)
    assert waiting.dtype == np.uint8
    assert int(waiting.max()) > int(waiting.min())


if __name__ == "__main__":
    test_atomic_telemetry_snapshot()
    test_dashboard_is_rgb_and_nonempty()
    print("test_learning_view: ok")
