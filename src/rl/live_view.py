"""Live frame file for a Ghostty pmd_watch viewer.

Tests that own the emulator write tests/rl/live_frame.png; a pmd_watch
--follow-frame instance (no emulator, no lock) displays it. Set
PMD_LIVE_VIEW=0 to disable writes (Pi / headless).
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FRAME = _ROOT / "tests" / "rl" / "live_frame.png"


def frame_path() -> Path:
    override = os.environ.get("PMD_LIVE_FRAME")
    return Path(override) if override else DEFAULT_FRAME


def enabled() -> bool:
    return os.environ.get("PMD_LIVE_VIEW", "1") not in ("0", "off", "false")


def publish_frame(pil) -> None:
    """Atomically write a PIL image for --follow-frame. Best-effort."""
    if not enabled() or pil is None:
        return
    try:
        path = frame_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pil.save(tmp, format="PNG", compress_level=0)
        tmp.replace(path)
    except Exception:
        pass


def publish_env(env) -> None:
    """Publish env.frame() / env.frame_image() if either exists."""
    fn = getattr(env, "frame", None) or getattr(env, "frame_image", None)
    if not callable(fn):
        return
    try:
        publish_frame(fn())
    except Exception:
        pass
