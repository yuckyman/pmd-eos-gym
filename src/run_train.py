"""Unified RL training entrypoint.

    PYTHONPATH=src python3 -m run_train --task loot
    PYTHONPATH=src python3 -m run_train --task combat --episodes 60 --render

Live watch: --render opens an SDL window (libretro blit). Kitty/herdr opt-in.

    PYTHONPATH=src python3 -m run_train --task combat --episodes 60 --render
    PYTHONPATH=src:dev python3 -m run_train --task loot --render --engine ghostty
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from emulator import SdlView, ViewClosed
from rl.lock import LockHeld, agent_lock
from rl.paths import pick_core, pick_rom
from rl.render import (
    make_stream_renderer,
    maybe_spawn_ghostty_for_render,
    reject_deprecated_live_view,
)
from rl.tasks import TASKS
from rl.train_micro import train_combat, train_loot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train RL on a PMD combat or loot micro-task.")
    ap.add_argument(
        "--task",
        choices=sorted(TASKS),
        required=True,
        help="combat | loot",
    )
    ap.add_argument("--state", help="savestate path (default per task)")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--budget-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--render",
        action="store_true",
        help="open an SDL window (default) or terminal video with --engine ghostty|herdr",
    )
    ap.add_argument(
        "--engine",
        choices=["auto", "sdl", "ghostty", "herdr"],
        default="auto",
        help="watch backend: auto/sdl = OS window; ghostty/herdr = terminal",
    )
    ap.add_argument(
        "--pane",
        default=None,
        help="herdr pane id (only with --engine herdr)",
    )
    ap.add_argument("--speed", type=float, default=0.0,
                    help="emulator speed: 1 = DS realtime, 0 = uncapped (default)")
    args = ap.parse_args(argv)
    reject_deprecated_live_view()
    engine = "sdl" if args.engine == "auto" else args.engine

    if args.render and maybe_spawn_ghostty_for_render(
        sys.argv[1:], engine, module="run_train", title="pmd-train",
    ):
        return 0

    if args.render and os.environ.get("PMD_RENDER_CHILD") == "1":
        from rl.render import detach_stderr_from_tty

        detach_stderr_from_tty(Path("tests/rl") / f"{args.task}_run.log")

    meta = TASKS[args.task]
    if args.episodes is None:
        args.episodes = meta["default_episodes"]
    state_path = args.state or meta["default_state"]
    rom, core = pick_rom(), pick_core()

    log_path = Path("tests/rl") / f"{args.task}_run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "a", buffering=1)

    def log(line: str) -> None:
        print(line, flush=True, file=sys.stderr)
        fh.write(line + "\n")
        fh.flush()

    log(
        f"\n===== {args.task} run {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"({meta['title']}) ====="
    )
    log(f"state={state_path} episodes={args.episodes} budget={args.budget_min or '—'}min")

    from rl.render import RenderMode

    renderer = None
    view = None
    term_video = args.render and engine in ("ghostty", "herdr")
    if term_video:
        renderer = make_stream_renderer(
            RenderMode.BARE,
            pane=args.pane,
            engine=engine,
        )
    elif args.render and engine == "sdl":
        view = SdlView.open("pmd-train")

    try:
        with agent_lock():
            env = meta["env_cls"](state_path=state_path, rom_path=rom, core_path=core)
            if args.speed:
                env.set_speed(args.speed)
            if renderer is not None:
                env.set_stream_renderer(renderer)
            if view is not None:
                env.set_view(view)
            import numpy as np

            rng = np.random.default_rng(args.seed)
            try:
                if args.task == "combat":
                    return train_combat(env, args, rng, renderer, log)
                return train_loot(env, args, rng, renderer, log)
            finally:
                env.close()
    except ViewClosed:
        print("[run_train] sdl window closed", file=sys.stderr)
        return 0
    except LockHeld as e:
        print(f"[run_train] {e}", file=sys.stderr)
        return 2
    finally:
        if renderer is not None:
            renderer.close()
        if view is not None:
            view.close()
        fh.close()


if __name__ == "__main__":
    sys.exit(main())
