"""Unified RL training entrypoint.

    PYTHONPATH=src:dev python3 -m run_train --task loot
    PYTHONPATH=src:dev python3 -m run_train --task combat --episodes 60 --render
    PYTHONPATH=src:dev python3 -m run_train --task maze --budget-min 25
    PYTHONPATH=src:dev python3 -m run_train --task stairs --episodes 120

Live watch: --render opens an SDL window (libretro blit). Kitty/herdr opt-in.

    PYTHONPATH=src python3 -m run_train --task combat --episodes 60 --render
    PYTHONPATH=src:dev python3 -m run_train --task loot --render --engine ghostty
    PYTHONPATH=src:dev python3 -m run_train --task stairs --render --engine herdr --pane wE:p21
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
    ap = argparse.ArgumentParser(description="Train RL on a PMD micro-task or maze.")
    ap.add_argument(
        "--task",
        choices=sorted(TASKS),
        required=True,
        help="stairs | maze | combat | loot",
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
    ap.add_argument("--max-steps", type=int, default=None,
                    help="per-episode step cap (stairs default 200)")
    ap.add_argument("--baselines", type=int, default=None,
                    help="random baseline episodes before Q (stairs default 3)")
    args = ap.parse_args(argv)
    reject_deprecated_live_view()
    engine = "sdl" if args.engine == "auto" else args.engine

    if args.render and maybe_spawn_ghostty_for_render(
        sys.argv[1:], engine, module="run_train", title="pmd-train",
    ):
        return 0

    # Ghostty child: stderr is the same pty as the RGB stream unless we
    # peel it off before the first print (spawn also 2>> render_child.log).
    if args.render and os.environ.get("PMD_RENDER_CHILD") == "1":
        from rl.render import detach_stderr_from_tty

        detach_stderr_from_tty(Path("tests/rl") / f"{args.task}_run.log")

    meta = TASKS[args.task]
    if args.episodes is None:
        args.episodes = meta["default_episodes"]
    state_path = args.state or meta["default_state"]
    rom, core = pick_rom(), pick_core()

    if meta["kind"] == "maze":
        import run_maze  # noqa: WPS433 — sibling module under src/

        return run_maze.main()

    log_path = Path("tests/rl") / f"{args.task}_run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "a", buffering=1)

    def log(line: str) -> None:
        # stdout is the kitty-graphics tty when --render ghostty; keep it clean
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
    if term_video and meta["kind"] != "stairs":
        renderer = make_stream_renderer(
            RenderMode.BARE,
            pane=args.pane,
            engine=engine,
        )
    elif args.render and engine == "sdl":
        view = SdlView.open("pmd-train")

    try:
        with agent_lock():
            if meta["kind"] == "micro":
                env = meta["env_cls"](state_path=state_path, rom_path=rom, core_path=core)
                if renderer is not None:
                    env.set_stream_renderer(renderer)
                if view is not None:
                    env.set_view(view)
                import numpy as np

                rng = np.random.default_rng(args.seed)
                try:
                    if args.task == "combat":
                        rc = train_combat(env, args, rng, renderer, log)
                    else:
                        rc = train_loot(env, args, rng, renderer, log)
                finally:
                    env.close()
                return rc

            if meta["kind"] == "stairs":
                import numpy as np

                from rl.env import MAX_STEPS, ReachStairsEnv
                from rl.train_stairs import TabularQ, train_stairs

                env = ReachStairsEnv(state_path=state_path, rom_path=rom, core_path=core)
                if args.speed:
                    env.set_speed(args.speed)
                if view is not None:
                    env.set_view(view)
                agent = TabularQ()
                rng = np.random.default_rng(args.seed)

                max_steps = args.max_steps if args.max_steps is not None else MAX_STEPS
                n_baseline = args.baselines if args.baselines is not None else 3
                log(f"speed={args.speed or 'uncapped'} max_steps={max_steps} baselines={n_baseline}")

                stairs_renderer = make_stream_renderer(
                    RenderMode.BARE if term_video else RenderMode.NONE,
                    pane=args.pane,
                    engine=engine if term_video else "auto",
                    log_path=str(log_path),
                )
                if term_video:
                    env.set_stream_renderer(stairs_renderer)
                try:
                    train_stairs(
                        env,
                        agent,
                        rng,
                        episode_count=args.episodes,
                        renderer=stairs_renderer,
                        t_start=time.time(),
                        max_steps=max_steps,
                        n_baseline=n_baseline,
                    )
                finally:
                    stairs_renderer.close()
                    env.close()
                return 0

            log(f"unknown task kind {meta['kind']}")
            return 2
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
