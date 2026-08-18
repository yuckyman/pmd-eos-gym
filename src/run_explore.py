"""Explore a dungeon with frontier-until-revealed, then BFS to the stairs.

SDL window is the default watch path (libretro buffer blit). Kitty/herdr
are opt-in.

    PYTHONPATH=src python3 -m run_explore
    PYTHONPATH=src python3 -m run_explore tests/scr/play_1786981745.state
    PYTHONPATH=src:dev python3 -m run_explore --engine ghostty
    PYTHONPATH=src:dev python3 -m run_explore --engine herdr --pane wE:p21
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "dev")

from agents.combat import (
    CombatPolicy,
    HEAL_PER_HP,
    MOVE_ACTION_BASE,
    TURN_ACTION_BASE,
    combat_state_index_from_state,
    combat_step_reward,
    defeated_enemy_tiles,
    legal_actions,
    pick_primary_kill,
    tiebreak_tile,
)
from agents.heuristic import FrontierExplorer, revealed_stairs_xy
from emulator import Emulator, SdlView, ViewClosed
from environment.game_state import GameStateReader
from rl.emulator_macros import (
    ACTION_REPEAT,
    SETTLE_FRAMES,
    dismiss_messages,
    tap,
    tap_ab,
    tap_b,
)
from rl.lock import LockHeld, agent_lock
from rl.learning_view import (
    DEFAULT_PATH as LEARNING_LIVE_PATH,
    LearningTelemetry,
    LearningWindowProcess,
)
from rl.paths import pick_core, pick_rom
from rl.render import (
    RenderMode,
    detach_stderr_from_tty,
    make_stream_renderer,
    maybe_spawn_ghostty_for_render,
    reject_deprecated_live_view,
)

LOG = Path("tests/rl/explore.log")
CHILD_LOG = Path("tests/rl/render_child.log")
MODAL_THRESHOLD = 4  # failed moves in a row → mash B (same as MazeEnv)
DESCEND_WAIT = 200
DEFAULT_UNTIL_FLOOR = 2  # 0 = keep climbing until faint / max-steps


def adjacent_enemy_tiles(reader, state=None) -> set[tuple[int, int]]:
    if state is None:
        state = reader.read_state()
    lx, ly = state.leader_x, state.leader_y
    out: set[tuple[int, int]] = set()
    for _addr, hp, x, y in reader.enemies():
        if hp <= 0:
            continue
        if abs(x - lx) + abs(y - ly) == 1:
            out.add((x, y))
    return out


def want_heal_wait(s, rng: random.Random, args, repeat_foe_bouts: int) -> bool:
    if not args.heal or not s.valid or s.enemy_adjacent:
        return False
    if s.stairs_dist == 0 or s.stepped_on_stairs:
        return False
    injured = False
    if s.hp is not None and s.max_hp is not None and s.max_hp > 0:
        injured = s.hp < s.max_hp * args.heal_below
    eps = args.heal_eps + min(0.30, 0.06 * repeat_foe_bouts)
    if injured:
        eps = max(eps, 0.12)
    if repeat_foe_bouts >= 3:
        eps = max(eps, 0.20)
    return rng.random() < eps


def wait_heal(env, reader, combat: CombatPolicy, settle: int):
    """A+B wait — regen HP; penalize if a new foe steps adjacent."""
    before = reader.read_state()
    adj_before = adjacent_enemy_tiles(reader, before)
    hp0 = before.hp or 0
    tap_ab(env)
    env.run_frames(settle)
    after = reader.read_state()
    adj_after = adjacent_enemy_tiles(reader, after)
    new_adj = adj_after - adj_before
    reward = 0.0
    lure_xy = None
    if new_adj:
        leader = (after.leader_x, after.leader_y)
        lure_xy = min(new_adj, key=lambda xy: tiebreak_tile(xy, leader))
        reward += combat.note_attract(lure_xy)
    elif after.hp and after.hp > hp0:
        reward += HEAL_PER_HP * (after.hp - hp0)
    return reward, lure_xy, after


def descend_stairs(env, reader) -> bool:
    """A on the stairs menu, wait for the next floor. True if floor increased."""
    before = reader.read_state()
    floor0 = before.floor
    tap(env, "A", hold=14, gap=30)
    env.run_frames(DESCEND_WAIT)
    after = reader.read_state()
    if after.floor > floor0:
        return True
    tap(env, "A", hold=14, gap=30)
    env.run_frames(DESCEND_WAIT)
    after = reader.read_state()
    return after.floor > floor0


def _reset_run_state(
    *,
    explorer: FrontierExplorer,
    combat: CombatPolicy,
) -> None:
    explorer.reset_floor()
    combat.reset_cursor()


def _respawn_endless(
    env,
    reader,
    explorer: FrontierExplorer,
    combat: CombatPolicy,
    view,
    state_bytes: bytes,
    *,
    run: int,
    leader: tuple[int, int],
    steps: int,
) -> None:
    """Reload savestate after faint; weights already written by finish_*."""
    env.load_state(state_bytes)
    env.run_frames(5)
    env.sync_clock()
    dismiss_messages(env, reader)
    reader.note_ui_idle()
    _reset_run_state(explorer=explorer, combat=combat)
    s = reader.read_state()
    title = f"pmd-explore — run {run} F{s.floor}"
    if view is not None:
        view.set_title(title)
    print(
        f"[explore] endless respawn run={run} at {leader} "
        f"after {steps} life-steps floor={s.floor}",
        flush=True,
        file=sys.stderr,
    )


def _floor_cleared(
    explorer,
    combat,
    view,
    *,
    prev_floor: int,
    new_floor: int,
    steps: int,
    revealed: int,
    crawl_reversals: int,
) -> None:
    print(
        f"[explore] floor {prev_floor}→{new_floor} at step {steps} "
        f"(revealed={revealed} crawl_reversals={crawl_reversals})",
        flush=True,
        file=sys.stderr,
    )
    explorer.finish_episode("stairs")
    combat.finish_floor("stairs")
    explorer.reset_floor()
    combat.reset_cursor()
    if view is not None:
        view.set_title(f"pmd — Destiny Tower F{new_floor}")


def step_one_tile(env, reader, button: str, max_hold: int, settle: int):
    """Hold only until RAM reports the first tile transition, then release.

    Fixed 16-frame holds can cross two tiles. When BFS targets the intervening
    tile that creates a 35→37→35 overshoot loop even though the route is sound.
    """
    before = reader.read_state()
    origin = (before.leader_x, before.leader_y)
    moved = False
    gamepad = env.gamepad
    gamepad.press(button)
    try:
        for _ in range(max(1, max_hold)):
            env.run_frames(1)
            state = reader.read_state()
            if state.valid and (state.leader_x, state.leader_y) != origin:
                moved = True
                break
    finally:
        gamepad.release_all()
    env.run_frames(settle)
    state = reader.read_state()
    moved = moved or (state.leader_x, state.leader_y) != origin
    return state, moved


def _fight(env, reader, policy: CombatPolicy, enemy_xy: tuple[int, int] | None) -> tuple[str, frozenset[tuple[int, int]]]:
    """One combat action: A / bump / named move with PP. Never 0-PP X-menu."""
    s = reader.read_state()
    hp0 = s.enemy_hp
    before_enemies = list(reader.enemies())
    idx = combat_state_index_from_state(s, enemy_xy)
    a = policy.act(s, idx, enemy_xy, reader=reader)
    name = policy.execute(env, a, s)
    after_enemies = list(reader.enemies())
    killed = defeated_enemy_tiles(before_enemies, after_enemies)
    still = False
    if enemy_xy is not None:
        still = enemy_xy in {(e[2], e[3]) for e in after_enemies if e[1] > 0}
    s1 = reader.read_state()
    if MOVE_ACTION_BASE <= a < TURN_ACTION_BASE and still and s1.enemy_hp >= hp0:
        policy.note_useless(a - MOVE_ACTION_BASE)
        name = f"{name} (no dmg, dropping)"
    r, done = combat_step_reward(s, s1, a, still)
    lure_before = policy.lure_foe
    if killed:
        r += policy.lure_kill_bonus(killed)
    policy.learn(
        idx, a, r,
        combat_state_index_from_state(s1, enemy_xy),
        done,
        legal_actions(s1),
    )
    n = dismiss_messages(env, reader, wait_spawn_frames=0 if still else 48)
    if n:
        print(
            f"[explore] dismissed {n} A (level-up / messages) after {name}",
            flush=True,
            file=sys.stderr,
        )
    leader = (s.leader_x, s.leader_y)
    primary = pick_primary_kill(
        killed,
        lure_foe=lure_before,
        target_xy=enemy_xy,
        leader=leader,
    )
    if len(killed) > 1:
        print(
            f"[explore] multi-kill {sorted(killed)} primary={primary}",
            flush=True,
            file=sys.stderr,
        )
    print(
        f"[explore] combat {name} vs {enemy_xy} "
        f"ids={s.move_ids} usable={s.move_usable} pp={s.move_pps} "
        f"killed={sorted(killed) if killed else '-'} "
        f"r={r:.1f} td={policy._updates}",
        flush=True,
        file=sys.stderr,
    )
    return name, killed


def _offset(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _since(path: Path, off: int) -> str:
    try:
        return path.read_bytes()[off:].decode("utf-8", errors="replace")
    except OSError:
        return ""


def dump_session_and_hold(reason: str, slices: list[tuple[str, Path, int]]) -> None:
    """After RGB stops: print this run's logs onto the ghostty tty and wait.

    Stderr was redirected so the image wouldn't scroll. The window also closes
    the instant python exits (``bash -lc``), which is why a 2.5s ``no move``
    looked like a crash. Dump + hold so the stop reason is actually readable.
    """
    if os.environ.get("PMD_RENDER_CHILD") != "1":
        return
    try:
        from kitty import drain_graphics_acks, show_cursor

        show_cursor()
        drain_graphics_acks()
    except Exception:
        pass
    os.write(sys.stdout.fileno(), b"\x1b[0m\x1b[?25h\n")
    bar = "=" * 64
    print(bar, flush=True)
    print(f"[explore] STOP: {reason}", flush=True)
    print(bar, flush=True)
    for label, path, off in slices:
        chunk = _since(path, off).rstrip()
        if not chunk:
            continue
        print(f"--- {label} ({path}) ---", flush=True)
        print(chunk, flush=True)
    if os.environ.get("PMD_RENDER_CHILD") != "1":
        return
    print("\n[explore] press enter to close this window", flush=True)
    try:
        sys.stdin.readline()
    except Exception:
        time.sleep(20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "state",
        nargs="?",
        default="tests/scr/exp_0300.state",
        help="savestate (default: tests/scr/exp_0300.state)",
    )
    ap.add_argument("--max-steps", type=int, default=600,
                    help="leader actions before giving up; 0 = no limit (default 600)")
    ap.add_argument(
        "--until-floor",
        type=int,
        default=DEFAULT_UNTIL_FLOOR,
        metavar="N",
        help="stop after reaching dungeon floor N; 0 = never stop for stairs "
        f"(default {DEFAULT_UNTIL_FLOOR}, use 0 for ad nauseam)",
    )
    ap.add_argument("--fps", type=float, default=8.0,
                    help="RGB publish rate during emu frames (default 8)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="DS realtime pace; 1.0=watchable, 0=uncapped (default 1)")
    ap.add_argument("--hold", type=int, default=ACTION_REPEAT,
                    help="max d-pad frames; releases on first tile change (default 16)")
    ap.add_argument("--settle", type=int, default=SETTLE_FRAMES,
                    help="frames after release (default 12)")
    ap.add_argument(
        "--engine",
        choices=["auto", "sdl", "ghostty", "herdr", "none"],
        default="auto",
        help="watch: auto/sdl = OS window (default); ghostty/herdr = terminal; none = headless",
    )
    ap.add_argument(
        "--pane",
        default=None,
        help="herdr pane id (only with --engine herdr)",
    )
    ap.add_argument(
        "--learning-window",
        action="store_true",
        help="open a second SDL window with live frontier/combat Q weights",
    )
    ap.add_argument(
        "--heal",
        action="store_true",
        help="allow A+B wait between steps (HP regen; may attract foes)",
    )
    ap.add_argument(
        "--heal-eps",
        type=float,
        default=0.06,
        help="base random wait chance per step when --heal (default 0.06)",
    )
    ap.add_argument(
        "--heal-below",
        type=float,
        default=0.70,
        metavar="RATIO",
        help="treat HP below this fraction of max as injured (default 0.70)",
    )
    ap.add_argument(
        "--endless",
        action="store_true",
        help="train forever: respawn on faint after saving weights, "
        "bottom-screen fullscreen, no learning window",
    )
    args = ap.parse_args()
    if args.endless:
        args.until_floor = 0
        args.max_steps = 0
        if args.learning_window:
            print(
                "[explore] --endless disables --learning-window",
                flush=True,
                file=sys.stderr,
            )
        args.learning_window = False
    reject_deprecated_live_view()
    engine = "sdl" if args.engine == "auto" else args.engine

    if maybe_spawn_ghostty_for_render(
        sys.argv[1:], engine, module="run_explore", title="pmd-explore",
    ):
        return 0

    if os.environ.get("PMD_RENDER_CHILD") == "1":
        detach_stderr_from_tty(LOG)

    log_off = _offset(LOG)
    child_off = _offset(CHILD_LOG)
    explorer = FrontierExplorer(learn=True, epsilon=0.10)
    combat = CombatPolicy.load()
    prev_skill = None
    prev_goal = None
    combat_bout = 0
    last_combat_xy: tuple[int, int] | None = None
    repeat_foe_bouts = 0
    heal_rng = random.Random()
    rom, core = pick_rom(), pick_core()
    state_path = Path(args.state)
    initial_state = state_path.read_bytes()
    renderer = None
    view = None
    learning_telemetry = (
        LearningTelemetry(LEARNING_LIVE_PATH) if args.learning_window else None
    )
    learning_window = (
        LearningWindowProcess.spawn(LEARNING_LIVE_PATH)
        if args.learning_window
        else None
    )
    stop = "exited"

    try:
        with agent_lock():
            if engine in ("ghostty", "herdr"):
                renderer = make_stream_renderer(
                    RenderMode.FULL,
                    pane=args.pane,
                    engine=engine,
                    log_path=str(LOG),
                )
            elif engine != "none":
                sdl_screen = "bottom" if args.endless else "both"
                view = SdlView.open("pmd-explore", screen=sdl_screen)
                if view is None:
                    print("[explore] no SDL window — continuing headless", file=sys.stderr)
            with Emulator(rom_path=rom, core_path=core, quiet_logs=True) as env:
                env.load_state(initial_state)
                if view is not None:
                    env.attach_view(view)
                if args.speed and args.speed > 0:
                    env.set_speed(args.speed)
                last_frame = [0.0]
                min_dt = 1.0 / max(args.fps, 1.0)

                def stream_rgb() -> None:
                    if renderer is None:
                        return
                    now = time.time()
                    if now - last_frame[0] < min_dt:
                        return
                    img = env.frame_image()
                    if img is not None:
                        renderer.frame(img)
                    last_frame[0] = now

                if renderer is not None:
                    env.set_frame_hook(stream_rgb)
                env.run_frames(5)
                env.sync_clock()
                reader = GameStateReader(env.memory)
                reader.note_ui_idle()
                steps = 0
                s = reader.read_state()
                start_floor = s.floor
                last_floor = s.floor
                floors_cleared = 0
                faints = 0
                run_no = 1
                step_limit = args.max_steps if args.max_steps > 0 else None
                print(
                    f"[explore] start leader=({s.leader_x},{s.leader_y}) "
                    f"floor={s.floor} dungeon_id={s.dungeon_id} "
                    f"hold={args.hold} settle={args.settle} "
                    f"max_steps={'∞' if step_limit is None else args.max_steps} "
                    f"until_floor={args.until_floor or '∞'} "
                    f"speed={args.speed} fps={args.fps} "
                    f"heal={args.heal} endless={args.endless} "
                    f"(ram stairs=({s.stairs_x},{s.stairs_y}) — agent does not see this)",
                    flush=True,
                    file=sys.stderr,
                )
                if view is not None and args.endless:
                    view.set_title(f"pmd-explore — run {run_no} F{s.floor}")
                leader = (s.leader_x, s.leader_y)
                stuck = 0
                crawl_reversals = 0
                stream_rgb()
                while step_limit is None or steps < step_limit:
                    grid = reader.map_grid()
                    s = reader.read_state()
                    leader = (s.leader_x, s.leader_y)
                    explorer.note_visit(leader)
                    revealed = int(grid[:, :, 2].sum())
                    if s.valid and s.hp is not None and s.hp <= 0:
                        faints += 1
                        print(
                            f"[explore] fainted at {leader} after {steps} steps "
                            f"hp={s.hp} faints={faints}",
                            flush=True,
                            file=sys.stderr,
                        )
                        explorer.finish_episode("faint")
                        combat.finish_floor("faint")
                        if args.endless:
                            _respawn_endless(
                                env,
                                reader,
                                explorer,
                                combat,
                                view,
                                initial_state,
                                run=run_no + 1,
                                leader=leader,
                                steps=steps,
                            )
                            run_no += 1
                            prev_skill = None
                            prev_goal = None
                            combat_bout = 0
                            last_combat_xy = None
                            repeat_foe_bouts = 0
                            stuck = 0
                            crawl_reversals = 0
                            steps = 0
                            s = reader.read_state()
                            last_floor = s.floor
                            leader = (s.leader_x, s.leader_y)
                            stream_rgb()
                            continue
                        stop = f"fainted at {leader} after {steps} steps hp={s.hp}"
                        break
                    if s.valid and s.floor > last_floor:
                        floors_cleared += 1
                        _floor_cleared(
                            explorer,
                            combat,
                            view,
                            prev_floor=last_floor,
                            new_floor=s.floor,
                            steps=steps,
                            revealed=revealed,
                            crawl_reversals=crawl_reversals,
                        )
                        prev_skill = None
                        combat_bout = 0
                        crawl_reversals = 0
                        last_floor = s.floor
                        if args.until_floor > 0 and s.floor >= args.until_floor:
                            stop = (
                                f"SUCCESS reached floor {s.floor} "
                                f"(started F{start_floor}) at {leader} "
                                f"after {steps} steps, {floors_cleared} descent(s)"
                            )
                            print(f"[explore] {stop}", flush=True, file=sys.stderr)
                            if view is not None:
                                hold_t = time.time()
                                while time.time() - hold_t < 20 and not view.closed:
                                    env.run_frames(1)
                            break
                        continue
                    if s.valid and (
                        s.stairs_dist == 0 or s.stepped_on_stairs
                    ):
                        print(
                            f"[explore] on stairs at {leader} floor={s.floor} "
                            f"— pressing A to descend",
                            flush=True,
                            file=sys.stderr,
                        )
                        ok = descend_stairs(env, reader)
                        s = reader.read_state()
                        steps += 1
                        if ok or s.floor > last_floor:
                            continue
                        print(
                            f"[explore] descend did not change floor "
                            f"(still {s.floor}); tapping B and retrying",
                            flush=True,
                            file=sys.stderr,
                        )
                        tap_b(env, count=2)
                        continue
                    if want_heal_wait(s, heal_rng, args, repeat_foe_bouts):
                        leader = (s.leader_x, s.leader_y)
                        wr, lure_xy, s = wait_heal(env, reader, combat, args.settle)
                        steps += 1
                        print(
                            f"[explore] heal/wait A+B at {leader} "
                            f"hp={s.hp}/{s.max_hp} lure={lure_xy} r={wr:.1f} "
                            f"repeat_foe={repeat_foe_bouts}",
                            flush=True,
                            file=sys.stderr,
                        )
                        stream_rgb()
                        continue
                    move = explorer.next_move(grid, leader)
                    if learning_telemetry is not None:
                        learning_telemetry.publish(
                            explorer.policy,
                            combat,
                            s,
                            step=steps,
                            event=explorer.last_skill,
                            goal=explorer.goal_xy,
                        )
                    if explorer.goal_xy != prev_goal:
                        print(
                            f"[explore] frontier goal={explorer.goal_xy} "
                            f"decision={explorer.policy.decisions} "
                            f"updates={explorer.policy.updates}",
                            flush=True,
                            file=sys.stderr,
                        )
                        prev_goal = explorer.goal_xy
                    if prev_skill != explorer.last_skill:
                        vis = revealed_stairs_xy(grid)
                        print(
                            f"[explore] skill {explorer.last_skill} at {leader} "
                            f"step={steps} revealed={revealed} "
                            f"goal={explorer.goal_xy} "
                            f"minimap_stairs={vis}",
                            flush=True,
                            file=sys.stderr,
                        )
                        prev_skill = explorer.last_skill
                        combat_bout = 0
                    if move is None:
                        snap = explorer.debug_snapshot(grid, leader)
                        stop = (
                            f"no move at {leader} after {steps} steps "
                            f"(revealed={revealed} skill={explorer.last_skill} "
                            f"fails={dict(explorer._cell_fail)}). "
                            "frontier returned None — usually a monster sitting "
                            "on the fog edge (or a disconnected revealed island)."
                        )
                        print(f"[explore] {stop}", flush=True, file=sys.stderr)
                        print(f"[explore] map\n{snap}", flush=True, file=sys.stderr)
                        break
                    mx, my = move
                    if explorer.last_skill == "combat":
                        if (mx, my) == last_combat_xy:
                            repeat_foe_bouts += 1
                        else:
                            last_combat_xy = (mx, my)
                            repeat_foe_bouts = 1
                        combat_bout += 1
                        btn, killed = _fight(env, reader, combat, (mx, my))
                        s = reader.read_state()
                        for xy in killed:
                            explorer.note_clear(xy)
                        if killed:
                            last_combat_xy = None
                            repeat_foe_bouts = 0
                        stuck = 0
                    else:
                        btn = {
                            (-1, 0): "LEFT", (1, 0): "RIGHT",
                            (0, -1): "UP", (0, 1): "DOWN",
                        }.get((mx - leader[0], my - leader[1]))
                        if btn is None:
                            stop = (
                                f"non-adjacent target {move} from {leader} "
                                f"after {steps} steps"
                            )
                            print(f"[explore] {stop}", flush=True, file=sys.stderr)
                            break
                        before = leader
                        if (
                            explorer.last_skill == "explore"
                            and explorer.reverses_heading(move)
                        ):
                            crawl_reversals += 1
                            print(
                                f"[explore] forced crawl reversal {before}→{move} "
                                f"goal={explorer.goal_xy} n={crawl_reversals}",
                                flush=True,
                                file=sys.stderr,
                            )
                        s, moved = step_one_tile(
                            env, reader, btn, args.hold, args.settle,
                        )
                        if not moved:
                            env.run_frames(24)
                            s = reader.read_state()
                            moved = (s.leader_x, s.leader_y) != before
                        if moved:
                            stuck = 0
                        else:
                            if reader.dialogue_open():
                                n = dismiss_messages(env, reader)
                                print(
                                    f"[explore] dialogue after {btn} miss "
                                    f"— A x{n} (not a wall)",
                                    flush=True,
                                    file=sys.stderr,
                                )
                                stuck = 0
                            else:
                                enemies = reader.enemies()
                                enemy_on_dest = any(
                                    e[2] == move[0] and e[3] == move[1] for e in enemies
                                )
                                if enemy_on_dest or s.enemy_adjacent:
                                    if (mx, my) == last_combat_xy:
                                        repeat_foe_bouts += 1
                                    else:
                                        last_combat_xy = (mx, my)
                                        repeat_foe_bouts = 1
                                    combat_bout += 1
                                    btn, killed = _fight(env, reader, combat, (mx, my))
                                    s = reader.read_state()
                                    for xy in killed:
                                        explorer.note_clear(xy)
                                    if killed:
                                        last_combat_xy = None
                                        repeat_foe_bouts = 0
                                    stuck = 0
                                else:
                                    explorer.note_fail(before, move)
                                    stuck += 1
                                    if stuck >= MODAL_THRESHOLD:
                                        print(
                                            f"[explore] stuck at {before} holding {btn} "
                                            f"— B-unstick",
                                            flush=True,
                                            file=sys.stderr,
                                        )
                                        tap_b(env, count=2)
                                        stuck = 0
                    steps += 1
                    stream_rgb()
                    if renderer is not None:
                        renderer.meta(
                            steps=steps, action=btn, leader=leader,
                            stairs=f"({s.stairs_x},{s.stairs_y})",
                            dist=s.stairs_dist if s.valid else -1,
                            hunger=s.hunger_tracker, revealed=revealed,
                        )
                else:
                    if step_limit is not None:
                        stop = f"hit max-steps {args.max_steps} at {leader} floor={last_floor}"
                    else:
                        stop = f"exited at {leader} floor={last_floor}"
                    print(f"[explore] {stop}", flush=True, file=sys.stderr)
    except ViewClosed:
        stop = "sdl window closed"
        print(f"[explore] {stop}", flush=True, file=sys.stderr)
    except LockHeld as e:
        stop = str(e)
        print(f"[run_explore] {e}", file=sys.stderr)
        return 2
    finally:
        explorer.policy.save("session end")
        combat.save("session end")
        if renderer is not None:
            renderer.close()
        if view is not None:
            view.close()
        if learning_window is not None:
            learning_window.close()
        dump_session_and_hold(
            stop,
            [("explore.log", LOG, log_off), ("render_child.log", CHILD_LOG, child_off)],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
