"""Visual combat walkthrough: stream the combat_ready state + scripted combat
to the visual pane (wE:p21) via the herdr graphics engine, so a human can
watch the game while we verify the micro-task.

Usage:
    PYTHONPATH=src:dev python3 dev/visual_combat.py [--pane wE:p21]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402
from rl.env_combat import CombatEnv  # noqa: E402
from rl.render import RenderMode, Renderer  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = "tests/scr/combat_ready.state"


def watch(renderer, env, label: str) -> None:
    """Stream a few frames with the label; keep the pane alive."""
    print(f"[visual] {label}", flush=True)
    for _ in range(4):
        renderer.frame(env.frame())
        time.sleep(0.12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", default="wE:p21")
    args = ap.parse_args()

    renderer = Renderer(mode=RenderMode.BARE, pane=args.pane)
    # NOTE: Renderer created above tries to init herdr; we reuse it directly.

    # 1) ensure combat_ready.state exists (idempotent) - built by make_combat_state.py

    # 2) scripted combat walkthrough, streamed
    env = CombatEnv(state_path=STATE, rom_path=ROM, core_path=CORE)
    obs = env.reset()
    r = GameStateReader(env._emu.memory)
    s = r.read_state()
    print(f"[visual] reset: leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
          f"hp={s.hp} enemy_hp={s.enemy_hp} front={s.enemy_in_front} adj={s.enemy_adjacent}",
          flush=True)
    watch(renderer, env, "combat_ready: enemy in front (Shinx hp10)")
    # walkthrough: Tackle x2, NO_OP, TURN, Tackle
    seq = [
        (4, "MOVE1 Tackle #1"),
        (4, "MOVE1 Tackle #2"),
        (12, "NO_OP (enemy acts)"),
        (8, "TURN_UP (re-aim)"),
        (4, "MOVE1 Tackle #3"),
    ]
    for action, label in seq:
        obs, rwd, done, info = env.step(action)
        s = info["state"]
        print(f"[visual] {label}: r={rwd:+.1f} dmg={info['dmg_dealt']} "
              f"enemy_hp={info['enemy_hp']} leader_hp={s.hp} kills={info['kills']} "
              f"done={done}", flush=True)
        watch(renderer, env, label)
        if done:
            break

    env.close()
    renderer.close()
    print("[visual] walkthrough done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())