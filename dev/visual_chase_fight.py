"""Natural-chase combat test: provoke the exp_0300 enemy by walking, let it
approach naturally (no teleports), and fight with MOVE1. Streams to the pane.

The docs (attack-moves.md) verified: enemy id 249 chases the leader; once it
is naturally adjacent and in front, Tackle does damage. Teleporting entities
desyncs combat targeting — this test avoids that entirely.
"""

import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from emulator import Emulator  # noqa: E402
from environment.game_state import GameStateReader  # noqa: E402
from rl.render import RenderMode, Renderer  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = "tests/scr/exp_0300.state"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pane", default="wE:p21")
    args = ap.parse_args()
    renderer = Renderer(mode=RenderMode.BARE, pane=args.pane)

    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open(STATE, "rb").read())
        env.run_frames(8)
        r = GameStateReader(env.memory)
        g = env.gamepad

        def show(tag: str) -> None:
            s = r.read_state()
            es = r.enemies()
            print(f"[{tag}] leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
                  f"hp={s.hp} enemy_hp={s.enemy_hp} front={s.enemy_in_front} "
                  f"adj={s.enemy_adjacent} enemies={es}", flush=True)
            for _ in range(2):
                renderer.frame(env.frame_image())
                time.sleep(0.12)

        show("start")
        time.sleep(0.8)

        # provoke: walk DOWN 4 tiles
        for i in range(4):
            g.press("DOWN"); env.run_frames(16); g.release_all(); env.run_frames(12)
            show(f"walk DOWN {i+1}")
            time.sleep(0.6)
            if r.enemies():
                break

        # let the enemy chase: wait, then turn DOWN to face it
        for _ in range(3):
            g.press("START"); env.run_frames(8)
            g.press("DOWN"); env.run_frames(8)
            g.release_all(); env.run_frames(20)
        show("turned DOWN, waiting for chase")
        for i in range(6):
            env.run_frames(60)
            show(f"chase wait {i+1}")
            time.sleep(0.5)

        # once adjacent + in front, use MOVE1 x6
        print("\n-- fighting with MOVE1 --", flush=True)
        for i in range(6):
            s = r.read_state()
            if not r.enemies():
                print(f"no enemies visible before MOVE1 #{i+1}"); break
            # X x4 = MOVE1
            for _ in range(4):
                g.press("X"); env.run_frames(5); g.release_all(); env.run_frames(25)
            env.run_frames(100)
            show(f"MOVE1 #{i+1}")
            time.sleep(0.8)
            if r.read_state().enemy_count == 0:
                print("enemy gone (fainted or fled)"); break
    renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())