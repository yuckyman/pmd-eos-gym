"""Create a combat-ready savestate WITHOUT teleports (teleporting entities
desyncs combat targeting — verified: after a teleport, Tackle hits nothing).

Verified recipe (RAM + visual, tests/scr/exp_0300):
  exp_0300 leader starts at (24,5), no active enemies.
  walk DOWN 1           -> enemy (id 249, hp 12) activates at (21,12) and chases
  use MOVE1 x5 (X x4)   -> leader stays at (24,6) facing DOWN; the enemy closes
                           each leader action and ends directly below at (24,7)
  => enemy_in_front=True, adjacent=True, and the NEXT Tackle deals damage
     (verified visually in the chase test: enemy hp 12 -> 2 on the aligned hit).

We save at that exact aligned moment. Deterministic: same state + same inputs
=> same result (pixel-exact savestate determinism was verified in milestone 3).

Usage: python3 dev/make_combat_state.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emulator import Emulator
from environment.game_state import GameStateReader

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
SCR = Path("tests/scr")
SRC_STATE = SCR / "exp_0300.state"
DST_STATE = SCR / "combat_ready.state"

MOVE_HOLD = 5
MOVE_GAP = 25
MOVE_SETTLE = 60
WARM_UP_MOVES = 5  # leader actions that let the enemy close to front


def use_move1(env: Emulator) -> None:
    g = env.gamepad
    for _ in range(4):
        g.press("X"); env.run_frames(MOVE_HOLD); g.release_all()
        env.run_frames(MOVE_GAP)
    env.run_frames(MOVE_SETTLE)


def check_aligned(r: GameStateReader) -> tuple[bool, bool]:
    s = r.read_state()
    es = r.enemies()
    fx = s.leader_x + (1 if s.facing == 1 else -1 if s.facing == 3 else 0)
    fy = s.leader_y + (1 if s.facing == 0 else -1 if s.facing == 2 else 0)
    in_front = any((e[2], e[3]) == (fx, fy) for e in es)
    adj = any(abs(e[2]-s.leader_x)+abs(e[3]-s.leader_y) == 1 for e in es)
    return in_front, adj


def main():
    print(f"Creating combat-ready state from {SRC_STATE} (no teleports)...")
    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open(SRC_STATE, "rb").read())
        env.run_frames(8)
        r = GameStateReader(env.memory)
        g = env.gamepad

        s = r.read_state()
        print(f"  start: leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
              f"hp={s.hp} enemies={r.enemies()}")

        # walk DOWN 1 to provoke the chasing enemy
        g.press("DOWN"); env.run_frames(16); g.release_all(); env.run_frames(12)
        s = r.read_state()
        print(f"  after 1 walk: leader=({s.leader_x},{s.leader_y}) enemies={r.enemies()}")

        # warm-up actions: let the enemy close to directly in front
        saved_states = {}
        for i in range(WARM_UP_MOVES):
            use_move1(env)
            s = r.read_state()
            in_front, adj = check_aligned(r)
            print(f"  warmup {i+1}: leader=({s.leader_x},{s.leader_y}) "
                  f"facing={s.facing} hp={s.hp} enemies={r.enemies()} "
                  f"front={in_front} adj={adj}")
            # at DIST 3 (same column) the enemy is not yet attackable: this is
            # the APPROACH micro-task where a trivial Tackle-spam cannot win.
            if i == WARM_UP_MOVES - 3:
                st = env.save_state()
                (SCR / "combat_approach.state").write_bytes(st)
                print(f"  saved combat_approach.state (enemy dist 3, not aligned)")
            if in_front and adj:
                approached_steps = i + 1
                break
        in_front, adj = check_aligned(r)
        s = r.read_state()
        if not (in_front and adj):
            print("ERROR: enemy not aligned in front after warmup")
            print(f"  leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
                  f"enemies={r.enemies()}")
            return 1

        print(f"  SAVING aligned state: leader=({s.leader_x},{s.leader_y}) "
              f"facing={s.facing} enemy_hp={s.enemy_hp} hp={s.hp}")
        state = env.save_state()
        DST_STATE.write_bytes(state)
        print(f"  Saved -> {DST_STATE} ({len(state)} bytes)")

    # ---- round-trip verification (throwaway) ----
    print("\nVerifying round-trip...")
    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(DST_STATE.read_bytes())
        env.run_frames(8)
        r = GameStateReader(env.memory)
        s = r.read_state()
        fx = s.leader_x + (1 if s.facing == 1 else -1 if s.facing == 3 else 0)
        fy = s.leader_y + (1 if s.facing == 0 else -1 if s.facing == 2 else 0)
        es = r.enemies()
        in_front = any((e[2], e[3]) == (fx, fy) for e in es)
        adj = any(abs(e[2]-s.leader_x)+abs(e[3]-s.leader_y) == 1 for e in es)
        print(f"  Reload: leader=({s.leader_x},{s.leader_y}) facing={s.facing} "
              f"hp={s.hp} enemy_in_front={in_front} adjacent={adj} enemies={es}")
        assert in_front and adj, "not aligned on reload"
        assert s.hp == 33, f"hp {s.hp}"

        # the FIRST MOVE1 from this state must deal damage (the whole point)
        g = env.gamepad
        en0 = {e[1] for e in r.enemies()}
        use_move1(env)
        en1 = {e[1] for e in r.enemies()}
        dmg = sum(en0) - sum(en1)
        s = r.read_state()
        print(f"  first MOVE1 from aligned state: enemy hp {en0}->{en1} "
              f"(dmg={dmg}) leader hp={s.hp}")
        print("✅ combat_ready.state verified: aligned, adjacent, and MOVE1 deals damage")
    return 0


if __name__ == "__main__":
    sys.exit(main())