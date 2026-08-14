"""Debug: does the leader actually move in ReachStairsEnv, and does the stairs signal fire?

Loads exp_0300 (in-dungeon, leader ~7 tiles from stairs), applies fixed actions,
and prints the RAM state each step. Run in its own pane.
"""

import sys

sys.path.insert(0, "/app/src")

from rl.env import ACTIONS, ReachStairsEnv


def main() -> int:
    env = ReachStairsEnv(state_path="/app/tests/scr/exp_0300.state")  # noqa: S608
    try:
        obs = env.reset()
        prev = tuple(obs)
        print(f"[dbg] start leader {list(obs)}")
        for i in range(24):
            action = {"r": 3, "l": 2, "u": 0, "d": 1}.get(sys.argv[1][0] if len(sys.argv) > 1 else "r", 3)
            obs, reward, done, info = env.step(action)
            st = info["state"]
            print(f"[dbg] step {i:2d} btn={ACTIONS[action]:<5} leader=({st.leader_x},{st.leader_y}) "
                  f"stairs=({st.stairs_x},{st.stairs_y}) dist={st.stairs_dist} "
                  f"stepped={st.stepped_on_stairs} endfloor={st.end_floor} r={reward}")
            if done:
                print("[dbg] DONE (reached stairs / floor end)")
                break
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
