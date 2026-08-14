"""Smoke test for PMDSkyEnv: boot, step, observe, savestate round-trip.

Runs inside the container (tests/ is bind-mounted, PYTHONPATH=/app/src):

    docker compose run --rm agent python3 -m tests.test_env

Deterministic by construction: no randomness anywhere in the env, so every
assertion is reproducible. Exits 0 only if every check passes.
"""

from __future__ import annotations

import sys

import numpy as np

from environment import PMDSkyEnv, ACTIONS

ROM_PATH = "/app/roms/pmdsky.us.nds"
BOOT_FRAMES = 1800
ACTION_REPEAT = 8


def main() -> int:
    print(f"[env-smoke] ROM: {ROM_PATH}")
    print(f"[env-smoke] ACTIONS = {list(ACTIONS)}")

    env = PMDSkyEnv(rom_path=ROM_PATH, action_repeat=ACTION_REPEAT,
                    boot_frames=BOOT_FRAMES, quiet_logs=True)

    # -- reset / boot --------------------------------------------------
    obs, info = env.reset()
    assert isinstance(info, dict), f"info must be a dict, got {type(info)}"
    assert info["frame_count"] == BOOT_FRAMES, f"frame_count={info['frame_count']}"
    print(f"[env-smoke] PASS reset: booted {BOOT_FRAMES} frames, info={info}")

    def check_obs(obs, label: str) -> None:
        assert obs.top.shape == (192, 256, 3), f"{label} top shape {obs.top.shape}"
        assert obs.bottom.shape == (192, 256, 3), f"{label} bottom shape {obs.bottom.shape}"
        assert obs.top.dtype == np.uint8, f"{label} top dtype {obs.top.dtype}"
        assert obs.bottom.dtype == np.uint8, f"{label} bottom dtype {obs.bottom.dtype}"
        assert obs.top.flags["C_CONTIGUOUS"], f"{label} top not contiguous"
        assert obs.bottom.flags["C_CONTIGUOUS"], f"{label} bottom not contiguous"

    check_obs(obs, "reset")
    # Screens must be separate and non-identical (they differ on the real UI).
    assert not np.array_equal(obs.top, obs.bottom), "top and bottom screens identical?!"
    print("[env-smoke] PASS obs: top 192x256x3 uint8, bottom 192x256x3 uint8, separate")

    # -- step with a single button --------------------------------------
    obs2, reward, terminated, truncated, info2 = env.step("A")
    assert reward == 0.0, f"reward={reward}"
    assert terminated is False and truncated is False, (terminated, truncated)
    assert info2["frame_count"] == BOOT_FRAMES + ACTION_REPEAT, info2
    check_obs(obs2, "step('A')")
    print("[env-smoke] PASS step('A'): reward=0.0, term/trunc=False, "
          f"frame_count={info2['frame_count']}")

    # -- step with a combo ----------------------------------------------
    obs3, reward, terminated, truncated, info3 = env.step(("DOWN", "A"))
    assert reward == 0.0 and terminated is False and truncated is False
    assert info3["frame_count"] == BOOT_FRAMES + 2 * ACTION_REPEAT, info3
    assert info3["action"] == ("DOWN", "A"), info3
    check_obs(obs3, "step(('DOWN','A'))")
    print("[env-smoke] PASS step(('DOWN','A')): combo held, "
          f"frame_count={info3['frame_count']}")

    # -- invalid action must raise ---------------------------------------
    try:
        env.step("NOT_A_BUTTON")
    except ValueError:
        print("[env-smoke] PASS invalid action raises ValueError")
    else:
        print("[env-smoke] FAIL invalid action did not raise")
        return 2

    # -- render: dual screens stay separate ------------------------------
    rendered = env.render()
    assert set(rendered.keys()) == {"top", "bottom"}, rendered.keys()
    assert rendered["top"].shape == (192, 256, 3)
    assert rendered["bottom"].shape == (192, 256, 3)
    print("[env-smoke] PASS render(): dict with 'top'/'bottom' 192x256x3 uint8")

    # -- savestate round-trip ---------------------------------------------
    s1 = env.save_state()
    assert s1 is not None and len(s1) > 1000, f"save_state returned {None if s1 is None else len(s1)} bytes"
    print(f"[env-smoke] PASS save_state: {len(s1)} bytes")

    env.step("A")          # move the game forward so state diverges
    env.step(("RIGHT", "A"))
    s_fwd = env.save_state()
    assert s_fwd != s1, "game did not advance after steps (states identical)"

    ok_load = env.load_state(s1)
    assert ok_load, "load_state returned False"
    s1_again = env.save_state()
    assert s1_again == s1, "save after load_state is not byte-identical -> bad round-trip"
    print("[env-smoke] PASS load_state: restore + re-save is byte-identical "
          f"({len(s1_again)} bytes)")

    # -- reset re-boots from scratch --------------------------------------
    obs4, info4 = env.reset()
    assert info4["frame_count"] == BOOT_FRAMES
    check_obs(obs4, "second reset")
    print("[env-smoke] PASS reset(): re-booted, frame_count reset to "
          f"{info4['frame_count']}")

    print("[env-smoke] RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
