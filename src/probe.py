"""Step-runner probe harness: scripted navigation of the game from the container.

Each step is one of:
    boot:N          boot the game, run N frames, then capture state
    wait:N          run N frames
    tap:B:HELD:AFT  press button B for HELD frames, release, run AFT frames
    hold:B          press and keep holding B (until 'release')
    release:B       release B
    cap:NAME        save current framebuffer to tests/scr/NAME.png
    save:NAME       save_state to tests/scr/NAME.state
    load:NAME       load_state from tests/scr/NAME.state
    desc            print a compact pixel summary (for the host to OCR/describe)

Buttons: A B X Y L R START SELECT UP DOWN LEFT RIGHT.

Usage (in container):
    python3 -m probe boot:1800 tap:START:10:300 cap:menu save:menu
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from environment.pmd import PMDSkyEnv

OUT = Path("/app/tests/scr")


def _img_summary(img) -> str:
    if img is None:
        return "no-frame"
    if isinstance(img, Image.Image):
        img = img.convert("RGB")
        a = np.asarray(img).astype(int)
        w, h = img.size
    else:
        a = np.asarray(img).astype(int)
        h, w = a.shape[:2]
    return (f"{w}x{h} mean=({a[...,0].mean():.0f},{a[...,1].mean():.0f},"
            f"{a[...,2].mean():.0f}) std={a.std():.1f}")


def main() -> int:
    steps = sys.argv[1:]
    if not steps:
        print(__doc__)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    env = PMDSkyEnv()
    try:
        obs, info = env.reset()  # boots boot_frames (1800)
        print(f"[probe] reset: frame={info['frame_count']} "
              f"top={_img_summary(obs.top)}")
        for step in steps:
            op, *rest = step.split(":")
            if op == "boot":
                n = int(rest[0])
                env._emulator.run_frames(n)
                env._frame_count += n
                print(f"[probe] boot extra {n}: frame={env._frame_count}")
            elif op == "wait":
                n = int(rest[0]); env._emulator.run_frames(n); env._frame_count += n
                print(f"[probe] wait {n}")
            elif op == "tap":
                b, held, aft = rest[0], int(rest[1]), int(rest[2])
                env.step(b)
                # step holds for action_repeat; emulate hold+release manually
                g = env._emulator.gamepad
                g.press(b); env._emulator.run_frames(held); g.release_all()
                env._emulator.run_frames(aft)
                env._frame_count += held + aft
                print(f"[probe] tap {b} held {held} + {aft}")
            elif op == "mash":
                # mash:BUTTON:PRESSES:GAP:CAPEVERY  — press BUTTON PRESSES times
                # with GAP frames between; capture every CAPEVERY-th press.
                b = rest[0]
                presses, gap, capevery = int(rest[1]), int(rest[2]), int(rest[3])
                g = env._emulator.gamepad
                for i in range(presses):
                    g.press(b); env._emulator.run_frames(6); g.release_all()
                    env._emulator.run_frames(gap)
                    env._frame_count += 6 + gap
                    if capevery and (i + 1) % capevery == 0:
                        img = env._emulator.frame_image()
                        if img is not None:
                            img.save(OUT / f"mash_{b}_{i + 1:03d}.png")
                print(f"[probe] mashed {b} x{presses}")
            elif op == "hold":
                env._emulator.gamepad.press(rest[0])
                print(f"[probe] hold {rest[0]}")
            elif op == "release":
                env._emulator.gamepad.release(rest[0])
                print(f"[probe] release {rest[0]}")
            elif op == "cap":
                img = env._emulator.frame_image()
                if img is not None:
                    img.save(OUT / f"{rest[0]}.png")
                print(f"[probe] cap {rest[0]} -> {_img_summary(img)}")
            elif op == "save":
                st = env.save_state()
                (OUT / f"{rest[0]}.state").write_bytes(st or b"")
                print(f"[probe] saved {rest[0]}.state ({len(st or b'')} bytes)")
            elif op == "load":
                st = (OUT / f"{rest[0]}.state").read_bytes()
                ok = env.load_state(st)
                env._emulator.run_frames(1)
                print(f"[probe] loaded {rest[0]}.state ok={ok}")
            elif op == "touch":
                # touch:FX:FY:HOLD — stylus press at framebuffer pixel (FX, FY)
                # for HOLD frames, then lift.
                fx, fy, hold = int(rest[0]), int(rest[1]), int(rest[2])
                g = env._emulator.gamepad
                g.touch_fb(fx, fy)
                env._emulator.run_frames(hold)
                g.release_touch()
                env._emulator.run_frames(10)
                env._frame_count += hold + 10
                print(f"[probe] touch ({fx},{fy}) held {hold}")
            elif op == "explore":
                # explore:N:SEED — N stochastic input decisions (seeded), saving a
                # state every 60 decisions to exp_NN.state. Dialogue mode = A-heavy
                # + UP/DOWN (moves Yes/No cursors); control mode = RIGHT-biased walk.
                import random as _random
                n = int(rest[0])
                seed = int(rest[1]) if len(rest) > 1 else 42
                rng = _random.Random(seed)
                dlg_btn = ("A", "A", "A", "A", "UP", "UP", "DOWN", "B")
                ctl_btn = ("RIGHT", "RIGHT", "RIGHT", "RIGHT", "UP", "DOWN", "LEFT", "A", "A", "B")
                g = env._emulator.gamepad
                for i in range(n):
                    img = env._emulator.frame_image()
                    band = np.asarray(img.convert("RGB")).astype(int)[300:, :, :] if img else None
                    dlg = band is not None and (band.mean(axis=2) < 70).mean() > 0.30 \
                        and (band.mean(axis=2) > 180).mean() > 0.01
                    btn = rng.choice(dlg_btn if dlg else ctl_btn)
                    g.press(btn)
                    env._emulator.run_frames(6)
                    g.release_all()
                    env._emulator.run_frames(24)
                    env._frame_count += 30
                    if (i + 1) % 60 == 0:
                        st = env.save_state()
                        (OUT / f"exp_{i + 1:04d}.state").write_bytes(st or b"")
                        img = env._emulator.frame_image()
                        print(f"[probe] explore {i + 1}/{n}: saved exp_{i + 1:04d}.state "
                              f"({_img_summary(img)})")
                print(f"[probe] explore done ({n} decisions, seed {seed})")
            elif op == "dlg":
                # Heuristic dialogue-box detector: dark band with bright border
                # in the bottom ~25% of the bottom screen.
                img = env._emulator.frame_image()
                if img is None:
                    print("[probe] dlg no-frame")
                else:
                    a = np.asarray(img.convert("RGB")).astype(int)
                    band = a[300:, :, :]  # y 300..383 (bottom of bottom screen)
                    dark = (band.mean(axis=2) < 70).mean()
                    bright = (band.mean(axis=2) > 180).mean()
                    print(f"[probe] dlg dark={dark:.2f} bright={bright:.2f} "
                          f"(dialogue={dark > 0.30 and bright > 0.01})")
            elif op == "desc":
                print(f"[probe] {_img_summary(env._emulator.frame_image())}")
            else:
                print(f"[probe] unknown op {op}")
    finally:
        env.close()
    print("[probe] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
