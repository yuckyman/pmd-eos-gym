#!/usr/bin/env python3
"""Empirically verify the 'use move' attack flow via RAM.

Since headless verification is strongest via RAM (not pixels), this script:
  1. Loads exp_0300 and reads leader moves[4] (id + PP) from monster-info.
  2. Runs the X x4 macro (X, X, X, X with gaps; X #3 is the specific-move
     modal where D-pad selects a different move).
  3. Reads PP again to confirm the used move's PP decremented by 1.
  4. Reads enemy HP (active_monster_ptrs -> info +0x10) before/after to
     confirm an enemy took damage.

Move struct (pmdsky-debug dungeon_mode_common.h):
    struct move { flags(0x0, f_exists=bit0), pad(0x1),
                  flags2(0x2), id(0x4, u16), pp(0x6, u8), ginseng(0x7) }
    struct monster::moves[4] @ monster+0x124
    monster = entity.info @ entity+0xB4  => moves @ entity+0x1D8
Leader entity = dungeon.current_active_entity @ DUNGEON+0xC4.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from emulator import Emulator
from emulator.memory import MemoryReader

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
DUNGEON_PTR_ADDR = 0x2353538
MOVE_BASE = 0x124  # monster::moves[4]; info = entity.info POINTER
INFO_OFF = 0xB4  # entity.info offset (pointer to struct monster)

MOVE_NAMES = {154: "(move1)", 224: "(move2)", 190: "(move3)"}


def leader_move_info(m: MemoryReader):
    dp = m.ptr(DUNGEON_PTR_ADDR)
    if not dp:
        return None
    leader = m.ptr(dp + 0xC4)
    if not leader:
        return None
    info = m.ptr(leader + INFO_OFF)
    if not info:
        return None
    out = []
    for n in range(4):
        base = info + MOVE_BASE + n * 8
        flags = m.u8(base + 0x0) or 0
        mid = m.u16(base + 0x4)
        pp = m.u8(base + 0x6)
        exists = bool(flags & 1)
        out.append((n, mid, pp, exists, flags))
    return out


def enemy_hp(m: MemoryReader):
    """(id, hp, max) list for enemies (is_not_team_member) among active monsters."""
    dp = m.ptr(DUNGEON_PTR_ADDR)
    if not dp:
        return []
    et = dp + 0x12B28
    res = []
    for i in range(20):
        p = m.ptr(et + 0x50 + i * 4)  # active_monster_ptrs[20]
        if not p:
            continue
        info = m.ptr(p + 0xB4)
        if not info:
            continue
        if not (m.u8(info + 0x6) or 0):  # not is_not_team_member -> skip team
            continue
        mid = m.u16(info + 0x2)
        hp = m.s16(info + 0x10)
        res.append((mid, hp))
    return res


def main() -> int:
    with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
        env.load_state(open("tests/scr/exp_0300.state", "rb").read())
        env.run_frames(8)
        m = env.memory

        print("=== BEFORE (no button presses) ===")
        mi = leader_move_info(m)
        print("Leader moves (n, id, pp, exists, flags):")
        for n, mid, pp, exists, flags in mi:
            nm = MOVE_NAMES.get(mid, f"id{mid}")
            print(f"  move{n+1}: {nm:20s} id={mid:3d} pp={pp} exists={exists} flags=0x{flags:02x}")
        eh = enemy_hp(m)
        print(f"Enemies before: {eh}")

        g = env.gamepad

        def tap(btn, hold=4, gap=25):
            g.press(btn)
            env.run_frames(hold)
            g.release_all()
            env.run_frames(gap)
            m.invalidate()

        def use_move(index, label):
            """X x4; at the 3rd X (specific-move modal) press DOWN (index-1)
            times to select the Nth move, then X to use it."""
            print(f"\n=== {label}: use move #{index + 1} ===")
            before = leader_move_info(m)
            eh0 = enemy_hp(m)
            tap("X")  # main menu
            tap("X")  # moves modal
            tap("X")  # specific-move modal
            for _ in range(index):
                tap("DOWN", gap=20)
            tap("X")  # use the move
            env.run_frames(60)
            m.invalidate()
            after = leader_move_info(m)
            eh1 = enemy_hp(m)
            print("  moves before:", [(n, mid, pp) for n, mid, pp, *_ in before])
            print("  moves after :", [(n, mid, pp) for n, mid, pp, *_ in after])
            dpp = [(a[0], a[2] - b[2]) for b, a in zip(before, after) if b[2] != a[2]]
            print("  PP deltas  :", dpp)
            print("  enemies before:", eh0)
            print("  enemies after :", eh1)

        # MOVE1: X x4 (no D-pad) -> move 1
        use_move(0, "MOVE1")
        # MOVE2: X x4 with one DOWN at the specific-move modal -> move 2
        use_move(1, "MOVE2")
        # MOVE3: X x4 with two DOWNs at the specific-move modal -> move 3
        use_move(2, "MOVE3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
