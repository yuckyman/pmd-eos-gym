"""Verify savestate contracts (replaces dev/verify_*.py).

    PYTHONPATH=src python3 -m verify_state loot
    PYTHONPATH=src python3 -m verify_state combat
"""

from __future__ import annotations

import argparse
import sys

from emulator import Emulator
from environment.game_state import GameStateReader
from rl.lock import agent_lock
from rl.paths import pick_core, pick_rom, scr
from rl.tasks import VERIFY


def verify_loot(env, reader) -> list[str]:
    from pathlib import Path

    state = Path(scr("loot_ready.state"))
    fails: list[str] = []
    item_tile = (21, 25)
    leader_tile = (21, 24)
    item_id_poke = 183

    def snap(tag: str) -> dict:
        s = reader.read_state()
        d = {
            "leader": (s.leader_x, s.leader_y),
            "money": s.money,
            "bag": s.bag_count,
            "items": s.item_count,
            "item_id": s.item_id,
            "item_at": (s.item_x, s.item_y) if s.item_count else None,
            "adj": s.item_adjacent,
        }
        print(f"  {tag}: leader={d['leader']} money={d['money']} bag={d['bag']} "
              f"items={d['items']} id={d['item_id']} at={d['item_at']} adj={d['adj']}")
        return d

    a = snap("load")
    if a["leader"] != leader_tile:
        fails.append(f"leader {a['leader']} != {leader_tile}")
    if a["money"] != 0:
        fails.append(f"money {a['money']} != 0")
    if a["items"] < 1:
        fails.append("no floor item")
    if a["item_id"] != item_id_poke:
        fails.append(f"item id {a['item_id']} != {item_id_poke}")
    if a["item_at"] != item_tile:
        fails.append(f"item at {a['item_at']} != {item_tile}")
    if not a["adj"]:
        fails.append("item not adjacent")

    g = env.gamepad
    g.press("DOWN")
    env.run_frames(16)
    g.release_all()
    env.run_frames(12)
    c = snap("DOWN 16+12")
    if c["leader"] != item_tile:
        fails.append(f"DOWN did not land on item ({c['leader']})")
    if c["money"] != 37:
        fails.append(f"money {c['money']} != 37")
    if c["item_at"] == item_tile:
        fails.append("POKÉ still at (21,25)")
    if c["bag"] != 0:
        fails.append(f"bag changed to {c['bag']}")
    return fails


def verify_combat(env, reader) -> list[str]:
    fails: list[str] = []

    def snap(tag: str) -> None:
        s = reader.read_state()
        es = reader.enemies()
        print(
            f"  {tag}: leader=({s.leader_x},{s.leader_y}) hp={s.hp} "
            f"enemies={len(es)} nearest_hp={s.enemy_hp} dist={s.enemy_dist} "
            f"in_front={s.enemy_in_front}"
        )

    snap("load")
    s = reader.read_state()
    if s.hp is None or s.hp <= 0:
        fails.append("leader hp invalid")
    if s.enemy_count < 1:
        fails.append("no enemy in combat state")
    if not s.enemy_adjacent:
        fails.append("enemy not adjacent")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=sorted(VERIFY))
    args = ap.parse_args()
    state_path = VERIFY[args.which]
    print(f"verify {args.which}: {state_path}")
    fails: list[str] = []
    with agent_lock():
        with Emulator(rom_path=pick_rom(), core_path=pick_core(), quiet_logs=True) as env:
            env.load_state(open(state_path, "rb").read())
            env.run_frames(8)
            reader = GameStateReader(env.memory)
            if args.which == "loot":
                fails = verify_loot(env, reader)
            else:
                fails = verify_combat(env, reader)
    if fails:
        print("FAIL:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
