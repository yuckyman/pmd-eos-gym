"""Independent replay of loot_ready.state + pickup (orchestrator check).

Contract:
  leader (21,24), money=0, bag=0, POKÉ (id 183) bound on tile (21,25) via
  tile.object. DOWN hold 16f + settle 12f: money 0→37, object clears, bag 0.
  (8f hold does not register on a fresh load.)

Usage: PYTHONPATH=src python3 dev/verify_loot_state.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from emulator import Emulator
from environment.game_state import GameStateReader
from rl.live_view import publish_env
from rl.lock import agent_lock

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = Path("tests/scr/loot_ready.state")

ITEM_ID_POKE = 183
ITEM_TILE = (21, 25)
LEADER_TILE = (21, 24)


def snap(r: GameStateReader, tag: str) -> dict:
    s = r.read_state()
    d = {
        "tag": tag,
        "leader": (s.leader_x, s.leader_y),
        "facing": s.facing,
        "money": s.money,
        "bag": s.bag_count,
        "items": s.item_count,
        "item_id": s.item_id,
        "item_qty": s.item_qty,
        "item_at": (s.item_x, s.item_y) if s.item_count else None,
        "adj": s.item_adjacent,
    }
    print(
        f"  {tag}: leader={d['leader']} facing={d['facing']} money={d['money']} "
        f"bag={d['bag']} items={d['items']} id={d['item_id']} qty={d['item_qty']} "
        f"at={d['item_at']} adj={d['adj']}"
    )
    return d


def main() -> int:
    if not STATE.is_file():
        print(f"FAIL: {STATE} missing")
        return 1
    print(f"verifying {STATE} ({STATE.stat().st_size} bytes)")
    fails: list[str] = []
    with agent_lock():
        with Emulator(rom_path=ROM, core_path=CORE, quiet_logs=True) as env:
            env.load_state(STATE.read_bytes())
            env.run_frames(8)
            r = GameStateReader(env.memory)
            g = env.gamepad
            a = snap(r, "load")
            publish_env(env)
            if a["leader"] != LEADER_TILE:
                fails.append(f"leader {a['leader']} != {LEADER_TILE}")
            if a["money"] != 0:
                fails.append(f"money {a['money']} != 0")
            if a["bag"] != 0:
                fails.append(f"bag {a['bag']} != 0")
            if a["items"] < 1:
                fails.append("floor_items empty (tile.object type != ITEM?)")
            if a["item_id"] != ITEM_ID_POKE:
                fails.append(f"item id {a['item_id']} != POKÉ {ITEM_ID_POKE}")
            if a["item_at"] != ITEM_TILE:
                fails.append(f"item at {a['item_at']} != {ITEM_TILE}")
            if not a["adj"]:
                fails.append("item not adjacent")

            g.press("DOWN")
            env.run_frames(16)
            g.release_all()
            env.run_frames(12)
            c = snap(r, "DOWN 16+12")
            publish_env(env)
            if c["leader"] != ITEM_TILE:
                fails.append(f"DOWN did not land on item tile ({c['leader']})")
            if c["money"] != 37:
                fails.append(f"money {c['money']} != 37")
            # a second POKÉ lives at (2,20); the adjacent pile must be gone
            if c["item_at"] == ITEM_TILE:
                fails.append("adjacent POKÉ still bound at (21,25)")
            if c["bag"] != 0:
                fails.append(f"bag moved {a['bag']} -> {c['bag']}")

            env.run_frames(60)
            d = snap(r, "settle 60f")
            if d["money"] != 37:
                fails.append(f"money unstable {c['money']} -> {d['money']}")
            if d["item_at"] == ITEM_TILE:
                fails.append("adjacent POKÉ reappeared")

    if fails:
        print("FAIL:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("PASS: loot_ready adjacent POKÉ, DOWN 16+12 pickup money 0→37, "
          "tile.object at (21,25) cleared, bag unchanged "
          f"(second POKÉ remains at {d['item_at']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
