"""RAM-state observation extractor (plan section 15 + the budget-hardware RL track).

Reads the emulated DS main RAM and turns it into a compact dungeon-state vector
so the RL agent does NOT need pixels (CNN-free = trainable on $30 hardware).

Verified NA/US addresses (cross-checked against pmdsky-debug, /tmp/pmdsky-debug):
    DUNGEON_PTR                       @ 0x2353538  (overlay29; NULL outside dungeons)
    dungeon.stepped_on_stairs         @ DUNGEON+0x5 (true when leader steps on stairs)
    dungeon.current_active_entity     @ DUNGEON+0xC4 (whoever is acting — NOT always leader)
    monster.is_team_leader            @ monster+0x7  (scan active_monster_ptrs for moves/pos)
    entity.pos                        @ entity+0x4   (struct position: s16 x, s16 y)
    dungeon.gen_info                  @ DUNGEON+0x40C4
      gen_info.stairs_pos             @ gen_info+0x8C20 (struct position)
    dungeon.leader_hunger_message_tracker @ DUNGEON+0x799 (0-9; hunger warnings)
    dungeon.end_floor_flag            @ DUNGEON+0x6
    DUNGEON_DIALOGUE_INFO_PTR         @ 0x2382800 (level-up / portrait / yes-no)
    MESSAGE_LOG_INFO                  @ 0x23537CC (alert-box loading_status)

NOT YET READABLE (struct monster is a separate table from struct entity; offset
chain needs empirical validation with a dungeon savestate): leader belly
(monster+0x146), famished (monster+0x150), max_belly (+0x14A). Those are
returned as None until validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from emulator.memory import MemoryReader
from environment.actions import DIR_STEP_8

DUNGEON_PTR_ADDR = 0x2353538
STAIRS_FLOOR_CLEAR_POS = 0x8C20  # offset of stairs_pos inside dungeon_generation_info
GEN_INFO_OFF = 0x40C4
HUNGER_TRACKER_OFF = 0x799
DUNGEON_ID_OFF = 0x748  # dungeon.id (Destiny Tower = 104)
FLOOR_OFF = 0x749  # dungeon.floor (1-based)
TILE_PTRS_OFF = 0xD2E4  # struct tile* tile_ptrs[32][56] inside dungeon
TILE_ROWS = 32
TILE_COLS = 56
# entity/monster offsets (struct entity @ dungeon_mode.h, struct monster @ dungeon_mode.h)
ENTITY_INFO_OFF = 0xB4  # entity.info: pointer to struct monster
MONSTER_MOVES_OFF = 0x124  # struct monster::moves[4]
MOVE_STRUCT_SIZE = 8  # struct move { flags(0x0, f_exists=bit0), pad(0x1), flags2(0x2), id(0x4), pp(0x6), ginseng(0x7) }
# entity.animation_id @ +0xB0 encodes facing. Cardinals 0=DOWN 2=RIGHT 4=UP 6=LEFT;
# odd values are diagonals (1=DOWN_RIGHT … 7=DOWN_LEFT). Idle group is +8.
# Store 0..7 (see environment.actions.DIR_NAMES).
ENTITY_ANIM_OFF = 0xB0
DIR_STEP = DIR_STEP_8
# 4-dir leftover (DOWN RIGHT UP LEFT) for older cardinal-only helpers
DIR_STEP_4 = ((0, 1), (1, 0), (0, -1), (-1, 0))
ACTIVE_MONSTER_PTRS_OFF = 0x50  # entity_table_hdr.active_monster_ptrs[20]
MONSTER_IS_NOT_TEAM_OFF = 0x6  # monster.is_not_team_member (enemies + allied NPCs)
MONSTER_IS_TEAM_LEADER_OFF = 0x7  # monster.is_team_leader
MONSTER_HP_OFF = 0x10  # monster.hp (current HP)
MONSTER_IS_ALLY_OFF = 0x8  # monster.is_ally (allied NPC that isn't on the team)
# entity table offsets inside dungeon
ENTITY_TABLE_OFF = 0x12B28
ITEM_PTRS_OFF = 0xA0  # entity_table_hdr.item_ptrs[64] — STALE after pickup
TRAP_PTRS_OFF = 0x1A0  # entity_table_hdr.trap_ptrs[64]
TILE_OBJECT_OFF = 0x10  # tile.object: live floor binding (item or trap)
ENTITY_TYPE_ITEM = 3  # enum entity_type
# bag / money (NA/US, verified on loot_ready.state)
MONEY_CARRIED_ADDR = 0x22A4BB8
BAG_ITEMS_ADDR = 0x22A3824  # struct item[50], 6 bytes each, f_exists = flags bit0
BAG_SLOTS = 50
ITEM_STRUCT_SIZE = 6
# dungeon dialogue / portrait windows (level-up, "HP rose by 1", yes/no)
DUNGEON_DIALOGUE_INFO_PTR_ADDR = 0x2382800
DIALOGUE_WINDOW_ID_OFF = 0x10
MENU_WINDOW_ID_OFF = 0x11
PORTRAIT_WINDOW_ID_OFF = 0x12
MESSAGE_LOG_INFO_ADDR = 0x23537CC
ALERT_BOX_PTR_OFF = 0x4
ALERT_LOADING_STATUS_OFF = 0xC98
ALERT_FRAMES_OFF = 0xC90
# waza_p.bin table in RAM (struct move_data[559], 26 bytes each)
MOVE_DATA_TABLE_ADDR = 0x22113CC
MOVE_DATA_TABLE_PTR_ADDR = 0x20AF6E4  # runtime ptr; prefer this over the static table
MOVE_DATA_SIZE = 26
MOVE_DATA_N = 559
CATEGORY_PHYSICAL = 0
CATEGORY_SPECIAL = 1
CATEGORY_STATUS = 2
TARGET_ENEMIES = 0
TARGET_ALL = 2
TARGET_ENEMIES_AFTER_CHARGING = 4
TARGET_ALL_EXCEPT_USER = 5

TERRAIN_WALL = 0
TERRAIN_NORMAL = 1
TERRAIN_SECONDARY = 2
TERRAIN_CHASM = 3


def _entity_tile(m: MemoryReader, ent_addr: int | None):
    """Tile (x, y) of an entity, or None."""
    if not ent_addr:
        return None
    x = m.s16(ent_addr + 0x4)
    y = m.s16(ent_addr + 0x6)
    if x is None or y is None or x < 0 or y < 0:
        return None
    return (x, y)


@dataclass
class DungeonState:
    """One tick of the dungeon's observable state (RAM-derived)."""

    in_dungeon: bool = False
    leader_x: int = 0
    leader_y: int = 0
    stairs_x: int = 0
    stairs_y: int = 0
    stairs_dist: int = -1  # manhattan distance; -1 when unknown
    stepped_on_stairs: bool = False
    end_floor: bool = False
    hunger_tracker: int = 0
    belly: int | None = None
    max_belly: int | None = None
    famished: bool | None = None
    hp: int | None = None
    max_hp: int | None = None  # monster.hp max @ info+0x12
    valid: bool = False
    # leader's moves: ids (pmdsky-debug move_id enum), current PP, usable flag
    # (f_exists and pp>0). Length 4; unknown slots are 0/False.
    move_ids: tuple[int, int, int, int] = (0, 0, 0, 0)
    move_pps: tuple[int, int, int, int] = (0, 0, 0, 0)
    move_usable: tuple[bool, bool, bool, bool] = (False, False, False, False)
    # leader facing dir index: 0=DOWN 1=DOWN_RIGHT … 7=DOWN_LEFT (-1 unknown)
    facing: int = -1
    # nearest-enemy summary (enemies = active monsters with is_not_team_member,
    # excluding allied NPCs via is_ally):
    enemy_count: int = 0
    enemy_hp: int = 0  # nearest enemy's current HP (0 when none)
    enemy_dist: int = -1  # manhattan distance to nearest enemy (-1 when none)
    enemy_adjacent: bool = False  # nearest enemy 1 tile away
    enemy_in_front: bool = False  # nearest enemy on the tile the leader faces
    # loot (live floor binding = tile.object, NOT item_ptrs which stays stale)
    money: int = 0
    bag_count: int = 0
    item_count: int = 0
    item_id: int = 0
    item_qty: int = 0
    item_x: int = 0
    item_y: int = 0
    item_dist: int = -1  # manhattan; -1 when none on floor
    item_adjacent: bool = False
    item_in_front: bool = False
    item_on_tile: bool = False  # leader standing on the item tile
    dungeon_id: int = 0
    floor: int = 0  # 1-based dungeon floor (Destiny Tower F1 → 1)

    def vector(self) -> np.ndarray:
        """Compact float vector for tabular/linear RL (no pixels)."""
        v = [
            float(self.in_dungeon),
            float(self.leader_x),
            float(self.leader_y),
            float(self.stairs_x),
            float(self.stairs_y),
            float(self.stairs_dist),
            float(self.stepped_on_stairs),
            float(self.end_floor),
            float(self.hunger_tracker),
            float(self.belly if self.belly is not None else -1),
            float(self.max_belly if self.max_belly is not None else -1),
            float(bool(self.famished)),
            float(self.hp if self.hp is not None else -1),
        ]
        # PP-aware move state: ids, current PP, and usable (exists & pp>0)
        v += [float(i) for i in self.move_ids]
        v += [float(p) for p in self.move_pps]
        v += [float(u) for u in self.move_usable]
        # combat state: facing + nearest enemy
        v += [
            float(self.facing),
            float(self.enemy_count),
            float(self.enemy_hp),
            float(self.enemy_dist),
            float(self.enemy_adjacent),
            float(self.enemy_in_front),
            float(self.money),
            float(self.bag_count),
            float(self.item_count),
            float(self.item_id),
            float(self.item_dist),
            float(self.item_adjacent),
            float(self.item_in_front),
            float(self.item_on_tile),
        ]
        return np.asarray(v, dtype=np.float32)


class GameStateReader:
    """Extract DungeonState from the emulator's main RAM."""

    def __init__(self, memory: MemoryReader) -> None:
        self._m = memory
        self._last: DungeonState | None = None
        self._ui_idle: tuple[int, int, int] | None = None

    def dialogue_ids(self) -> tuple[int, int, int] | None:
        """(dialogue, menu, portrait) window ids, or None if the ptr is missing."""
        info = self._m.ptr(DUNGEON_DIALOGUE_INFO_PTR_ADDR)
        if not info:
            return None
        dlg = self._m.s8(info + DIALOGUE_WINDOW_ID_OFF)
        menu = self._m.s8(info + MENU_WINDOW_ID_OFF)
        port = self._m.s8(info + PORTRAIT_WINDOW_ID_OFF)
        return (
            -1 if dlg is None else dlg,
            -1 if menu is None else menu,
            -1 if port is None else port,
        )

    def note_ui_idle(self) -> None:
        """Snapshot dungeon UI while no textbox is up (call after load)."""
        self._ui_idle = self.dialogue_ids()

    def dialogue_open(self) -> bool:
        """True when a dungeon text/menu window is holding input.

        Compared against the idle snapshot so a persistent slot 0 (minimap)
        is not treated as a textbox. Window ids are -1 when unused.
        """
        ids = self.dialogue_ids()
        if ids is None:
            return False
        if self._ui_idle is not None and ids == self._ui_idle:
            return False
        return any(i >= 0 for i in ids)

    def alert_busy(self) -> bool:
        """Dungeon log popup still scrolling / counting down (no A needed)."""
        ab = self._m.ptr(MESSAGE_LOG_INFO_ADDR + ALERT_BOX_PTR_OFF)
        if not ab:
            return False
        status = self._m.u32(ab + ALERT_LOADING_STATUS_OFF) or 0
        frames = self._m.s16(ab + ALERT_FRAMES_OFF) or 0
        return status in (1, 2) or frames > 0

    def _team_leader_entity(self) -> int | None:
        """True leader, never current_active_entity (that's whoever is acting)."""
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if not dp:
            return None
        et = dp + ENTITY_TABLE_OFF
        for i in range(20):
            p = self._m.ptr(et + ACTIVE_MONSTER_PTRS_OFF + i * 4)
            if not p:
                continue
            info = self._m.ptr(p + ENTITY_INFO_OFF)
            if info and (self._m.u8(info + MONSTER_IS_TEAM_LEADER_OFF) or 0):
                return p
        cand = self._m.ptr(dp + 0xC4)
        if not cand:
            return None
        info = self._m.ptr(cand + ENTITY_INFO_OFF)
        if info and (self._m.u8(info + MONSTER_IS_TEAM_LEADER_OFF) or 0):
            return cand
        return None

    def move_data(self, mid: int) -> tuple[int, int, int, int] | None:
        """(base_power, category, target, range) from MOVE_DATA_TABLE, or None."""
        if mid <= 0 or mid >= MOVE_DATA_N:
            return None
        table = self._m.ptr(MOVE_DATA_TABLE_PTR_ADDR) or MOVE_DATA_TABLE_ADDR
        base = table + mid * MOVE_DATA_SIZE
        power = self._m.u16(base)
        cat = self._m.u8(base + 3)
        packed = self._m.u8(base + 4)
        if power is None or cat is None or packed is None:
            return None
        return (power, cat, packed & 0xF, (packed >> 4) & 0xF)

    def is_attack_move(self, mid: int) -> bool:
        """Damaging move that can hit an enemy (not Leer / self-buff / etc.)."""
        d = self.move_data(mid)
        if d is None:
            return False
        power, cat, target, _rng = d
        if cat not in (CATEGORY_PHYSICAL, CATEGORY_SPECIAL):
            return False
        if power <= 0:
            return False
        return target in (
            TARGET_ENEMIES,
            TARGET_ALL,
            TARGET_ENEMIES_AFTER_CHARGING,
            TARGET_ALL_EXCEPT_USER,
        )

    def leader_moves(self) -> list[tuple[int, int, bool]] | None:
        """The leader's four moves as (move_id, current_pp, usable) tuples,
        or None when the entity/info chain is not readable right now.
        usable == (move exists flag set and pp > 0).
        struct move (8 bytes): id @ +0x4 (u16), pp @ +0x6 (u8);
        monster.moves[4] @ monster+0x124, monster = entity.info pointer.
        """
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if not dp:
            return None
        leader = self._team_leader_entity()
        if not leader:
            return None
        info = self._m.ptr(leader + ENTITY_INFO_OFF)
        if not info:
            return None
        out: list[tuple[int, int, bool]] = []
        for n in range(4):
            base = info + MONSTER_MOVES_OFF + n * MOVE_STRUCT_SIZE
            flags = self._m.u8(base + 0x0) or 0
            mid = self._m.u16(base + 0x4) or 0
            pp = self._m.u8(base + 0x6) or 0
            exists = bool(flags & 1)  # f_exists: shows in the move list
            out.append((mid, pp, bool(exists and pp > 0)))
        return out

    def enemies(self) -> list[tuple[int, int, int, int]]:
        """Active enemies as (entity_addr, hp, x, y).

        Enemies = active monsters with is_not_team_member set, excluding allied
        NPCs (is_ally). Returns [] outside dungeons / when nothing is active.
        """
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if not dp:
            return []
        et = dp + ENTITY_TABLE_OFF
        out: list[tuple[int, int, int, int]] = []
        for i in range(20):
            p = self._m.ptr(et + ACTIVE_MONSTER_PTRS_OFF + i * 4)
            if not p:
                continue
            info = self._m.ptr(p + ENTITY_INFO_OFF)
            if not info:
                continue
            if not (self._m.u8(info + MONSTER_IS_NOT_TEAM_OFF) or 0):
                continue
            if self._m.u8(info + MONSTER_IS_ALLY_OFF) or 0:
                continue  # allied NPC, not an enemy
            x, y = self._m.s16(p + 0x4), self._m.s16(p + 0x6)
            if x is None or y is None:
                continue
            out.append((p, self._m.s16(info + MONSTER_HP_OFF) or 0, x, y))
        return out

    def bag_slots(self) -> list[tuple[int, int, int]]:
        """Occupied bag slots as (slot_index, item_id, qty)."""
        out: list[tuple[int, int, int]] = []
        for i in range(BAG_SLOTS):
            base = BAG_ITEMS_ADDR + i * ITEM_STRUCT_SIZE
            flags = self._m.u8(base) or 0
            if not (flags & 1):
                continue
            qty = self._m.u16(base + 2) or 0
            iid = self._m.u16(base + 4) or 0
            out.append((i, iid, qty))
        return out

    def bag_count(self) -> int:
        """Number of occupied bag slots (f_exists). POKÉ does not enter the bag."""
        return len(self.bag_slots())

    def floor_items(self) -> list[tuple[int, int, int, int, int]]:
        """Live floor items as (entity, id, qty, x, y) via tile.object.

        item_ptrs stays populated after pickup (stale). TryLeaderItemPickUp
        binds/clears tile.object (tile+0x10); that's the on-floor signal.
        """
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if not dp:
            return []
        base = dp + TILE_PTRS_OFF
        out: list[tuple[int, int, int, int, int]] = []
        for y in range(TILE_ROWS):
            for x in range(TILE_COLS):
                tp = self._m.ptr(base + (y * TILE_COLS + x) * 4)
                if not tp:
                    continue
                ent = self._m.ptr(tp + TILE_OBJECT_OFF)
                if not ent:
                    continue
                if (self._m.u32(ent) or 0) != ENTITY_TYPE_ITEM:
                    continue
                info = self._m.ptr(ent + ENTITY_INFO_OFF)
                iid = qty = 0
                if info:
                    qty = self._m.u16(info + 2) or 0
                    iid = self._m.u16(info + 4) or 0
                out.append((ent, iid, qty, x, y))
        return out

    def map_grid(self) -> np.ndarray:
        """The floor's tile grid: (32, 56, 8) float32 channels =
        [terrain(0..3), stairs, revealed, visited, has_item, has_trap,
        has_enemy, has_ally].

        Stairs (ch1) are 0 unless the tile is revealed — the minimap blue
        square, not ``gen_info.stairs_pos``. Items/traps/monsters also require
        revealed. Terrain is still written for unrevealed tiles (generation
        already happened in RAM); frontier uses that to know which dark
        neighbors are walkable.
        """
        g = np.zeros((TILE_ROWS, TILE_COLS, 8), dtype=np.float32)
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if not dp:
            return g
        base = dp + TILE_PTRS_OFF
        traps = set()
        et = dp + ENTITY_TABLE_OFF
        for i in range(64):
            p = self._m.ptr(et + TRAP_PTRS_OFF + i * 4)
            if t := _entity_tile(self._m, p):
                traps.add(t)
        # active monsters (20) -> enemies vs allies (monster.info.is_not_team_member)
        # Leader is NOT an ally occupancy — that made standing on a fog-edge
        # look blocked, so the explorer never stepped into the dark.
        enemies: set = set()
        allies: set = set()
        for i in range(20):
            p = self._m.ptr(et + 0x50 + i * 4)  # active_monster_ptrs[20]
            if not p:
                continue
            info = self._m.ptr(p + 0xB4)
            if not info:
                continue
            if self._m.u8(info + MONSTER_IS_TEAM_LEADER_OFF) or 0:
                continue
            enemy = bool(self._m.u8(info + 0x6) or 0)  # is_not_team_member
            if t := _entity_tile(self._m, p):
                (enemies if enemy else allies).add(t)
        for y in range(TILE_ROWS):
            for x in range(TILE_COLS):
                tp = self._m.ptr(base + (y * TILE_COLS + x) * 4)
                if not tp:
                    continue
                tflags = self._m.u16(tp) or 0
                vis = self._m.u16(tp + 0x2) or 0
                revealed = bool(vis & 1)
                g[y, x, 0] = tflags & 0x3
                # Human-legal stairs: only once the minimap has the tile.
                g[y, x, 1] = ((tflags >> 9) & 1) if revealed else 0
                g[y, x, 2] = float(revealed)
                g[y, x, 3] = float(bool(vis & 2))  # f_visited
                if revealed:
                    obj = self._m.ptr(tp + TILE_OBJECT_OFF)
                    g[y, x, 4] = float(
                        bool(obj) and (self._m.u32(obj) or 0) == ENTITY_TYPE_ITEM
                    )
                    g[y, x, 5] = float((x, y) in traps)
                    g[y, x, 6] = float((x, y) in enemies)
                    g[y, x, 7] = float((x, y) in allies)
        return g

    def read_state(self) -> DungeonState:
        s = DungeonState()
        dp = self._m.ptr(DUNGEON_PTR_ADDR)
        if dp is None:
            return s  # RAM unavailable
        s.in_dungeon = bool(dp)
        if not s.in_dungeon:
            self._last = s
            return s

        leader = self._team_leader_entity()
        if leader:
            lx = self._m.s16(leader + 0x4)
            ly = self._m.s16(leader + 0x6)
            if lx is not None and ly is not None:
                s.leader_x, s.leader_y = lx, ly
            # facing from animation id (0..7; idle group is +8)
            anim = self._m.u8(leader + ENTITY_ANIM_OFF)
            if anim is not None:
                s.facing = int(anim) % 8
            # monster info struct (entity.info @ +0xB4) holds belly/hp/etc.
            info = self._m.ptr(leader + 0xB4)
            if info:
                s.belly = self._m.s16(info + 0x146)
                s.max_belly = self._m.s16(info + 0x14A)
                f = self._m.u8(info + 0x150)
                s.famished = bool(f)
                s.hp = self._m.s16(info + 0x10)
                s.max_hp = self._m.s16(info + 0x12)
            # moves + PP (id, current PP, usable) from monster.moves[4]
            if ml := self.leader_moves():
                s.move_ids = tuple(m[0] for m in ml)
                s.move_pps = tuple(m[1] for m in ml)
                s.move_usable = tuple(m[2] for m in ml)
            # nearest enemy summary (enemies() skips allies)
            es = self.enemies()
            s.enemy_count = len(es)
            if es:
                dx, dy = DIR_STEP[s.facing] if 0 <= s.facing < 8 else (0, 0)
                front = (s.leader_x + dx, s.leader_y + dy)
                def key(e):
                    return abs(e[2] - s.leader_x) + abs(e[3] - s.leader_y)
                nearest = min(es, key=key)
                s.enemy_hp = nearest[1]
                s.enemy_dist = key(nearest)
                s.enemy_adjacent = s.enemy_dist == 1
                s.enemy_in_front = (nearest[2], nearest[3]) == front

        # stairs target
        gen = dp + GEN_INFO_OFF
        sx = self._m.s16(gen + STAIRS_FLOOR_CLEAR_POS)
        sy = self._m.s16(gen + STAIRS_FLOOR_CLEAR_POS + 2)
        if sx is not None and sy is not None:
            s.stairs_x, s.stairs_y = sx, sy
            s.stairs_dist = abs(s.leader_x - sx) + abs(s.leader_y - sy)

        s.stepped_on_stairs = bool(self._m.u8(dp + 0x5) or 0)
        s.end_floor = bool(self._m.u8(dp + 0x6) or 0)
        s.dungeon_id = self._m.u8(dp + DUNGEON_ID_OFF) or 0
        s.floor = self._m.u8(dp + FLOOR_OFF) or 0
        s.hunger_tracker = self._m.u8(dp + HUNGER_TRACKER_OFF) or 0
        s.money = self._m.u32(MONEY_CARRIED_ADDR) or 0
        s.bag_count = self.bag_count()
        items = self.floor_items()
        s.item_count = len(items)
        if items:
            def ikey(it):
                return abs(it[3] - s.leader_x) + abs(it[4] - s.leader_y)
            nearest = min(items, key=ikey)
            s.item_id, s.item_qty = nearest[1], nearest[2]
            s.item_x, s.item_y = nearest[3], nearest[4]
            s.item_dist = ikey(nearest)
            s.item_adjacent = s.item_dist == 1
            s.item_on_tile = s.item_dist == 0
            if 0 <= s.facing < 8:
                fdx, fdy = DIR_STEP[s.facing]
                s.item_in_front = (s.item_x, s.item_y) == (
                    s.leader_x + fdx, s.leader_y + fdy
                )
        s.valid = True

        # Cache: the leader entity goes null during walk animations; keep the
        # last good position/belly so observations don't flicker to zeros.
        if leader:
            self._last = s
        elif self._last is not None:
            s.leader_x = self._last.leader_x
            s.leader_y = self._last.leader_y
            s.belly = self._last.belly
            s.max_belly = self._last.max_belly
            s.famished = self._last.famished
            s.hp = self._last.hp
            s.max_hp = self._last.max_hp
            s.move_ids = self._last.move_ids
            s.move_pps = self._last.move_pps
            s.move_usable = self._last.move_usable
            s.facing = self._last.facing
            s.enemy_count = self._last.enemy_count
            s.enemy_hp = self._last.enemy_hp
            s.enemy_dist = self._last.enemy_dist
            s.enemy_adjacent = self._last.enemy_adjacent
            s.enemy_in_front = self._last.enemy_in_front
            s.stairs_dist = abs(s.leader_x - s.stairs_x) + abs(s.leader_y - s.stairs_y)
            if s.item_count:
                s.item_dist = abs(s.leader_x - s.item_x) + abs(s.leader_y - s.item_y)
                s.item_adjacent = s.item_dist == 1
                s.item_on_tile = s.item_dist == 0
                if 0 <= s.facing < 8:
                    fdx, fdy = DIR_STEP[s.facing]
                    s.item_in_front = (s.item_x, s.item_y) == (
                        s.leader_x + fdx, s.leader_y + fdy
                    )
        return s
