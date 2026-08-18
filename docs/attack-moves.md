# Attack / Move Mechanism — Use-Move Macros for the RL Env

Empirical notes for the `ReachStairsEnv` attack actions (PMD Explorers of Sky, US,
headless melonDS via `src/emulator/`). All addresses are NA/US runtime RAM addresses
(`MAIN_RAM_BASE = 0x02000000`), cross-checked against `pmdsky-debug`
(`/tmp/pmdsky-debug`, re-clone with `git clone --depth 1 https://github.com/UsernameFodder/pmdsky-debug`).

Work performed as a pi subagent task; verified empirically with a live emulator on
`tests/scr/exp_0300.state`. Frames: `tests/frames/attack_flow/`. Dev scripts:
`dev/capture_attack_flow.py`, `dev/verify_attack_move.py`, `dev/exp_dpad_spot.py`,
`dev/exp_relative_cursor3.py`.

---

## 1. The verified button sequence (with timings)

**There is NO shortcut for using a move.** Verified empirically (RAM + frames):

| Action | Button sequence | Notes |
|---|---|---|
| MOVE1 | `X X X X` | 4 X presses |
| MOVE2 | `X X DOWN X X` | one DOWN at the Moves modal |
| MOVE3 | `X X DOWN DOWN X X` | two DOWNs at the Moves modal |
| MOVE N | `X X (DOWN × ndowns) X X` | see §3 for `ndowns` |

Modals reached by each press:

1. `X` → **main menu** modal
2. `X` → **Moves modal** — **this is where the D-pad selects the move**
3. `X` → **specific-move modal** (shows the highlighted move)
4. `X` → **use the move** (leader executes it, PP decrements)

### Timings (all verified)

- Button hold: **5 frames** (a 4-frame hold also worked; keep ≥4).
- Gap between presses: **≥25–30 frames** (`MOVE_GAP = 30`; 25 worked, 30 is the safe value).
- After the 4th X, the attack resolves over ~60 frames (`MOVE_SETTLE = 60`).
- **Savestate-load settle ≥5 frames** before the first X is accepted (the env's
  `reset()` uses 8; the old value of 3 silently ate the whole macro — nothing happened).

### Corrections to the original (user-supplied) description

- D-pad does **NOT** work at the specific-move modal (3rd X) — pressing DOWN there is
  ignored (empirically: move 1 was used anyway). Selection happens **one X earlier**,
  at the Moves modal (after the 2nd X).
- The Moves-modal cursor **persists between uses** (see §3), so a fixed
  `DOWN × (N−1)` macro is only correct for the first use in a session.

---

## 2. Move struct offsets (pmdsky-debug)

`struct move` — `headers/types/dungeon_mode/dungeon_mode_common.h` (8 bytes):

| Offset | Size | Field |
|---|---|---|
| 0x0 | 1 | flags bitfield — **bit0 = `f_exists`** (shows in the move list) |
| 0x1 | 1 | pad |
| 0x2 | 2 | flags2 bitfield (`f_sealed`, `f_consume_pp`, …) |
| **0x4** | **2** | **`struct move_id_16 id`** (u16; pmdsky-debug `enum move_id`) |
| **0x6** | **1** | **`pp` — current PP** (u8) |
| 0x7 | 1 | `ginseng` boost |

`struct monster` — `headers/types/dungeon_mode/dungeon_mode.h`:
`struct move moves[4]; // 0x124` (line ~416).

### RAM read chain (the important part)

`entity.info` is a **pointer** (not an inline struct):

```
DUNGEON_PTR                      @ 0x2353538        (dungeon*)
leader_entity = *(DUNGEON+0xC4)                     (current_active_entity)
info           = *(leader_entity+0xB4)              (entity.info → struct monster*)
moves_addr     = info + 0x124
move N         = moves_addr + N*8    (id @ +0x4 u16, pp @ +0x6 u8, exists @ +0x0 bit0)
```

> Gotcha: my first attempt used `entity+0x1D8` (= entity+0xB4+0x124) as a shortcut —
> **wrong**, because `entity+0xB4` holds a pointer value, not the info struct. Always
> dereference it: `info = ptr(entity + 0xB4)`.

Leader of `exp_0300` (a Riolu): move1 = **154 Tackle** (pp 30), move2 = **224 Leer**
(pp 27), move3 = **190 Quick Attack** (pp 13); no 4th move (id 0, exists=0).
Move ids confirmed against pmdsky-debug `enum move_id` (`MOVE_TACKLE = 154`,
`MOVE_QUICK_ATTACK = 190`, `MOVE_LEER = 224`).

---

## 3. The cursor-persistence discovery (relative navigation)

The Moves-modal cursor **remembers the last-used move**. It sits where you left it,
and DOWN **wraps past the last existing move** (3 moves ⇒ wrap mod 3: move3 → move1).

Verified over 7 consecutive uses (all landed on the intended move):

```
cursor = index of last-used move (0-based)
ndowns = (target - cursor) mod n_existing        # n_existing = count of move_ids != 0
```

Example session trace (pp deltas only):

```
use1: cursor=0 ndowns=0 -> move1 30→29
use2: cursor=0 ndowns=1 -> move2 27→26
use3: cursor=1 ndowns=1 -> move3 13→12
use1 again: cursor=2 ndowns=1 -> move1 29→28
use3 again: cursor=0 ndowns=2 -> move3 12→11
use2 again: cursor=2 ndowns=2 -> move2 26→25
use1 third: cursor=1 ndowns=2 -> move1 28→27
```

Consequence for the env: the env **tracks `self._move_cursor`** (reset to 0 on
`reset()` — a fresh savestate puts the cursor back on move 1) and presses a *relative*
number of DOWNs. If the requested move doesn't exist (e.g. MOVE4 for a 3-move leader),
the macro is a **no-op** instead of wrapping onto a real move.

---

## 4. What was changed

- `src/environment/game_state.py`
  - New constants: `ENTITY_INFO_OFF = 0xB4`, `MONSTER_MOVES_OFF = 0x124`,
    `MOVE_STRUCT_SIZE = 8`.
  - New method `GameStateReader.leader_moves() -> list[(id, pp, usable)] | None`
    (`usable` = `f_exists` set AND pp > 0).
  - `DungeonState` gains `move_ids`, `move_pps`, `move_usable` (4-tuples, cached
    through the leader-null frames like the other fields).
  - `DungeonState.vector()` extended 13 → **25 dims**:
    `[in_dungeon, x, y, stairs_x, stairs_y, dist, stepped, end_floor, hunger,
    belly, max_belly, famished, hp, move_id×4, move_pp×4, move_usable×4]`.
- `src/rl/env.py`
  - `ACTIONS = ("UP","DOWN","LEFT","RIGHT","MOVE1","MOVE2","MOVE3","MOVE4")`
    (int→action API preserved; movement = 0..3, moves = 4..7).
  - `step()` dispatches: movement (press+16 frames+12 settle) vs `_use_move()`.
  - `_use_move(n)`: `X X (DOWN×ndowns) X X` with `ndowns = (n − cursor) mod n_existing`;
    updates `self._move_cursor`; no-op when the move doesn't exist.
  - `reset()`: settle 3 → **8 frames** after load (≥5 required for menu input),
    `_move_cursor = 0`.
  - `_observe()`: `[x, y, (id, pp, usable) × 4]` — 14 int32 dims.
- New dev scripts: `dev/capture_attack_flow.py` (captures the verified X-X-DOWN-X-X
  flow to `tests/frames/attack_flow/`), `dev/verify_attack_move.py` (PP + enemy-HP
  verification harness), `dev/exp_dpad_spot.py` / `dev/exp_relative_cursor3.py`
  (D-pad placement + relative-cursor experiments).
- Untouched: `dev/watch_herdr.py`, `dev/observe_env.py`, `docker/`, `tests/scr/*.state`.
  `run_rl`'s `TabularQ` reads only `obs[0..1]` and picks actions 0..3 — still compatible.

---

## 5. Verification output

### PP decrements (RAM, `info+0x124`)

```
MOVE1 (X X X X):          move1 30→29   ✓
MOVE2 (X X DOWN X X):     move2 27→26   ✓
MOVE3 (X X DOWN DOWN X X): move3 13→12  ✓
MOVE4:                    no-op (leader has no 4th move) ✓
```

### Enemy damage

`exp_0300`: enemy id 249 (Water/Rock), hp 12, chases the leader after the first
action. **Facing matters** — moves do not auto-target; the leader must face the enemy
(direction read from `entity+0xB0` animation id: 0=DOWN, 2=RIGHT, 4=UP, 6=LEFT).
Once aligned (enemy directly in front):

```
Tackle uses: enemy hp 12 → 12 → 1 → 0  (fainted)
Via env step(): 6 × MOVE1 ⇒ enemy hp 12 → 1
```

Damage often takes a few uses to register (enemy dodges / moves between turns, and
the leader's accuracy is not 100%): ~half of the uses missed even when aligned.

---

## 6. Unknowns / caveats

- **MOVE4** verified only as a no-op for a 3-move leader. Not tested with a leader that
  actually has 4 moves (the `mod n_existing` logic should handle it, but unproven).
- **0-PP moves**: `move_usable` is `f_exists ∧ pp>0`. `legal_actions` drops those
  slots; `DungeonEnv.use_move` and `CombatPolicy.execute` no-op instead of opening
  the X-menu. Regular attack is `A` / bump, not MOVE1.
- **Leer (224)** is a status move: it decrements PP but deals no damage by design.
- **Enemy HP timing**: damage resolves over ~60+ frames; reads within the first few
  frames after the 4th X can show no change yet.
- **Menu-open transient reads**: while the menu is open, `current_active_entity` can
  briefly point at a different monster (a one-off `[(154,30),(260,28),...]` read was
  observed). The `_last` cache in `read_state()` absorbs this; don't panic-read during
  the macro.
- The X-menu modal identity was confirmed by **pixel-diff signatures** (DOWN on the
  Moves modal = tiny 0.2 mean-abs-diff = cursor move; modal transitions ≈ 20+ diff)
  and by RAM ground truth (which move's PP decremented). The frames are saved for
  visual confirmation by a human.

---

## 7. Reproduce

```bash
# capture the X-X-DOWN-X-X flow frames
python3 dev/capture_attack_flow.py

# PP + enemy-damage verification harness (runs MOVE1..MOVE3 + enemy check)
python3 dev/verify_attack_move.py

# D-pad placement experiment / relative-cursor experiment
python3 dev/exp_dpad_spot.py
python3 dev/exp_relative_cursor3.py

# env-level check: reset → MOVE1..MOVE4 → movement (all 8 actions)
python3 -c "import sys; sys.path.insert(0,'src'); from rl.env import ReachStairsEnv; e=ReachStairsEnv(state_path='tests/scr/exp_0300.state', rom_path='roms/pmdsky.us.nds', core_path='dev/core-macos/melondsds_libretro.dylib'); o=e.reset(); [e.step(a) for a in (4,5,6,7,0)]; e.close()"
```

Note: scripts use the local macOS core `dev/core-macos/melondsds_libretro.dylib`;
inside the container it's `/opt/cores/melondsds_libretro.so` and the ROM lives at
`/app/roms/pmdsky.us.nds`.

---

## 8. Combat expansion (aiming, enemy observation, combat reward)

### 8a. Aiming — START+direction turns (free action)

Verified empirically: holding **START** brings up the directional grid; pressing a
direction while it's held **turns the leader in place** (position unchanged) and is a
**free action** — enemies don't act. Facing is read from `entity.animation_id`
(`entity+0xB0`): **0=DOWN 2=RIGHT 4=UP 6=LEFT** (same ids in the walk and idle groups).
Game guide: "Start Button - Activate the directional Grid", "Looking in a different
direction" is listed under actions that DON'T use a turn.

Timing: hold START ~8 frames, press the direction ~8 frames, release, settle ~20.

Env actions: `TURN_UP`(8) `TURN_DOWN`(9) `TURN_LEFT`(10) `TURN_RIGHT`(11).

> Bug caught during bring-up: the first cut mapped action→direction by index and
> every turn landed 90° off (TURN_DOWN faced RIGHT). The action-name order is
> (UP, DOWN, LEFT, RIGHT) but the dir-index order is (DOWN=0 RIGHT=1 UP=2 LEFT=3),
> so a `TURN_ACTION_DIR = (2, 0, 3, 1)` remap is required.

### 8b. Enemy observation (`GameStateReader.enemies()`)

```
for each active_monster_ptrs[i] (entity_table_hdr @ DUNGEON+0x12B28, ptrs @ +0x50):
    info = *(ent+0xB4)
    enemy iff info.is_not_team_member (0x6) AND NOT info.is_ally (0x8)
    hp @ info+0x10, pos @ ent+0x4/+0x6
```

`DungeonState` gains: `facing`, `enemy_count`, `enemy_hp` (nearest), `enemy_dist`
(manhattan), `enemy_adjacent`, `enemy_in_front` (nearest enemy on the tile the leader
faces). `vector()` is now 31 dims; the env observation is 19 int32 dims:
`[x, y, facing, enemy_hp, enemy_dist, enemy_in_front, enemy_adjacent, (id, pp, usable)×4]`.

### 8c. `current_active_entity` can point at the WRONG monster

During attack animations, `current_active_entity` (DUNGEON+0xC4) points at the
**enemy** for ~20–80 frames (it returns to the leader around +90f). The old `_last`
cache only handled the null case — a stale wrong-entity read showed the leader "taking
21 damage" that was actually the enemy's HP (id 438 vs 249). Fix: validate
`info.is_team_leader` (0x7) before trusting the entity; otherwise fall back to the cache.
`MOVE_SETTLE` is 100 frames so the post-step read sees the leader again (and its
post-damage HP), keeping damage attribution in the same step.

### 8d. Combat reward (elegant: eliminating, not kill-maxing)

```
reward = -1 (step) + 50 × new_kills - 2 × damage_taken + 100 (stairs) / -100 (defeat)
```

- Kills are credited when an enemy's HP hits 0 **and** never double-counted (per-addr
  `_fainted` set). Fainted enemies despawn from the active list quickly, so the env
  samples `enemies()` every 12 frames during the MOVE settle.
- Damage taken = leader HP drop since the last step (`prev_leader_hp` tracked per
  episode). Punishing HP loss (and defeat at -100) rewards *clean* kills over trading
  blows — the opposite of a naive kill-maximizer.
- `info` now carries `kills`, `damage_taken`, `new_kills`, `dmg` per step.

Verified end-to-end: aim (TURN_DOWN → `enemy_in_front=1`), then
`MOVE1 #1: dmg=2 hp33→31`, `MOVE1 #2: enemy 12→1`, `MOVE1 #3: kills=1` —
final `kills=1, damage_taken=2`.
