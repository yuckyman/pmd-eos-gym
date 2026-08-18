# Bag menu macros — item eat / use / throw

Empirical notes for `PmdEnv` ITEM_* actions (`Discrete(34)` ids 22–33). Same
class of work as [attack-moves.md](attack-moves.md): a bootstrapped DS-menu
actuator, not something Q should learn.

**Status: coded, not live-verified.** `ITEM_MACROS_READY` in
`src/environment/items.py` is **`False`**. Item actions stay in the Discrete
space so the layout is stable, but `action_mask` is 0 until a savestate run
confirms the timings below. Combat / loot / maze wrappers also AND items off.

Code: `src/environment/actuators.py` (`open_bag_menu`, `use_bag_item`),
`src/environment/items.py` (verb table + top-k ranking).

---

## 1. Button sequence (bootstrapped)

There is no keyboard shortcut for bag use in dungeon. The HUD **Items**
hit-target is on the bottom screen.

| Step | Input | Notes |
|------|--------|--------|
| Open bag | stylus tap framebuffer `(40, 220)` | `BAG_TOUCH_FB`. y≥192 is the bottom screen of the stacked 256×384 buffer. Coordinates taken from the dungeon HUD layout, **not** frame-captured yet. |
| Cursor to slot | `DOWN` × occupied-index | Occupied slots only (holes in the 50-slot array are skipped). |
| Open verb menu | `A` | Eat / Use / Throw list. Give / Place / Swap / Equip are out of v1. |
| Pick verb | `DOWN` × n, then `A` | Eat and Use are the first entry (`n=0`); Throw is one DOWN (`n=1`). This is the usual dungeon item submenu order — **unverified on Sky**. |
| Resolve | wait `MOVE_SETTLE` (100 frames) | Textboxes / throw animation. |
| Close | `B` × 3 | Extra B is cheap if already closed. |

Constants (all **unverified**; copied from X-menu / HUD guesses):

| Name | Frames | Role |
|------|--------|------|
| `BAG_MENU_HOLD` | 8 | button / stylus hold |
| `BAG_MENU_GAP` | 16 | gap after a tap |
| `BAG_MENU_SETTLE` | 40 | wait after opening the bag |
| `MOVE_SETTLE` | 100 | wait after confirming a verb (same as named-move settle) |

### How to verify (do this before flipping the flag)

1. Load `tests/scr/loot_ready.state` (or any dungeon state with a known apple / berry in slot 0).
2. Call `open_bag_menu` then screenshot / RAM-check that the Treasure Bag is up.
3. Confirm cursor `DOWN` walks occupied items, not empty holes.
4. Eat: HP or belly changes; bag qty decrements; no leftover menu.
5. Throw: projectile leaves inventory; facing 0..7 aims the throw (odd anim ids are diagonals — still slightly uncertain, see `game_state.py`).
6. Use: an orb (e.g. Rollcall) actually fires.
7. A **masked** ITEM_* step (macros off, or empty top-k) must **not** open the bag — it is a frame skip, not a WAIT.

When those hold, set `ITEM_MACROS_READY = True`. Trainers do not need a new action space.

---

## 2. Item-id → legal verbs

Bootstrapped from pmdsky-debug `enum item_id` (NA/US). Orbs are not food;
apples are not orbs. Mask the wrong verb rather than let Q open the wrong
submenu.

| Verb | Item id ranges (inclusive) | Examples |
|------|----------------------------|----------|
| eat | 82–140, 141–160 | apples, berries, seeds, gums / drinks |
| use | 278–360, 200–230 | wonder orbs; glasses/scarves (conservative) |
| throw | almost everything (`can_throw=True` if `item_id > 0`) | sticks/rocks (1–20) rank higher when a foe is adjacent |

`item_verbs(id) -> (can_eat, can_use, can_throw)` in `environment.items`.
TMs (~360+) are out of early Destiny Tower and stay unused.

**Learned (not this table):** whether to eat *now*, throw vs tackle, orb vs MOVE1.

---

## 3. Top-k ranking (also bootstrapped)

Item actions `ITEM_{EAT,USE,THROW}_{0..3}` always refer to `obs["bag_topk"]`
rows, never raw bag index 0..49. `bag_topk_index[k]` maps back to the 50-slot
array (`-1` if unused).

Recomputed each step:

1. HP below 70% of max → edible healing items first
2. else if enemy adjacent → throwable / orb first
3. else bag order (occupied slots)

Empty top-k rows stay masked.

---

## 4. Gym contract

- ids 22–25 eat, 26–29 use, 30–33 throw (`K=4`)
- `obs["action_mask"]` / `info["action_mask"]` / `PmdEnv.action_masks()` agree
- task wrappers that AND the mask (combat, loot, maze) keep items off even after
  macros are ready, until those tasks opt in
