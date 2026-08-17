# RL Skill Hierarchy Plan (pmd-agent)

Status: ACTIVE. Living document — update it as work progresses. Log snags and
optimizations to circle back to in section 8.

---

## 1. Motivation

Three RL experiments (tabular Q, tile-coded linear Q, and clipped linear Q)
**all failed to reach the stairs at greedy** (0% on both the train floor and a
held-out floor). The hand-coded frontier explorer reaches 100% in 142–166
steps. Each failure was technical (menu noise, per-step cost, Q overflow,
stuck-at-greedy) and fixed — but the root issue remained: **shallow Q-learning
cannot learn robust maze navigation from scratch with ~80 episodes / 25-minute
budgets on this emulator.**

The pragmatic conclusion: do not spend RL on problems that a good heuristic
already solves. **Point RL at tasks with no trivial heuristic** (combat,
looting), and use the competitive pieces as building blocks in a skill
hierarchy.

## 2. What we learned (evidence)

| Config | Train reach (eps-greedy) | Greedy reach F1/F2 |
|--------|--------------------------|--------------------|
| Tabular Q (8 actions) | ~100% during training | 0% / 0% |
| Linear Q, clipped (movement-only) | early ok, then stuck | 0% / 0% |
| Frontier explorer (heuristic) | — | **100% / 100%** |

Key metrics that diagnosed the failures: `modal_exits` (menu spam) and
`failed_moves` (move spam) with the 8-action space; then "stuck events" with
movement-only (the env's stuck-detector fired constantly at greedy).

## 3. The skill hierarchy

| Skill | Implementation | Why |
|-------|----------------|-----|
| Navigate (find stairs) | Frontier explorer; later RL warm-started by it | Frontier already wins |
| Combat | RL (new) | No trivial rule |
| Loot | RL (new) | No trivial rule: item value |
| Overworld / dialogue | Macros + RL later | Strategic choices, not buttons |

A **context selector** reads the location + surroundings and picks the active
skill (dungeon vs town; enemy adjacent; item on tile; stairs revealed).

## 4. Combat micro-task (first RL target)

Isolate the combat skill. A savestate with an enemy adjacent; the agent
chooses an action; reward on damage/defeat minus HP loss.

- Observation: leader HP/belly, enemy HP/distance/direction, leader moves+PP,
  map-grid neighborhood channel (enemy on tile).
- Actions: `MOVE1..MOVE4` (use move), normal attack, move away. (?)
- Reward: +damage dealt, +defeat bonus, −HP lost, −wasted move (PP spent, no
  damage).
- Success measure: RL beats random/no-op on damage-per-turn, HP preserved,
  defeats.
- Verification path: capture frames to the visual pane.

## 5. Loot micro-task (second RL target)

Isolate the loot skill. An item on/near the leader's tile; the agent decides
pick-up vs skip.

- Savestate: `tests/scr/loot_ready.state` — walk-to-meet from exp_0300, no
  teleports. Leader (21,24) facing LEFT; POKÉ (id 183, qty 11 → 37 money) on
  the floor at (21,25). Pickup is automatic on entering the tile.
- Observation: money (`MONEY_CARRIED` @ `0x22A4BB8`), bag count (`BAG_ITEMS`
  @ `0x22A3824`), nearest floor item via **tile.object** (id/qty/dx/dy),
  3x3 terrain + item presence. `item_ptrs` is stale after pickup — do not
  use it as the on-floor signal.
- Actions: `UP/DOWN/LEFT/RIGHT/NO_OP`. Pickup = walk onto the tile (16f hold
  + 12f settle; 8f hold does not register on a fresh load).
- Reward: +money gained, −step cost.
- Success measure: value collected vs random / no-op. always-DOWN is the
  trivial walk-on heuristic (Tackle-spam analogue).
- Hole: this floor's only item is money, skip has no competing value. Next
  loot state wants a berry / skip-worthy item, or multiple items.

## 6. Navigation: the frontier + warm-start booster

Keep the frontier as the navigation skill. Later, if navigation becomes
learned:

- **Behavior-clone the frontier**: run it, record `(state → action)` pairs,
  pre-train the Q/policy to match (warm start), then continue Q-learning.
- RL then refines a competent policy instead of re-inventing one.

## 7. Stress tests on the frontier skill

With navigation solid, stress it:

- **Multi-floor**: descend floors (frontier descends reliably), generate
  floor_3–5 savestates, measure frontier steps each floor.
- **Destiny Tower**: RAM-warp into dungeon 104 (dungeon id @
  `DUNGEON_PTR+0x748`, floor @ +0x749, floors+1 @ +0x2CAF4 = 100), savestate
  as `destiny_F{n}.state`; stress the frontier on the 99-floor hard dungeon.
  Faithful variant: cheat-unlock → real entry → then warp deep.

## 8. Snags & Optimizations log (circle back)

| Item | Status | Note |
|------|--------|------|
| `current_active_entity` null ~10f after actions | fixed | settle frames + cache |
| Hydra: moves in the base action space open menus | fixed | movement-only action mode |
| Per-step Q cost (dense tile features) | fixed | sparse active-indices + cache (9x) |
| Max-Q overestimation overflow | fixed | Q_CLIP on bootstrap + delta |
| Stuck-at-greedy (leader freezes, dir presses no-op) | OPEN | revisit: turn-settle, unstick, or persistent eps |
| Episodic budget too small for RL to converge | OPEN | faster sim / longer budget / warm-start |
| Partner-swap corrupts reads | fixed | leader via active-monster table + is_team_leader |
| `fit_placement` clipping (watch) | fixed | fit_size + env margins |
| herdr stream 500ms ack-wait | fixed | wait_ms=10, 62–73fps |
| Frontier gets blocked by corridor enemies | OPEN | fight-driver tried; revisit with combat skill |
| Leader freeze `already_acted` | PARTIAL | extra settle 24f; revisit |
| **map_grid ch6/ch7 aliasing (enemies=allies=set)** | **FIXED** | combat-research found it; two separate sets in game_state.py |
| **RAM-teleported entities desync combat targeting** | fixed (avoid) | tackling after a teleport hits nothing; enemy must reach position naturally (chase) |
| **floor_1 Shinx flees instead of fighting** | n/a | hopeless for combat RL; exp_0300 Water/Rock id 249 is the fighter |
| **Combat micro-task (aligned)** | DONE | Q greedy 100% win / 12 dmg / 0 HP lost vs random 80%/0.48dpt, noop 0% |
| **Combat micro-task (approach, dist 3)** | DONE | enemy chases onto your facing; Tackle-spam still wins (path is kind) — retest with off-column enemy later |
| render.py missing `import sys` | fixed | NameError in Renderer __init__ |
| Combat reward: kill credit during move-settle | fixed | settle-loop kill count now feeds the reward (was dropped, made kills look free) |
| Combat macro timing at its verified floor | tested | settle 100f and gap 30f are the minimum reliable values (settle 60 loses kill credit; gap 25 breaks the menu macro) |
| **item_ptrs stale after pickup** | **FIXED** (read path) | live on-floor signal is tile.object (tile+0x10, type=ITEM); map_grid ch4 now uses it |
| **loot_ready POKÉ is money, not bag** | noted | MONEY_CARRIED 0→37; bag stays 0; qty 11 → MONEY_QUANTITY_TABLE[11]=37 |
| **DOWN 8f hold on loot_ready** | **fixed** | 8f does not register on a fresh load; use 16f+12f (combat turn timing) |
| **Loot micro-task (adjacent POKÉ)** | DONE | Q greedy 100% / 37 money / 1 step vs random 40%/14.8, noop 0%; matches always-DOWN. Berry/skip state next |

## 9. Long-attended runs (host or Pi/container)

The combat run can go unattended for hours on one command (container paths
auto-detected; the RL lock keeps a single emulator owner). Checkpoints +
`--resume` mean an interrupted run picks up where it stopped; per-episode CSV
supports later plotting; progress evals are greedy (deterministic).

```bash
# host (macOS)
PYTHONPATH=src nohup python3 src/run_combat.py --budget-min 240 \
    --state tests/scr/combat_ready.state --tag overnight --checkpoint tests/rl/combat_q.npz &

# Pi / container (auto-uses /opt/cores core + /app/roms; headless)
docker compose run --rm agent python3 -m run_combat --budget-min 240 \
    --state tests/scr/combat_approach.state --tag pi-night --checkpoint /app/tests/rl/combat_q.npz

# resume after an interrupt
python3 -m run_combat --resume --budget-min 240 --checkpoint tests/rl/combat_q.npz ...
```

Artifacts: `tests/rl/combat_q.npy` (npz: `q` + `ep`), `tests/rl/combat_train.csv`
(reward/win/dmg/steps/eps per episode), `tests/rl/combat_run.log`.