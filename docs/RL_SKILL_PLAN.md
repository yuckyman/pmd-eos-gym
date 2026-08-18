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

The pragmatic conclusion: **do not RL shortest-path-to-a-visible-target.**
BFS wins the moment the minimap shows the stairs. Point RL at the parts with
no trivial heuristic: **fog exploration**, **combat**, and **item grab/use**.

Hidden ``gen_info.stairs_pos`` is a cheat (known through walls). The agent
may only see stairs as the revealed minimap square (``f_stairs`` ∧ revealed).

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
| Navigate — explore | **Learned frontier selection + committed BFS** | learn branch strategy; execute paths reliably |
| Navigate — stairs known | **BFS** on revealed walkable tiles | human sees the blue square and walks |
| Combat | RL | no trivial rule |
| Loot — grab / skip / **use** | RL | item value; using is its own decision |
| Overworld / dialogue | Macros + RL later | strategic choices, not buttons |

A **context selector** (`src/agents/skills.py`) picks the active skill:

1. `combat` if an enemy is adjacent
2. `loot` if an item is on-tile or adjacent (grab/skip/use)
3. `nav_bfs` if the minimap stairs square is revealed
4. `nav_explore` otherwise

`--task stairs` (tabular Q over leader `(x,y)`) is the **legacy combined wanderer**.
Do not spend budget trying to make it generalize.

Explore uses an 8-weight linear Q model over candidate frontiers (distance,
door/corridor, heading continuity, reversal, native `f_visited`, nearby fog,
and failures). It updates online when a committed frontier ends, explores with
epsilon 0.10, and checkpoints at stairs/faint. Plain BFS executes the chosen
route; immediate reversal is disallowed while another reachable frontier
exists. This is deliberately not a position table and transfers across floors.

## 4. Combat micro-task (first RL target)

Isolate the combat skill. A savestate with an enemy adjacent; the agent
chooses an action; reward on damage/defeat minus HP loss.

- Observation: leader HP/belly, enemy HP/distance/direction, leader moves+PP,
  map-grid neighborhood channel (enemy on tile).
- Actions: `MOVE1..MOVE4` (only while PP > 0), regular attack (`A` / bump),
  d-pad, turns. Q argmax is masked — 0-PP slots are never selected.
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
- **Use** is not in the current env. Grab/skip is the first loot head; a later
  micro-task opens the bag (item with a real use: apple, orb, thrown) so the
  policy can choose consume / hold / toss, not just walk onto a tile.

## 6. Navigation: explore (RL later) + BFS once revealed

**Deployed stairs skill:** if `f_stairs` is set on a revealed tile, BFS to it
over revealed walkable tiles (`FrontierExplorer`, `last_skill="bfs"`). This is
the layperson looking at the blue square. It is not a Q table.

**Explore skill (stairs unknown):** frontier expansion is the baseline
(revealed floor that borders unexplored walkable). RL later:

- **Behavior-clone the frontier**: record `(fog-grid → action)` while it
  explores, pre-train, then Q-learn only while stairs are *not* revealed.
- Never train a policy to path to hidden `stairs_pos`.
- Handoff is hard: the selector switches to BFS the step the square appears.

`--task maze` is the explore-learner sandbox (fog obs, novelty reward). It
must not be the thing that walks to stairs after discovery.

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
| Frontier gets blocked by corridor enemies | fixed | `_approach_blocking_enemy()` + inline combat when bumping a blocker |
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
| **Stairs beeline** | DONE | Frontier BFS once minimap `f_stairs` is revealed; explore otherwise. `select_skill` interrupt order combat > loot > bfs > explore |
| **Destiny Tower F1→F2 (learned frontier)** | DONE | 171 steps headless; 288 with SDL; `play_1786981745.state` |
| **Explore pacing / 2-tile overshoot** | fixed | `step_one_tile()` releases d-pad on first RAM tile transition |
| **Combat Q pacing (adjacent)** | fixed | mask greedy Q to attack actions when `enemy_adjacent`; heuristic until `Q_WARM` visits |
| **Three-enemy surround (turn spam)** | fixed | `target_in_front(enemy_xy)`, bump into foe, sticky `_combat_target` |
| **Heal/wait A+B + lure shaping** | DONE | `--heal`: attract −20, lure-kill +80, dual-kill tiebreaker |
| **`--endless` explore** | DONE | faint → save weights → reload savestate; bottom-screen SDL; no learning window |
| **Learning dashboard (`--learning-window`)** | DONE | second SDL process; `tests/rl/learning_live.json` telemetry |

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