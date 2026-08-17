"""run_combat — combat micro-task RL (RL_SKILL_PLAN §4).

Savestate: tests/scr/combat_ready.state — leader (24,6) facing DOWN, enemy
(id 249 Water/Rock, hp 12) adjacent + directly in front. The enemy acts on
its turns (attacks back, repositions). Success measure from the plan: does RL
beat random / NO_OP on damage-per-turn, HP preserved, and defeats?

State (compact, RAM observation index map below; see rl/env_combat.py):
  hp, max_hp, belly, max_belly,
  (move_id, pp, usable) x4, facing, enemy_count,
  enemy_hp, enemy_dist, enemy_dx, enemy_dy, in_front, adjacent,
  3x3 terrain, 3x3 enemy presence

Baselines: uniform-random, always-NO_OP, always-MOVE1 (Tackle spam).
Learner: tabular Q over discretized combat features.

Usage:
    PYTHONPATH=src python3 -m run_combat [--episodes 60] [--render --pane wE:p21]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rl.env_combat import CombatEnv, ACTIONS  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = "tests/scr/combat_ready.state"
LOG_PATH = "tests/rl/combat_run.log"
Q_PATH = "tests/rl/combat_q.npy"
CSV_PATH = "tests/rl/combat_train.csv"

# prefer the container/Pi core when present (docker-compose mounts), else macOS
_CORES = (Path("/opt/cores/melondsds_libretro.so"),
          Path("dev/core-macos/melondsds_libretro.dylib"))
_ROMs = (Path("/app/roms/pmdsky.us.nds"), Path("roms/pmdsky.us.nds"))
for _p in _CORES:
    if _p.exists():
        CORE = str(_p); break
for _p in _ROMs:
    if _p.exists():
        ROM = str(_p); break

N_ACTIONS = len(ACTIONS)

LR = 0.2
GAMMA = 0.95
EPS_START = 0.4
EPS_END = 0.05
EPS_DECAY = 0.995
MAX_STEPS = 60

# observation indexes (env_combat._observe layout)
I_HP = 0
I_ENEMY_HP = 18
I_ENEMY_DX = 20
I_ENEMY_DY = 21
I_FRONT = 22
I_ADJ = 23


def hp_bucket(h: float) -> int:
    if h <= 0: return 0
    if h <= 10: return 1
    if h <= 25: return 2
    return 3


def enemy_hp_bucket(h: float) -> int:
    if h <= 0: return 0
    if h <= 3: return 1
    if h <= 7: return 2
    return 3


def sgn(v: float) -> int:
    return int(v > 0) - int(v < 0)


N_BUCKETS = (4, 4, 3, 3, 2, 2)
N_STATES = 4 * 4 * 3 * 3 * 2 * 2


def state_index(obs: np.ndarray) -> int:
    h = hp_bucket(obs[I_HP])
    eh = enemy_hp_bucket(obs[I_ENEMY_HP])
    dx = sgn(obs[I_ENEMY_DX]) + 1  # -1,0,1 -> 0,1,2
    dy = sgn(obs[I_ENEMY_DY]) + 1
    fr = int(obs[I_FRONT] > 0.5)
    ad = int(obs[I_ADJ] > 0.5)
    return (((((h * 4 + eh) * 3 + dx) * 3 + dy) * 2 + fr) * 2 + ad)


class TabularQ:
    def __init__(self) -> None:
        self.q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.eps = EPS_START

    def choose(self, s: int, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(N_ACTIONS))
        return int(np.argmax(self.q[s]))

    def update(self, s, a, r, s1, done: bool) -> None:
        target = r + (0.0 if done else GAMMA * float(np.max(self.q[s1])))
        self.q[s, a] += LR * (target - self.q[s, a])

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * EPS_DECAY)


def run_episode(env, agent, mode: str, rng, renderer=None, greedy: bool = False) -> dict:
    obs = env.reset()
    s = state_index(obs)
    total = 0.0
    info = None
    last_rend = 0.0
    for _ in range(MAX_STEPS):
        if mode == "q":
            if greedy:
                a = choose_greedy(agent, s)
            else:
                a = agent.choose(s, rng)
        elif mode == "random":
            a = int(rng.integers(N_ACTIONS))
        elif mode == "noop":
            a = N_ACTIONS - 1  # NO_OP
        elif mode == "m1":
            a = 4  # MOVE1 (Tackle)
        else:
            raise ValueError(mode)
        obs, r, done, info = env.step(a)
        total += r
        s1 = state_index(obs)
        if mode == "q":
            agent.update(s, a, r, s1, done)
        if renderer is not None and time.time() - last_rend > 0.15:
            renderer.frame(env.frame())
            last_rend = time.time()
        s = s1
        if done:
            break
    return {
        "steps": info["steps"], "kills": info["kills"],
        "damage_dealt": info["damage_dealt"],
        "damage_taken": info["damage_taken"],
        "wasted": info["wasted_moves"], "total": total,
        "hp": info["hp"], "win": int(info["kills"] > 0),
    }


def choose_greedy(agent, s: int) -> int:
    return int(np.argmax(agent.q[s]))


def averaged(env, agent, mode: str, n: int, rng, renderer=None,
             greedy: bool = False) -> dict:
    res = [run_episode(env, agent, mode, rng, renderer, greedy) for _ in range(n)]
    return {k: float(np.mean([r[k] for r in res])) for k in
            ("steps", "kills", "damage_dealt", "damage_taken", "wasted",
             "total", "win")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--budget-min", type=float, default=0.0,
                    help="wall-clock training budget in minutes (0 = episode-count only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=Q_PATH,
                    help="where to save/load the Q table (~.npz for meta)")
    ap.add_argument("--resume", action="store_true",
                    help="load an existing checkpoint Q before training")
    ap.add_argument("--state", default=STATE,
                    help="savestate: combat_ready.state (aligned) or "
                         "combat_approach.state (enemy dist 3)")
    ap.add_argument("--tag", default=None, help="log tag")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--pane", default="wE:p21")
    args = ap.parse_args()

    from rl.lock import acquire as _acq, release as _rel  # noqa: E402
    _acq()
    renderer = None
    if args.render:
        from rl.render import RenderMode, Renderer  # noqa: E402
        renderer = Renderer(mode=RenderMode.BARE, pane=args.pane)
        print(f"[run_combat] rendering to pane {args.pane}", flush=True)
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOG_PATH, "a")

    def log(line: str) -> None:
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    log(f"\n===== combat micro-task run {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"tag={args.tag or Path(args.state).name} =====")
    log(f"state: {args.state}  episodes: {args.episodes}  "
        f"budget: {args.budget_min or 'unbounded'}min  seed: {args.seed}")
    rng = np.random.default_rng(args.seed)
    env = CombatEnv(state_path=args.state, rom_path=ROM, core_path=CORE,
                    max_steps=MAX_STEPS)

    # -------- baselines --------
    log("-- baselines --")
    base = {}
    for name in ("random", "noop", "m1"):
        ev = averaged(env, None, name, 5, rng, renderer)
        base[name] = ev
        log(f"[{name}] reward={ev['total']:+.1f} win={ev['win']:.2f} "
            f"dmg={ev['damage_dealt']:.1f} taken={ev['damage_taken']:.1f} "
            f"wasted={ev['wasted']:.1f} steps={ev['steps']:.0f}")

    # -------- training --------
    log(f"\n-- training tabular Q ({args.episodes} eps) --")
    agent = TabularQ()
    started_ep = 1
    csv_new = not Path(CSV_PATH).exists()
    csv_fh = open(CSV_PATH, "a", buffering=1)
    if csv_new:
        csv_fh.write("ep,reward,win,dmg,taken,wasted,steps,eps\n")
    if args.resume and Path(args.checkpoint).exists():
        try:
            d = np.load(args.checkpoint, allow_pickle=True)[()]
            agent.q = d["q"]
            started_ep = int(d.get("ep", 1))
            log(f"resumed Q from {args.checkpoint} (ep {started_ep})")
        except Exception:
            agent.q = np.load(args.checkpoint)
            log(f"resumed Q (plain npy) from {args.checkpoint}")
    budget_deadline = time.time() + (args.budget_min or 0) * 60
    t0 = time.time()
    ep = started_ep
    while ep < started_ep + args.episodes:
        r = run_episode(env, agent, "q", rng, renderer)
        agent.decay()
        csv_fh.write(f"{ep},{r['total']:.1f},{r['win']},{r['damage_dealt']:.1f},"
                     f"{r['damage_taken']:.1f},{r['wasted']:.1f},{r['steps']},{agent.eps:.3f}\n")
        if ep % 10 == 0 or ep == 1:
            ev = averaged(env, agent, "q", 3, rng, renderer, greedy=True)
            log(f"  ep {ep:3d} eps={agent.eps:.2f} reward={ev['total']:+.1f} "
                f"gwin={ev['win']:.2f} dmg={ev['damage_dealt']:.1f} "
                f"taken={ev['damage_taken']:.1f} t={time.time()-t0:.0f}s")
        if (args.budget_min and ep % 50 == 0) or ep % 200 == 0:
            np.save(args.checkpoint, {"q": agent.q, "ep": ep + 1})
            log(f"  checkpoint -> {args.checkpoint} (ep {ep})")
        if args.budget_min and time.time() > budget_deadline:
            log(f"  budget ({args.budget_min}min) hit at ep {ep}")
            break
        ep += 1
    env.close()
    np.save(args.checkpoint, {"q": agent.q, "ep": ep + 1})
    csv_fh.close()
    log(f"Q saved -> {args.checkpoint}  episodes csv -> {CSV_PATH}")

    # -------- greedy eval
    log("\n-- evaluate (greedy) --")
    env = CombatEnv(state_path=args.state, rom_path=ROM, core_path=CORE,
                    max_steps=MAX_STEPS)
    ev = averaged(env, agent, "q", 10, rng, renderer, greedy=True)
    log(f"[greedy q] win_rate={ev['win']:.2f} reward={ev['total']:+.1f} "
        f"dmg={ev['damage_dealt']:.1f} taken={ev['damage_taken']:.1f} "
        f"wasted={ev['wasted']:.1f} steps={ev['steps']:.0f} "
        f"dpt={ev['damage_dealt']/max(ev['steps'],1):.2f}")
    env.close()

    # -------- summary
    log("\n-- summary (win% | dmg | hp_taken | dpt) --")
    for name in ("random", "noop", "m1"):
        b = base[name]
        log(f"{name:<6}: {b['win']:.0%}/{b['damage_dealt']:.1f}/{b['damage_taken']:.1f}/"
            f"{b['damage_dealt']/max(b['steps'],1):.2f}")
    log(f"Q(greedy): {ev['win']:.2f}/{ev['damage_dealt']:.1f}/{ev['damage_taken']:.1f}/"
        f"{ev['damage_dealt']/max(ev['steps'],1):.2f}")
    # the plan's success measure: RL > random and NO_OP on damage+HP+defeats
    wins_random = base['random']['win']
    wins_noop = base['noop']['win']
    beats = (ev['win'] > max(wins_random, wins_noop)
             and ev['damage_taken'] <= max(base['random']['damage_taken'],
                                           base['noop']['damage_taken']) + 0.01)
    log(f"VERDICT: {'RL beats random/no-op (win rate + HP preserved)' if beats
        else 'RL not better than baselines yet'}")
    # note: m1 (always-Tackle) is a strong trivial heuristic in the aligned
    # micro-task; the approach variant (enemy not aligned) is where RL must
    # win without trivial rules.

    if renderer is not None:
        renderer.close()
    _rel()
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())