"""run_loot — loot micro-task RL (RL_SKILL_PLAN §5).

Savestate: tests/scr/loot_ready.state — leader (21,24) facing LEFT, POKÉ
(id 183) on the floor at (21,25). Pickup = walk onto the tile (auto, money
0→37). Success measure: value collected vs random / NO_OP.

Baselines: uniform-random, always-NO_OP, always-DOWN (trivial walk-on).
Learner: tabular Q over discretized loot features.

Usage:
    PYTHONPATH=src python3 -m run_loot [--episodes 80] [--render --pane wE:p21]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rl.env_loot import LootEnv, ACTIONS  # noqa: E402

CORE = "dev/core-macos/melondsds_libretro.dylib"
ROM = "roms/pmdsky.us.nds"
STATE = "tests/scr/loot_ready.state"
LOG_PATH = "tests/rl/loot_run.log"
Q_PATH = "tests/rl/loot_q.npy"
CSV_PATH = "tests/rl/loot_train.csv"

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
EPS_DECAY = 0.99
MAX_STEPS = 20

# observation indexes (env_loot._observe)
I_FACING = 2
I_DX = 5
I_DY = 6
I_FRONT = 8
I_ADJ = 9
I_PRESENT = 10


def sgn(v: float) -> int:
    return int(v > 0) - int(v < 0)


# facing(4) x dx(3) x dy(3) x front(2) x adj(2) x present(2) = 288
N_STATES = 4 * 3 * 3 * 2 * 2 * 2


def state_index(obs: np.ndarray) -> int:
    facing = int(obs[I_FACING]) if 0 <= obs[I_FACING] < 4 else 0
    dx = sgn(obs[I_DX]) + 1
    dy = sgn(obs[I_DY]) + 1
    fr = int(obs[I_FRONT] > 0.5)
    ad = int(obs[I_ADJ] > 0.5)
    pr = int(obs[I_PRESENT] > 0.5)
    return (((((facing * 3 + dx) * 3 + dy) * 2 + fr) * 2 + ad) * 2 + pr)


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


def choose_greedy(agent, s: int) -> int:
    return int(np.argmax(agent.q[s]))


def run_episode(env, agent, mode: str, rng, renderer=None, greedy: bool = False) -> dict:
    obs = env.reset()
    s = state_index(obs)
    total = 0.0
    info = None
    last_rend = 0.0
    for _ in range(MAX_STEPS):
        if mode == "q":
            a = choose_greedy(agent, s) if greedy else agent.choose(s, rng)
        elif mode == "random":
            a = int(rng.integers(N_ACTIONS))
        elif mode == "noop":
            a = N_ACTIONS - 1
        elif mode == "down":
            a = 1  # DOWN onto the POKÉ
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
        "steps": info["steps"], "picked": info["picked"],
        "money": info["money_gained"], "total": total,
        "win": int(info["picked"] > 0),
    }


def averaged(env, agent, mode: str, n: int, rng, renderer=None,
             greedy: bool = False) -> dict:
    res = [run_episode(env, agent, mode, rng, renderer, greedy) for _ in range(n)]
    return {k: float(np.mean([r[k] for r in res])) for k in
            ("steps", "picked", "money", "total", "win")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--budget-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=Q_PATH)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--state", default=STATE)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--pane", default="wE:p21")
    args = ap.parse_args()

    from rl.lock import acquire as _acq, release as _rel  # noqa: E402
    _acq()
    renderer = None
    if args.render:
        from rl.render import RenderMode, Renderer  # noqa: E402
        renderer = Renderer(mode=RenderMode.BARE, pane=args.pane)
        print(f"[run_loot] rendering to pane {args.pane}", flush=True)
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOG_PATH, "a")

    def log(line: str) -> None:
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    log(f"\n===== loot micro-task run {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"tag={args.tag or Path(args.state).name} =====")
    log(f"state: {args.state}  episodes: {args.episodes}  "
        f"budget: {args.budget_min or 'unbounded'}min  seed: {args.seed}")
    rng = np.random.default_rng(args.seed)
    env = LootEnv(state_path=args.state, rom_path=ROM, core_path=CORE,
                  max_steps=MAX_STEPS)

    log("-- baselines --")
    base = {}
    for name in ("random", "noop", "down"):
        ev = averaged(env, None, name, 5, rng, renderer)
        base[name] = ev
        log(f"[{name}] reward={ev['total']:+.1f} win={ev['win']:.2f} "
            f"money={ev['money']:.1f} steps={ev['steps']:.0f}")

    log(f"\n-- training tabular Q ({args.episodes} eps) --")
    agent = TabularQ()
    started_ep = 1
    csv_new = not Path(CSV_PATH).exists()
    csv_fh = open(CSV_PATH, "a", buffering=1)
    if csv_new:
        csv_fh.write("ep,reward,win,money,steps,eps\n")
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
        csv_fh.write(f"{ep},{r['total']:.1f},{r['win']},{r['money']:.1f},"
                     f"{r['steps']},{agent.eps:.3f}\n")
        if ep % 10 == 0 or ep == 1:
            ev = averaged(env, agent, "q", 3, rng, renderer, greedy=True)
            log(f"  ep {ep:3d} eps={agent.eps:.2f} reward={ev['total']:+.1f} "
                f"gwin={ev['win']:.2f} money={ev['money']:.1f} "
                f"t={time.time()-t0:.0f}s")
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

    log("\n-- evaluate (greedy) --")
    env = LootEnv(state_path=args.state, rom_path=ROM, core_path=CORE,
                  max_steps=MAX_STEPS)
    ev = averaged(env, agent, "q", 10, rng, renderer, greedy=True)
    log(f"[greedy q] win_rate={ev['win']:.2f} reward={ev['total']:+.1f} "
        f"money={ev['money']:.1f} steps={ev['steps']:.0f}")
    env.close()

    log("\n-- summary (win% | money | steps) --")
    for name in ("random", "noop", "down"):
        b = base[name]
        log(f"{name:<6}: {b['win']:.0%}/{b['money']:.1f}/{b['steps']:.0f}")
    log(f"Q(greedy): {ev['win']:.2f}/{ev['money']:.1f}/{ev['steps']:.0f}")
    beats = ev["win"] > base["random"]["win"] and ev["win"] > base["noop"]["win"]
    log(f"VERDICT: {'RL beats random/no-op (pickup rate)' if beats
        else 'RL not better than baselines yet'}")
    log("note: always-DOWN is the trivial walk-on heuristic for this adjacent "
        "POKÉ state; a skip-worthy / multi-item floor is the real test.")

    if renderer is not None:
        renderer.close()
    _rel()
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
