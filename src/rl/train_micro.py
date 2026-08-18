"""Shared tabular-Q training loop for combat and loot micro-tasks."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from agents.combat import (
    ATTACK_ACTION,
    COMBAT_N_STATES,
    N_ACTIONS,
    WAIT,
    combat_state_index,
    legal_actions,
    masked_argmax,
)
from environment.actions import DIR_DOWN, encode_action
from rl.paths import rl_dir

LR = 0.2
GAMMA = 0.95
EPS_START = 0.4
EPS_END = 0.05


class TabularQ:
    def __init__(self, n_states: int, n_actions: int, eps_decay: float = 0.995) -> None:
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.eps = EPS_START
        self._eps_decay = eps_decay

    def choose(self, s: int, rng: np.random.Generator, n_actions) -> int:
        if isinstance(n_actions, int):
            legal = list(range(n_actions))
        else:
            legal = list(n_actions)
        if not legal:
            return 0
        if rng.random() < self.eps:
            return int(legal[rng.integers(len(legal))])
        return int(masked_argmax(self.q[s], legal))

    def update(self, s, a, r, s1, done: bool, legal_next=None) -> None:
        if done:
            nxt = 0.0
        elif legal_next:
            nxt = max(float(self.q[s1, i]) for i in legal_next)
        else:
            nxt = float(np.max(self.q[s1]))
        self.q[s, a] += LR * (r + GAMMA * nxt - self.q[s, a])

    def decay(self) -> None:
        self.eps = max(EPS_END, self.eps * self._eps_decay)


# --- combat discretization -------------------------------------------------

COMBAT_N_ACTIONS = N_ACTIONS
COMBAT_MAX_STEPS = 60
COMBAT_BASELINES = ("random", "noop", "atk")
COMBAT_EPS_DECAY = 0.995


def _legal(env, state=None):
    if hasattr(env, "action_masks"):
        mask = np.asarray(env.action_masks())
        ids = [i for i, v in enumerate(mask) if v]
        if ids:
            return ids
    if state is not None:
        return legal_actions(state)
    return list(range(N_ACTIONS))


def combat_action(
    env, mode: str, agent, s: int, rng: np.random.Generator, greedy: bool = False,
) -> int:
    st = env.unwrapped.reader.read_state() if hasattr(env, "unwrapped") else env.reader.read_state()
    legal = _legal(env, st)
    if mode == "q":
        if greedy:
            return int(masked_argmax(agent.q[s], legal))
        return agent.choose(s, rng, legal)
    if mode == "random":
        return int(legal[rng.integers(len(legal))])
    if mode == "noop":
        return WAIT if WAIT in legal else legal[-1]
    if mode in ("atk", "m1"):
        return ATTACK_ACTION if ATTACK_ACTION in legal else legal[0]
    raise ValueError(mode)


def run_combat_episode(env, agent, mode: str, rng, renderer=None, greedy: bool = False) -> dict:
    obs, info = env.reset()
    s = combat_state_index(obs)
    total = 0.0
    info = info
    for _ in range(COMBAT_MAX_STEPS):
        a = combat_action(env, mode, agent, s, rng, greedy=greedy)
        obs, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        total += r
        s1 = combat_state_index(obs)
        if mode == "q" and not greedy:
            agent.update(s, a, r, s1, done, legal_actions(info["dungeon"]))
        s = s1
        if done:
            break
    return {
        "steps": info["steps"],
        "kills": info["kills"],
        "damage_dealt": info["damage_dealt"],
        "damage_taken": info["damage_taken"],
        "wasted": info["wasted_moves"],
        "total": total,
        "hp": info["hp"],
        "win": int(info["kills"] > 0),
    }


def combat_averaged(env, agent, mode: str, n: int, rng, renderer=None, greedy: bool = False) -> dict:
    res = [run_combat_episode(env, agent, mode, rng, renderer, greedy) for _ in range(n)]
    keys = ("steps", "kills", "damage_dealt", "damage_taken", "wasted", "total", "win")
    return {k: float(np.mean([r[k] for r in res])) for k in keys}


def train_combat(env, args, rng, renderer, log) -> int:
    log_path = str(rl_dir() / "combat_run.log")
    q_path = args.checkpoint or str(rl_dir() / "combat_q.npy")
    csv_path = str(rl_dir() / "combat_train.csv")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    log("-- baselines --")
    base = {}
    for name in COMBAT_BASELINES:
        ev = combat_averaged(env, None, name, 5, rng, renderer)
        base[name] = ev
        log(
            f"[{name}] reward={ev['total']:+.1f} win={ev['win']:.2f} "
            f"dmg={ev['damage_dealt']:.1f} hp_lost={ev['damage_taken']:.1f}"
        )

    log(f"\n-- training tabular Q ({args.episodes} eps) --")
    agent = TabularQ(COMBAT_N_STATES, COMBAT_N_ACTIONS, COMBAT_EPS_DECAY)
    started_ep = 1
    if args.resume and Path(q_path).exists():
        try:
            d = np.load(q_path, allow_pickle=True)[()]
            agent.q = d["q"]
            started_ep = int(d.get("ep", 1))
            log(f"resumed Q from {q_path} (ep {started_ep})")
        except Exception:
            agent.q = np.load(q_path)
            log(f"resumed Q (plain) from {q_path}")
        want = (COMBAT_N_STATES, COMBAT_N_ACTIONS)
        if getattr(agent.q, "shape", None) != want:
            log(
                f"checkpoint shape {getattr(agent.q, 'shape', None)} != {want}; "
                "starting fresh"
            )
            agent = TabularQ(COMBAT_N_STATES, COMBAT_N_ACTIONS, COMBAT_EPS_DECAY)
            started_ep = 1

    csv_new = not Path(csv_path).exists()
    csv_fh = open(csv_path, "a", buffering=1)
    if csv_new:
        csv_fh.write("ep,reward,win,dmg,hp_lost,steps,eps\n")

    budget_deadline = time.time() + (args.budget_min or 0) * 60
    t0 = time.time()
    ep = started_ep
    while ep < started_ep + args.episodes:
        r = run_combat_episode(env, agent, "q", rng, renderer)
        agent.decay()
        csv_fh.write(
            f"{ep},{r['total']:.1f},{r['win']},{r['damage_dealt']:.1f},"
            f"{r['damage_taken']:.1f},{r['steps']},{agent.eps:.3f}\n"
        )
        if ep % 10 == 0 or ep == 1:
            ev = combat_averaged(env, agent, "q", 3, rng, renderer, greedy=True)
            log(
                f"  ep {ep:3d} eps={agent.eps:.2f} reward={ev['total']:+.1f} "
                f"gwin={ev['win']:.2f} dmg={ev['damage_dealt']:.1f} t={time.time()-t0:.0f}s"
            )
        if (args.budget_min and ep % 50 == 0) or ep % 200 == 0:
            np.save(q_path, {"q": agent.q, "ep": ep + 1})
        if args.budget_min and time.time() > budget_deadline:
            log(f"  budget ({args.budget_min}min) hit at ep {ep}")
            break
        ep += 1
    np.save(q_path, {"q": agent.q, "ep": ep + 1})
    csv_fh.close()
    log(f"Q saved -> {q_path}")

    log("\n-- evaluate (greedy) --")
    ev = combat_averaged(env, agent, "q", 10, rng, renderer, greedy=True)
    log(
        f"[greedy q] win_rate={ev['win']:.2f} reward={ev['total']:+.1f} "
        f"dmg={ev['damage_dealt']:.1f} hp_lost={ev['damage_taken']:.1f}"
    )
    log("\n-- summary (win% | dmg | hp lost) --")
    for name in COMBAT_BASELINES:
        b = base[name]
        log(f"{name:<6}: {b['win']:.0%}/{b['damage_dealt']:.1f}/{b['damage_taken']:.1f}")
    log(f"Q(greedy): {ev['win']:.2f}/{ev['damage_dealt']:.1f}/{ev['damage_taken']:.1f}")
    beats = (
        ev["win"] > base["random"]["win"]
        and ev["damage_dealt"] > base["random"]["damage_dealt"]
    )
    log(f"VERDICT: {'RL beats random on win+dmg' if beats else 'RL not better than baselines yet'}")
    return 0


# --- loot discretization -----------------------------------------------------

LOOT_N_ACTIONS = N_ACTIONS
LOOT_MAX_STEPS = 20
LOOT_BASELINES = ("random", "noop", "down")
LOOT_EPS_DECAY = 0.99
LOOT_N_STATES = 8 * 3 * 3 * 2 * 2 * 2
DOWN_ACTION = encode_action("walk", dir=DIR_DOWN)


def _sgn(v: float) -> int:
    return int(v > 0) - int(v < 0)


def loot_state_index(obs) -> int:
    if isinstance(obs, dict):
        leader = obs["leader"]
        facing = int(leader[2]) if 0 <= leader[2] < 8 else 0
        items = obs["items"]
        dx = dy = 0.0
        if float(items[0, 0]) > 0.5:
            dx = float(items[0, 3]) - float(leader[0])
            dy = float(items[0, 4]) - float(leader[1])
        fr = int(float(leader[23]) > 0.5)  # item_on_tile used as "front-ish" if in_front missing
        # leader[22] = item_adjacent, [23] = item_on_tile; item_in_front isn't in leader vec
        ad = int(float(leader[22]) > 0.5)
        pr = int(float(leader[20]) > 0.5)
        # approximate in-front from facing + dx/dy
        from environment.actions import DIR_STEP_8
        if 0 <= facing < 8:
            fdx, fdy = DIR_STEP_8[facing]
            fr = int(dx == fdx and dy == fdy)
        return (((((facing * 3 + (_sgn(dx) + 1)) * 3 + (_sgn(dy) + 1)) * 2 + fr) * 2 + ad) * 2 + pr)
    facing = int(obs[2]) if 0 <= obs[2] < 8 else 0
    dx = _sgn(obs[5]) + 1
    dy = _sgn(obs[6]) + 1
    fr = int(obs[8] > 0.5)
    ad = int(obs[9] > 0.5)
    pr = int(obs[10] > 0.5)
    return (((((facing * 3 + dx) * 3 + dy) * 2 + fr) * 2 + ad) * 2 + pr)


def loot_action(mode: str, rng: np.random.Generator, env=None) -> int:
    legal = _legal(env) if env is not None else list(range(LOOT_N_ACTIONS))
    if mode == "random":
        return int(legal[rng.integers(len(legal))])
    if mode == "noop":
        return WAIT if WAIT in legal else legal[-1]
    if mode == "down":
        return DOWN_ACTION if DOWN_ACTION in legal else legal[0]
    raise ValueError(mode)


def run_loot_episode(env, agent, mode: str, rng, renderer=None, greedy: bool = False) -> dict:
    obs, info = env.reset()
    s = loot_state_index(obs)
    total = 0.0
    for _ in range(LOOT_MAX_STEPS):
        legal = _legal(env)
        if mode == "q":
            a = (
                int(masked_argmax(agent.q[s], legal))
                if greedy
                else agent.choose(s, rng, legal)
            )
        else:
            a = loot_action(mode, rng, env)
        obs, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        total += r
        s1 = loot_state_index(obs)
        if mode == "q" and not greedy:
            agent.update(s, a, r, s1, done, legal)
        s = s1
        if done:
            break
    return {
        "steps": info["steps"],
        "picked": info["picked"],
        "money": info["money_gained"],
        "total": total,
        "win": int(info["picked"] > 0),
    }


def loot_averaged(env, agent, mode: str, n: int, rng, renderer=None, greedy: bool = False) -> dict:
    res = [run_loot_episode(env, agent, mode, rng, renderer, greedy) for _ in range(n)]
    return {k: float(np.mean([r[k] for r in res])) for k in ("steps", "picked", "money", "total", "win")}


def train_loot(env, args, rng, renderer, log) -> int:
    q_path = args.checkpoint or str(rl_dir() / "loot_q.npy")
    csv_path = str(rl_dir() / "loot_train.csv")

    log("-- baselines --")
    base = {}
    for name in LOOT_BASELINES:
        ev = loot_averaged(env, None, name, 5, rng, renderer)
        base[name] = ev
        log(
            f"[{name}] reward={ev['total']:+.1f} win={ev['win']:.2f} "
            f"money={ev['money']:.1f} steps={ev['steps']:.0f}"
        )

    log(f"\n-- training tabular Q ({args.episodes} eps) --")
    agent = TabularQ(LOOT_N_STATES, LOOT_N_ACTIONS, LOOT_EPS_DECAY)
    started_ep = 1
    if args.resume and Path(q_path).exists():
        try:
            d = np.load(q_path, allow_pickle=True)[()]
            agent.q = d["q"]
            started_ep = int(d.get("ep", 1))
            log(f"resumed Q from {q_path} (ep {started_ep})")
        except Exception:
            agent.q = np.load(q_path)
            log(f"resumed Q (plain) from {q_path}")

    csv_new = not Path(csv_path).exists()
    csv_fh = open(csv_path, "a", buffering=1)
    if csv_new:
        csv_fh.write("ep,reward,win,money,steps,eps\n")

    budget_deadline = time.time() + (args.budget_min or 0) * 60
    t0 = time.time()
    ep = started_ep
    while ep < started_ep + args.episodes:
        r = run_loot_episode(env, agent, "q", rng, renderer)
        agent.decay()
        csv_fh.write(
            f"{ep},{r['total']:.1f},{r['win']},{r['money']:.1f},{r['steps']},{agent.eps:.3f}\n"
        )
        if ep % 10 == 0 or ep == 1:
            ev = loot_averaged(env, agent, "q", 3, rng, renderer, greedy=True)
            log(
                f"  ep {ep:3d} eps={agent.eps:.2f} reward={ev['total']:+.1f} "
                f"gwin={ev['win']:.2f} money={ev['money']:.1f} t={time.time()-t0:.0f}s"
            )
        if args.budget_min and time.time() > budget_deadline:
            log(f"  budget ({args.budget_min}min) hit at ep {ep}")
            break
        ep += 1
    np.save(q_path, {"q": agent.q, "ep": ep + 1})
    csv_fh.close()
    log(f"Q saved -> {q_path}")

    log("\n-- evaluate (greedy) --")
    ev = loot_averaged(env, agent, "q", 10, rng, renderer, greedy=True)
    log(
        f"[greedy q] win_rate={ev['win']:.2f} reward={ev['total']:+.1f} "
        f"money={ev['money']:.1f} steps={ev['steps']:.0f}"
    )
    log("\n-- summary (win% | money | steps) --")
    for name in LOOT_BASELINES:
        b = base[name]
        log(f"{name:<6}: {b['win']:.0%}/{b['money']:.1f}/{b['steps']:.0f}")
    log(f"Q(greedy): {ev['win']:.2f}/{ev['money']:.1f}/{ev['steps']:.0f}")
    beats = ev["win"] > base["random"]["win"] and ev["win"] > base["noop"]["win"]
    log(f"VERDICT: {'RL beats random/no-op' if beats else 'RL not better than baselines yet'}")
    return 0
