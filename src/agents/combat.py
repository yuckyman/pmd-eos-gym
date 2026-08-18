"""Combat action space, PP masking, and a policy for explore / CombatEnv.

Regular attack is ``A`` (or walking into the enemy). Named moves are MOVE1–4
via the X-menu, but only while ``move_usable`` (exists and PP > 0) *and* the
waza table says it's a damaging attack (status like Leer is skipped). Without
a Q table we still cycle those attacks — we do not sit on A forever.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from environment.actions import (
    ACTION_NAMES,
    ATTACK,
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    MOVE_BASE,
    N_ACTIONS,
    WAIT,
    encode_action,
)
from environment.game_state import DIR_STEP

ACTIONS = ACTION_NAMES
MOVE_ACTION_BASE = MOVE_BASE
TURN_ACTION_BASE = 8
ATTACK_ACTION = ATTACK
NO_OP_ACTION = WAIT
COMBAT_N_STATES = 4 * 4 * 3 * 3 * 2 * 2 * 16


def target_in_front(state, enemy_xy: tuple[int, int] | None) -> bool:
    """Whether ``enemy_xy`` sits on the tile the leader faces."""
    if enemy_xy is None:
        return bool(state.enemy_in_front)
    facing = getattr(state, "facing", -1)
    if facing not in range(8):
        return bool(state.enemy_in_front)
    dx, dy = DIR_STEP[facing]
    return (state.leader_x + dx, state.leader_y + dy) == enemy_xy


def bump_toward_enemy(state, enemy_xy: tuple[int, int]) -> int | None:
    """D-pad action to walk into an orthogonally adjacent foe (bump attack)."""
    dx = enemy_xy[0] - state.leader_x
    dy = enemy_xy[1] - state.leader_y
    if abs(dx) + abs(dy) != 1:
        return None
    if dx == 1:
        return encode_action("walk", dir=DIR_RIGHT)
    if dx == -1:
        return encode_action("walk", dir=DIR_LEFT)
    if dy == 1:
        return encode_action("walk", dir=DIR_DOWN)
    if dy == -1:
        return encode_action("walk", dir=DIR_UP)
    return None


def legal_actions(state) -> list[int]:
    """D-pad + A + turns + noop, plus named moves that still have PP."""
    legal = list(range(16)) + [ATTACK_ACTION, NO_OP_ACTION]
    usable = getattr(state, "move_usable", (False, False, False, False))
    for i, ok in enumerate(usable):
        if ok:
            legal.append(MOVE_ACTION_BASE + i)
    legal.sort()
    return legal


def masked_argmax(qrow: np.ndarray, legal: list[int]) -> int:
    return max(legal, key=lambda a: float(qrow[a]))


def pp_mask(obs) -> int:
    """4-bit mask from combat obs usable flags."""
    if isinstance(obs, dict):
        bits = 0
        moves = obs["moves"]
        for i in range(4):
            if float(moves[i, 2]) > 0.5:
                bits |= 1 << i
        return bits
    bits = 0
    for i in range(4):
        if float(obs[6 + i * 3]) > 0.5:
            bits |= 1 << i
    return bits


def combat_state_index(obs) -> int:
    """Tabular index from a Dict gym obs (or the legacy CombatEnv vector)."""
    if isinstance(obs, dict):
        leader = obs["leader"]
        h = _hp_bucket(float(leader[3]))
        eh = _enemy_hp_bucket(float(leader[16]))
        enemies = obs["enemies"]
        lx, ly = float(leader[0]), float(leader[1])
        dx = dy = 0.0
        if float(enemies[0, 0]) > 0.5:
            dx = float(enemies[0, 2]) - lx
            dy = float(enemies[0, 3]) - ly
        fr = int(float(leader[19]) > 0.5)
        ad = int(float(leader[18]) > 0.5)
        return ((((((h * 4 + eh) * 3 + (_sgn(dx) + 1)) * 3 + (_sgn(dy) + 1)) * 2 + fr) * 2 + ad) * 16
                + pp_mask(obs))
    h = _hp_bucket(float(obs[0]))
    eh = _enemy_hp_bucket(float(obs[18]))
    dx = _sgn(float(obs[20])) + 1
    dy = _sgn(float(obs[21])) + 1
    fr = int(float(obs[22]) > 0.5)
    ad = int(float(obs[23]) > 0.5)
    return ((((((h * 4 + eh) * 3 + dx) * 3 + dy) * 2 + fr) * 2 + ad) * 16
            + pp_mask(obs))


def _hp_bucket(h: float) -> int:
    if h <= 0:
        return 0
    if h <= 10:
        return 1
    if h <= 25:
        return 2
    return 3


def _enemy_hp_bucket(h: float) -> int:
    if h <= 0:
        return 0
    if h <= 3:
        return 1
    if h <= 7:
        return 2
    return 3


def _sgn(v: float) -> int:
    return int(v > 0) - int(v < 0)


def combat_state_index_from_state(state, enemy_xy: tuple[int, int] | None = None) -> int:
    h = _hp_bucket(float(state.hp or 0))
    eh = _enemy_hp_bucket(float(state.enemy_hp or 0))
    if enemy_xy is not None:
        dx = _sgn(enemy_xy[0] - state.leader_x) + 1
        dy = _sgn(enemy_xy[1] - state.leader_y) + 1
    else:
        dx = dy = 1
    fr = int(bool(state.enemy_in_front))
    ad = int(bool(state.enemy_adjacent))
    bits = 0
    for i, ok in enumerate(state.move_usable):
        if ok:
            bits |= 1 << i
    return ((((((h * 4 + eh) * 3 + dx) * 3 + dy) * 2 + fr) * 2 + ad) * 16 + bits)


TD_LR = 0.2
TD_GAMMA = 0.95
Q_WARM = 3  # visits on this state before greedy Q overrides the heuristic
DAMAGE_REWARD = 1.0
DEFEAT_REWARD = 50.0
HP_PENALTY = 2.0
WASTED_MOVE_PENALTY = 3.0
STEP_PENALTY = 0.5
DEFEAT_LEADER = -100.0
# combat actions on a floor we actually cleared. not a nav Q — bfs still owns stairs.
STAIRS_SURVIVE = 25.0
ATTRACT_PENALTY = -20.0
LURE_KILL_BONUS = 80.0
HEAL_PER_HP = 1.5


def tiebreak_tile(xy: tuple[int, int], leader: tuple[int, int]) -> tuple[int, int, int]:
    """Stable ordering when multiple foes share distance: nearest, then y, then x."""
    return (
        abs(xy[0] - leader[0]) + abs(xy[1] - leader[1]),
        xy[1],
        xy[0],
    )


def defeated_enemy_tiles(
    before: list[tuple],
    after: list[tuple],
) -> frozenset[tuple[int, int]]:
    before_alive = {(e[2], e[3]) for e in before if e[1] > 0}
    after_alive = {(e[2], e[3]) for e in after if e[1] > 0}
    return frozenset(before_alive - after_alive)


def pick_primary_kill(
    killed: frozenset[tuple[int, int]] | set[tuple[int, int]],
    *,
    lure_foe: tuple[int, int] | None,
    target_xy: tuple[int, int] | None,
    leader: tuple[int, int],
) -> tuple[int, int] | None:
    """Which foe counts when a swing drops more than one."""
    if not killed:
        return None
    if lure_foe is not None and lure_foe in killed:
        return lure_foe
    if target_xy is not None and target_xy in killed:
        return target_xy
    return min(killed, key=lambda xy: tiebreak_tile(xy, leader))


def combat_step_reward(s, s1, action: int, enemy_still: bool) -> tuple[float, bool]:
    """Per-swing reward for online TD. Terminal on faint or the foe dropping."""
    dmg_dealt = max(0, int(s.enemy_hp or 0) - int(s1.enemy_hp or 0))
    if not enemy_still:
        dmg_dealt = max(dmg_dealt, int(s.enemy_hp or 0))
    dmg_taken = 0
    if s.hp is not None and s1.hp is not None:
        dmg_taken = max(0, int(s.hp) - int(s1.hp))
    wasted = 0.0
    if MOVE_ACTION_BASE <= action < MOVE_ACTION_BASE + 4 and dmg_dealt == 0 and enemy_still:
        wasted = WASTED_MOVE_PENALTY
    killed = not enemy_still and int(s.enemy_hp or 0) > 0
    fainted = s1.hp is not None and s1.hp <= 0
    reward = (
        DAMAGE_REWARD * dmg_dealt + DEFEAT_REWARD * int(killed)
        - HP_PENALTY * dmg_taken - wasted - STEP_PENALTY
    )
    if fainted:
        reward += DEFEAT_LEADER
    return float(reward), bool(fainted or killed)


class CombatPolicy:
    """Greedy Q if a checkpoint loads; else cycle damaging moves + A.

    Explore also TD-updates this table every swing and writes it on faint.
    Cold Q stays off-policy (heuristic acts, Q learns) until a state is warm.
    """

    def __init__(
        self,
        q: np.ndarray | None = None,
        path: str | Path | None = None,
        trust_q: bool | None = None,
        n: np.ndarray | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else Path("tests/rl/combat_q.npy")
        self.q = q
        self._trust_q = bool(q is not None) if trust_q is None else trust_q
        self._n = n if n is not None else np.zeros(COMBAT_N_STATES, dtype=np.int32)
        self._updates = 0
        self._saved_updates = 0
        self._traj: list[tuple[int, int, float]] = []
        self._cursor = 0
        self._rr = 0
        self._useless: set[int] = set()
        self._foe: tuple[int, int] | None = None
        self.lure_foe: tuple[int, int] | None = None
        self.last_attract_penalty = 0.0
        self._last_log = ""
        self.last_state = -1
        self.last_action = -1
        self.last_reward = 0.0
        self.last_delta = 0.0

    def _ensure_q(self) -> np.ndarray:
        if self.q is None:
            self.q = np.zeros((COMBAT_N_STATES, N_ACTIONS), dtype=np.float64)
        return self.q

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CombatPolicy":
        if path is None:
            path = Path("tests/rl/combat_q.npy")
        p = Path(path)
        if not p.is_file():
            return cls(None, path=p, trust_q=False)
        try:
            d = np.load(p, allow_pickle=True)
            blob = d[()] if d.shape == () else None
            if isinstance(blob, dict):
                q = blob["q"]
                n = blob.get("n")
            else:
                q = d
                n = None
        except Exception:
            return cls(None, path=p, trust_q=False)
        want = (COMBAT_N_STATES, N_ACTIONS)
        if getattr(q, "shape", None) != want:
            print(
                f"[combat] ignoring {p} shape={getattr(q, 'shape', None)} "
                f"(want {want})",
                flush=True,
            )
            return cls(None, path=p, trust_q=False)
        visits = None
        if n is not None and getattr(n, "shape", None) == (COMBAT_N_STATES,):
            visits = np.asarray(n, dtype=np.int32)
        print(f"[combat] loaded Q {p} {q.shape}", flush=True)
        return cls(q, path=p, trust_q=True, n=visits)

    def learn(
        self,
        s: int,
        a: int,
        r: float,
        s1: int,
        done: bool,
        legal_next: list[int] | None = None,
    ) -> None:
        """Off-policy TD. Call after every explore swing; faint is the big minus."""
        q = self._ensure_q()
        if not (0 <= s < len(q) and 0 <= a < N_ACTIONS):
            return
        if done:
            nxt = 0.0
        elif legal_next:
            nxt = max(float(q[s1, i]) for i in legal_next)
        else:
            nxt = float(np.max(q[s1]))
        delta = float(r + TD_GAMMA * nxt - q[s, a])
        q[s, a] += TD_LR * delta
        self._n[s] += 1
        self._updates += 1
        self._traj.append((s, a, float(r)))
        self.last_state = int(s)
        self.last_action = int(a)
        self.last_reward = float(r)
        self.last_delta = delta

    def snapshot(self) -> dict:
        row = np.zeros(N_ACTIONS, dtype=np.float64)
        visits = 0
        if self.q is not None and 0 <= self.last_state < len(self.q):
            row = self.q[self.last_state]
            visits = int(self._n[self.last_state])
        return {
            "action_names": list(ACTIONS),
            "q_row": np.asarray(row, dtype=float).tolist(),
            "updates": self._updates,
            "state": self.last_state,
            "action": self.last_action,
            "action_name": (
                ACTIONS[self.last_action]
                if 0 <= self.last_action < N_ACTIONS
                else "-"
            ),
            "reward": self.last_reward,
            "delta": self.last_delta,
            "state_visits": visits,
            "lure_foe": list(self.lure_foe) if self.lure_foe else None,
            "last_attract_penalty": self.last_attract_penalty,
        }

    def finish_floor(self, outcome: str) -> None:
        """Episode boundary. ``stairs`` injects a survival bonus into this floor's swings."""
        if outcome == "stairs":
            self._apply_survival_bonus()
        n = len(self._traj)
        self.save(f"{outcome} n={n}")
        self._traj.clear()

    def _apply_survival_bonus(self) -> None:
        """Discounted +STAIRS_SURVIVE on every combat action this floor.

        Per-step TD never sees 'we made the stairs'. This is that missing bit,
        only on (s, a) we actually fought — not a wanderer Q over (x, y).
        """
        if not self._traj:
            return
        q = self._ensure_q()
        g = STAIRS_SURVIVE
        for s, a, _r in reversed(self._traj):
            if 0 <= s < len(q) and 0 <= a < N_ACTIONS:
                q[s, a] += TD_LR * g
                self._n[s] += 1
                self._updates += 1
            g *= TD_GAMMA

    def save(self, reason: str = "") -> None:
        if (
            self.q is None
            or self._updates == 0
            or self._updates == self._saved_updates
        ):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.path, {"q": self.q, "n": self._n})
        self._saved_updates = self._updates
        extra = f" ({reason})" if reason else ""
        print(
            f"[combat] saved {self.path} updates={self._updates}{extra}",
            flush=True,
        )

    def reset_cursor(self) -> None:
        self._cursor = 0
        self._rr = 0
        self._useless.clear()
        self._foe = None
        self.lure_foe = None
        self.last_attract_penalty = 0.0

    def note_attract(self, enemy_xy: tuple[int, int]) -> float:
        """A wait pulled this foe adjacent — penalize now, bonus if we beat them."""
        self.lure_foe = enemy_xy
        self.last_attract_penalty = ATTRACT_PENALTY
        return ATTRACT_PENALTY

    def lure_kill_bonus(
        self,
        killed: frozenset[tuple[int, int]] | set[tuple[int, int]],
    ) -> float:
        if self.lure_foe is not None and self.lure_foe in killed:
            self.lure_foe = None
            self.last_attract_penalty = 0.0
            return LURE_KILL_BONUS
        return 0.0

    def note_useless(self, slot: int) -> None:
        """This named move didn't deal HP. Don't pick it again this fight."""
        self._useless.add(slot)

    def attack_actions(self, state, reader=None) -> list[int]:
        """Named damaging moves with PP, then regular attack. Status moves stay out."""
        out: list[int] = []
        ids = getattr(state, "move_ids", (0, 0, 0, 0))
        usable = getattr(state, "move_usable", (False, False, False, False))
        for i, ok in enumerate(usable):
            if not ok or i in self._useless:
                continue
            mid = ids[i] if i < len(ids) else 0
            if reader is not None and not reader.is_attack_move(mid):
                continue
            out.append(MOVE_ACTION_BASE + i)
        out.append(ATTACK_ACTION)
        return out

    def heuristic(self, state, enemy_xy: tuple[int, int] | None = None, reader=None) -> int:
        """Face them, then round-robin damaging moves + A. Never status. Never 0-PP."""
        if enemy_xy != self._foe:
            self._useless.clear()
            self._foe = enemy_xy
        if not state.enemy_adjacent:
            return ATTACK_ACTION
        if not target_in_front(state, enemy_xy):
            if enemy_xy is not None:
                bump = bump_toward_enemy(state, enemy_xy)
                if bump is not None:
                    return bump
            if enemy_xy is not None:
                dx = enemy_xy[0] - state.leader_x
                dy = enemy_xy[1] - state.leader_y
                if abs(dx) >= abs(dy) and dx != 0:
                    return encode_action("turn", dir=DIR_RIGHT if dx > 0 else DIR_LEFT)
                if dy != 0:
                    return encode_action("turn", dir=DIR_DOWN if dy > 0 else DIR_UP)
        opts = self.attack_actions(state, reader)
        pick = opts[self._rr % len(opts)]
        self._rr += 1
        return pick

    def act(
        self,
        state,
        s_idx: int | None = None,
        enemy_xy: tuple[int, int] | None = None,
        reader=None,
    ) -> int:
        legal = legal_actions(state)
        if not legal:
            return ATTACK_ACTION
        # Explore only invokes combat on an adjacent foe. In that context,
        # walking/no-op is not strategy; a stale Q table used it to pace for
        # hundreds of turns. Keep learning on the tactical choice only.
        if state.enemy_adjacent:
            if enemy_xy is not None and not target_in_front(state, enemy_xy):
                h = self.heuristic(state, enemy_xy, reader)
                return h if h in legal else ATTACK_ACTION
            attacks = [a for a in self.attack_actions(state, reader) if a in legal]
            if attacks:
                legal = attacks
        use_q = (
            self.q is not None
            and s_idx is not None
            and 0 <= s_idx < len(self.q)
            and (self._trust_q or int(self._n[s_idx]) >= Q_WARM)
        )
        if not use_q:
            h = self.heuristic(state, enemy_xy, reader)
            return h if h in legal else ATTACK_ACTION
        return int(masked_argmax(self.q[s_idx], legal))
