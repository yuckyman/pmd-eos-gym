"""PmdEnv: Gymnasium world simulator for PMD Sky (RAM obs, Discrete actions)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from emulator import Emulator, SdlView, ViewClosed
from emulator.paths import pick_core, pick_rom
from emulator.video import crop_framebuffer, framebuffer_rgb
from environment.actions import (
    ACTION_NAMES,
    ATTACK,
    K_ITEMS,
    MOVE_BASE,
    N_ACTIONS,
    WAIT,
    Action,
    decode_action,
    encode_action,
)
from environment.actuators import (
    ACTION_REPEAT,
    MOVE_SETTLE,
    POST_LOAD_FRAMES,
    SETTLE_FRAMES,
    load_state_file,
    press_walk,
    tap,
    tap_ab,
    tap_b,
    turn_to_dir,
    use_bag_item,
    use_named_move,
    walk_until_tile,
)
from environment.game_state import (
    TILE_COLS,
    TILE_ROWS,
    DungeonState,
    GameStateReader,
)
from environment.items import (
    BAG_FEATURES,
    BAG_SLOTS,
    ITEM_MACROS_READY,
    BagSlot,
    empty_bag_row,
    item_verbs,
    rank_topk,
)

SCREEN_H = 192
SCREEN_W = 256
MAX_ENEMIES = 20
MAX_FLOOR_ITEMS = 64
ENEMY_FEATURES = 5  # present, hp, x, y, addr_hash
ITEM_FEATURES = 5  # present, id, qty, x, y
LEADER_FEATURES = 26
MOVES_SHAPE = (4, 3)


def _leader_vec(s: DungeonState) -> np.ndarray:
    return np.asarray(
        [
            float(s.leader_x),
            float(s.leader_y),
            float(s.facing),
            float(s.hp if s.hp is not None else -1),
            float(s.max_hp if s.max_hp is not None else -1),
            float(s.belly if s.belly is not None else -1),
            float(s.max_belly if s.max_belly is not None else -1),
            float(s.money),
            float(s.bag_count),
            float(s.dungeon_id),
            float(s.floor),
            float(s.stairs_dist),
            float(s.stepped_on_stairs),
            float(s.end_floor),
            float(s.hunger_tracker),
            float(s.enemy_count),
            float(s.enemy_hp),
            float(s.enemy_dist),
            float(s.enemy_adjacent),
            float(s.enemy_in_front),
            float(s.item_count),
            float(s.item_dist),
            float(s.item_adjacent),
            float(s.item_on_tile),
            float(s.in_dungeon),
            float(s.valid),
        ],
        dtype=np.float32,
    )


class PmdEnv(gym.Env):
    """Savestate-backed PMD dungeon env. Base reward is 0; tasks wrap this."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        state_path: str | Path | None = None,
        state_paths: Sequence[str | Path] | None = None,
        rom_path: str | None = None,
        core_path: str | None = None,
        action_repeat: int = ACTION_REPEAT,
        settle_frames: int = SETTLE_FRAMES,
        post_load_frames: int = POST_LOAD_FRAMES,
        render_mode: str | None = None,
        reset_jitter: int = 0,
        item_macros: bool | None = None,
    ) -> None:
        super().__init__()
        paths = [Path(p) for p in (state_paths or [])]
        if state_path is not None:
            paths = [Path(state_path), *paths]
        if not paths:
            raise ValueError("PmdEnv needs state_path or state_paths")
        self._state_paths = paths
        self._rom = rom_path or pick_rom()
        self._core = core_path or pick_core()
        self.action_repeat = int(action_repeat)
        self.settle_frames = int(settle_frames)
        self.post_load_frames = int(post_load_frames)
        self.render_mode = render_mode
        self.reset_jitter = int(max(0, reset_jitter))
        self._item_macros = ITEM_MACROS_READY if item_macros is None else bool(item_macros)

        self._emu: Emulator | None = None
        self._reader: GameStateReader | None = None
        self._view: SdlView | None = None
        self._owns_view = False
        self._stream_renderer = None
        self._speed: float | None = None
        self._move_cursor = 0
        self._fainted: set[int] = set()
        self._kills = 0
        self.steps = 0
        self._mask = np.ones(N_ACTIONS, dtype=np.int8)
        self._bag_slots: list[BagSlot] = []
        self._topk_indices: list[int] = []  # bag_slots indices
        self._last_state: DungeonState | None = None
        self._last_obs: dict[str, np.ndarray] | None = None
        self._last_grid: np.ndarray | None = None

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "map": spaces.Box(0.0, 4.0, (TILE_ROWS, TILE_COLS, 8), np.float32),
                "leader": spaces.Box(-1.0e6, 1.0e6, (LEADER_FEATURES,), np.float32),
                "moves": spaces.Box(0.0, 10_000.0, MOVES_SHAPE, np.float32),
                "enemies": spaces.Box(-1.0e9, 1.0e9, (MAX_ENEMIES, ENEMY_FEATURES), np.float32),
                "items": spaces.Box(0.0, 10_000.0, (MAX_FLOOR_ITEMS, ITEM_FEATURES), np.float32),
                "bag": spaces.Box(0.0, 10_000.0, (BAG_SLOTS, BAG_FEATURES), np.float32),
                "bag_topk": spaces.Box(0.0, 10_000.0, (K_ITEMS, BAG_FEATURES), np.float32),
                "bag_topk_index": spaces.Box(-1.0, float(BAG_SLOTS), (K_ITEMS,), np.int32),
                "action_mask": spaces.MultiBinary(N_ACTIONS),
            }
        )

    # -- gymnasium -----------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        if "state_path" in opts:
            path = Path(opts["state_path"])
        elif self._state_paths:
            rng = self.np_random if seed is not None or getattr(self, "_np_random", None) else None
            if len(self._state_paths) == 1 or rng is None:
                path = self._state_paths[0]
            else:
                path = Path(self._state_paths[int(rng.integers(len(self._state_paths)))])
        else:
            raise RuntimeError("no savestate")
        jitter = int(opts.get("reset_jitter", self.reset_jitter))

        self._ensure_emu()
        load_state_file(self._emu, path, self.post_load_frames)
        if jitter > 0:
            extra = int(self.np_random.integers(0, jitter + 1))
            if extra:
                self._emu.run_frames(extra)
        self._reader = GameStateReader(self._emu.memory)
        self._reader.note_ui_idle()
        self.steps = 0
        self._move_cursor = 0
        self._fainted = set()
        self._kills = 0
        if self.render_mode == "human" and self._view is None:
            self._view = SdlView.open("pmd-env")
            self._owns_view = self._view is not None
            if self._view is not None:
                self._emu.attach_view(self._view)
        obs, info = self._pack_obs()
        self._maybe_publish()
        return obs, info

    def step(self, action: int):
        if self._emu is None or self._reader is None:
            raise RuntimeError("call reset() first")
        decoded = decode_action(int(action))
        info_extra: dict[str, Any] = {"action": decoded, "action_name": ACTION_NAMES[int(action)]}
        mask = self._mask
        legal = bool(mask[int(action)])
        info_extra["legal"] = legal
        if not legal:
            self._emu.run_frames(self.action_repeat + self.settle_frames)
        else:
            self._act(decoded)
        self.steps += 1
        obs, info = self._pack_obs()
        info.update(info_extra)
        state = info["dungeon"]
        terminated = bool(
            (state.hp is not None and state.hp <= 0) or (not state.in_dungeon and state.valid)
        )
        truncated = False
        self._maybe_publish()
        return obs, 0.0, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return np.asarray(self._mask, dtype=np.int8)

    def render(self):
        if self._emu is None:
            return None
        rgb = framebuffer_rgb(self._emu.video)
        if rgb is None:
            img = self._emu.frame_image()
            if img is None:
                return None
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if self.render_mode == "human" and self._view is not None:
            self._view.present(rgb)
        return rgb

    def close(self) -> None:
        if self._emu is not None:
            self._emu.close()
            self._emu = None
            self._reader = None
        if self._owns_view and self._view is not None:
            self._view.close()
            self._view = None
            self._owns_view = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- CLI / explore helpers ----------------------------------------

    def set_speed(self, speed: float | None) -> None:
        self._speed = speed if speed and speed > 0 else None
        if self._emu is not None:
            self._emu.set_speed(self._speed)

    def set_stream_renderer(self, renderer) -> None:
        self._stream_renderer = renderer

    def set_view(self, view) -> None:
        self._view = view
        self._owns_view = False
        if self._emu is not None and view is not None:
            self._emu.attach_view(view)

    def step_tile(self, dir_index: int) -> bool:
        """Hold R+dir until the leader tile changes. Explore crawl helper."""
        if self._emu is None or self._reader is None:
            raise RuntimeError("call reset() first")
        moved = walk_until_tile(
            self._emu,
            self._reader,
            dir_index,
            max_hold=self.action_repeat,
            settle_frames=self.settle_frames,
        )
        self.steps += 1
        self._pack_obs()
        self._maybe_publish()
        return moved

    def tap_b(self, count: int = 3) -> None:
        if self._emu is None:
            raise RuntimeError("call reset() first")
        tap_b(self._emu, count=count)

    def tap(self, btn: str, hold: int = 8, gap: int = 15) -> None:
        if self._emu is None:
            raise RuntimeError("call reset() first")
        tap(self._emu, btn, hold=hold, gap=gap)

    def run_frames(self, n: int) -> None:
        if self._emu is None:
            raise RuntimeError("call reset() first")
        self._emu.run_frames(n)

    def load_state(self, data: bytes) -> bool:
        if self._emu is None:
            raise RuntimeError("call reset() first")
        return self._emu.load_state(data)

    def sync_clock(self) -> None:
        if self._emu is not None:
            self._emu.sync_clock()

    def frame_image(self):
        return self.frame()

    def set_frame_hook(self, fn) -> None:
        if self._emu is not None:
            self._emu.set_frame_hook(fn)

    def attach_view(self, view) -> None:
        self.set_view(view)

    @property
    def gamepad(self):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        return self._emu.gamepad

    @property
    def memory(self):
        if self._emu is None:
            raise RuntimeError("call reset() first")
        return self._emu.memory

    def detect_kills(self, scan) -> int:
        new = 0
        for addr, hp, _x, _y in scan:
            if hp <= 0 and addr not in self._fainted:
                self._fainted.add(addr)
                new += 1
        self._kills += new
        return new

    @property
    def reader(self) -> GameStateReader:
        if self._reader is None:
            raise RuntimeError("call reset() first")
        return self._reader

    @property
    def kills(self) -> int:
        return self._kills

    def frame(self) -> Image.Image | None:
        return self._emu.frame_image() if self._emu else None

    # -- internals -----------------------------------------------------

    def _ensure_emu(self) -> None:
        if self._emu is not None:
            return
        emu = Emulator(rom_path=self._rom, core_path=self._core, quiet_logs=True)
        emu.__enter__()
        if self._speed:
            emu.set_speed(self._speed)
        if self._view is not None:
            emu.attach_view(self._view)
        self._emu = emu

    def _act(self, act: Action) -> None:
        emu = self._emu
        reader = self._reader
        assert emu is not None and reader is not None
        if act.kind == "walk":
            press_walk(emu, int(act.dir), self.action_repeat, self.settle_frames)
            return
        if act.kind == "turn":
            turn_to_dir(emu, int(act.dir))
            return
        if act.kind == "move":
            slot = int(act.slot)
            st = reader.read_state()
            n_existing = sum(1 for mid in st.move_ids if mid != 0)
            if not st.move_usable[slot] or slot >= n_existing:
                emu.run_frames(self.action_repeat + self.settle_frames)
                return
            self._move_cursor = use_named_move(emu, slot, self._move_cursor, n_existing)
            self._settle_move()
            return
        if act.kind == "attack":
            tap(emu, "A", hold=8, gap=16)
            self._settle_move()
            return
        if act.kind == "wait":
            tap_ab(emu)
            return
        if act.kind == "item":
            if not self._item_macros:
                emu.run_frames(self.action_repeat + self.settle_frames)
                return
            self._do_item(int(act.slot or 0), str(act.verb))
            return

    def _settle_move(self) -> None:
        chunk = 12
        for _ in range(MOVE_SETTLE // chunk):
            self._emu.run_frames(chunk)
            self.detect_kills(self._reader.enemies())
        self._emu.run_frames(MOVE_SETTLE % chunk)

    def _do_item(self, k: int, verb: str) -> None:
        if k < 0 or k >= len(self._topk_indices):
            self._emu.run_frames(self.action_repeat + self.settle_frames)
            return
        slot = self._bag_slots[self._topk_indices[k]]
        occupied = [s.index for s in self._bag_slots]
        try:
            occupied_pos = occupied.index(slot.index)
        except ValueError:
            self._emu.run_frames(self.action_repeat + self.settle_frames)
            return
        ok = use_bag_item(self._emu, occupied_pos, verb, len(occupied))
        if not ok:
            self._emu.run_frames(self.action_repeat + self.settle_frames)

    def _pack_obs(self) -> tuple[dict[str, np.ndarray], dict]:
        reader = self._reader
        assert reader is not None
        state = reader.read_state()
        grid = reader.map_grid()
        self._last_state = state
        self._last_grid = grid
        self.detect_kills(reader.enemies())

        moves = np.zeros(MOVES_SHAPE, dtype=np.float32)
        for i in range(4):
            moves[i, 0] = float(state.move_ids[i])
            moves[i, 1] = float(state.move_pps[i])
            moves[i, 2] = float(state.move_usable[i])

        enemies = np.zeros((MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32)
        for i, (addr, hp, x, y) in enumerate(reader.enemies()[:MAX_ENEMIES]):
            enemies[i] = (1.0, float(hp), float(x), float(y), float(addr & 0xFFFFFF))

        items = np.zeros((MAX_FLOOR_ITEMS, ITEM_FEATURES), dtype=np.float32)
        for i, (_ent, iid, qty, x, y) in enumerate(reader.floor_items()[:MAX_FLOOR_ITEMS]):
            items[i] = (1.0, float(iid), float(qty), float(x), float(y))

        bag = np.zeros((BAG_SLOTS, BAG_FEATURES), dtype=np.float32)
        self._bag_slots = []
        occupied_rows: list[BagSlot] = []
        for slot_i, iid, qty in reader.bag_slots():
            eat, use, throw = item_verbs(iid)
            slot = BagSlot(slot_i, iid, qty, eat, use, throw)
            occupied_rows.append(slot)
            if 0 <= slot_i < BAG_SLOTS:
                bag[slot_i] = slot.row()
        self._bag_slots = occupied_rows

        topk = rank_topk(
            occupied_rows,
            hp=state.hp,
            max_hp=state.max_hp,
            enemy_adjacent=bool(state.enemy_adjacent),
        )
        self._topk_indices = topk
        bag_topk = np.zeros((K_ITEMS, BAG_FEATURES), dtype=np.float32)
        bag_topk_index = np.full((K_ITEMS,), -1, dtype=np.int32)
        for i, si in enumerate(topk):
            slot = occupied_rows[si]
            bag_topk[i] = slot.row()
            bag_topk_index[i] = slot.index

        mask = self._compute_mask(state, occupied_rows, topk)
        self._mask = mask

        obs = {
            "map": np.asarray(grid, dtype=np.float32),
            "leader": _leader_vec(state),
            "moves": moves,
            "enemies": enemies,
            "items": items,
            "bag": bag,
            "bag_topk": bag_topk,
            "bag_topk_index": bag_topk_index,
            "action_mask": mask.copy(),
        }
        self._last_obs = obs
        info = {
            "dungeon": state,
            "action_mask": mask.copy(),
            "steps": self.steps,
            "kills": self._kills,
            "grid": grid,
        }
        return obs, info

    def _compute_mask(
        self,
        state: DungeonState,
        occupied: list[BagSlot],
        topk: list[int],
    ) -> np.ndarray:
        mask = np.ones(N_ACTIONS, dtype=np.int8)
        n_existing = sum(1 for mid in state.move_ids if mid != 0)
        for i in range(4):
            ok = bool(state.move_usable[i]) and i < n_existing
            mask[MOVE_BASE + i] = int(ok)
        # item actions: require macros + a real top-k row + matching verb
        for k in range(K_ITEMS):
            eat_i = encode_action("item", slot=k, verb="eat")
            use_i = encode_action("item", slot=k, verb="use")
            throw_i = encode_action("item", slot=k, verb="throw")
            if (not self._item_macros) or k >= len(topk):
                mask[eat_i] = mask[use_i] = mask[throw_i] = 0
                continue
            slot = occupied[topk[k]]
            mask[eat_i] = int(slot.can_eat)
            mask[use_i] = int(slot.can_use)
            mask[throw_i] = int(slot.can_throw)
        return mask

    def _maybe_publish(self) -> None:
        r = self._stream_renderer
        if r is None:
            return
        img = self.frame()
        if img is not None:
            r.frame(img)
