"""Training resets from playable states and optional multi-mode/difficulty domain randomization."""

from collections import deque
from dataclasses import dataclass, field
import math
import random
import gymnasium as gym
import numpy as np
from experiments.ConceptCheck.motion import brick_grid


WALL_EXTINCTION_BUCKETS = (
    (0.25, 0.50),
    (0.50, 0.70),
    (0.70, 0.85),
    (0.85, 1.0001),
)

VELOCITY_BUCKETS = (
    (1.80, 2.40),
    (2.40, 3.10),
    (3.10, 3.80),
    (3.80, float("inf")),
)

ALL_BENCHMARK_MODES = (0, 4, 12, 32, 36, 44)
ALL_DIFFICULTIES = (0, 1)
INVISIBLE_WALL_MODES = (12, 28, 44)

FULL_WALL_POINTS = 432.0
MAX_TWO_WALL_POINTS = 864.0


def count_brick_pixels(frame):
    """Count non-black pixels inside Breakout's native 210x160 brick region y=57..93, x=8..152."""
    if frame is None or frame.shape != (210, 160, 3):
        return 0
    return int(np.any(frame[57:93, 8:152] > 0, axis=2).sum())


def estimate_wall_extinction(brick_pixels, baseline_brick_pixels, raw_score=0.0):
    """Return fraction of current wall destroyed in [0.0, 1.0].

    Uses native brick-region pixels when visible (standard Breakout/Breakthru),
    and falls back to score modulo 432 for invisible-wall modes or synthetic frames.
    """
    if baseline_brick_pixels and baseline_brick_pixels > 0:
        remaining = max(0.0, min(1.0, float(brick_pixels) / float(baseline_brick_pixels)))
        return 1.0 - remaining
    if raw_score >= MAX_TWO_WALL_POINTS:
        return 1.0
    if raw_score <= 0.0:
        return 0.0
    in_wall = float(raw_score) % FULL_WALL_POINTS
    if in_wall == 0.0 and raw_score > 0.0:
        return 0.0
    return max(0.0, min(1.0, in_wall / FULL_WALL_POINTS))


def estimate_ball_speed(history):
    """Estimate native ball speed in pixels per emulator frame from recent `(frame, x, y)` history."""
    if not history or len(history) < 3:
        return 0.0
    step_speeds = []
    dxs = []
    for (t0, x0, y0), (t1, x1, y1) in zip(history, history[1:]):
        dt = t1 - t0
        if 1 <= dt <= 4:
            dx = (x1 - x0) / dt
            dy = (y1 - y0) / dt
            speed = math.hypot(dx, dy)
            if 0.1 <= speed <= 10.0:
                step_speeds.append(speed)
                dxs.append(dx)
    if len(step_speeds) < 2:
        return 0.0

    # When trajectory segment is linear (no horizontal wall bounce), use least-squares slope
    # to smooth out 1-pixel integer quantization (e.g., alternating 1px and 2px steps -> 1.5px/frame).
    recent = history[-5:]
    has_turn = any(v > 0 for v in dxs) and any(v < 0 for v in dxs)
    if not has_turn and len(recent) >= 4 and (recent[-1][0] - recent[0][0]) <= 8:
        n = len(recent)
        mt = sum(p[0] for p in recent) / n
        mx = sum(p[1] for p in recent) / n
        my = sum(p[2] for p in recent) / n
        denom = sum((p[0] - mt) ** 2 for p in recent)
        if denom > 0:
            vx = sum((t - mt) * (x - mx) for t, x, _ in recent) / denom
            vy = sum((t - mt) * (y - my) for t, _, y in recent) / denom
            reg_speed = math.hypot(vx, vy)
            if 0.1 <= reg_speed <= 10.0:
                return float(reg_speed)

    return float(np.median(step_speeds))


def is_playable_snapshot(history, lives, terminated=False, truncated=False, max_downward_y=152.0):
    """Return True when the ball is safely in play with enough reaction margin for paddle control."""
    if terminated or truncated or lives is None or lives <= 0:
        return False
    if not history or len(history) < 3:
        return False
    (t0, x0, y0), (t1, x1, y1) = history[-2], history[-1]
    if not (1 <= t1 - t0 <= 4):
        return False
    if history[-3][1:] == (x0, y0) == (x1, y1):
        return False
    dy = y1 - y0
    # Playable if ball is moving upward (dy < 0) or still in the upper/mid court (y1 <= max_downward_y).
    return bool(dy < 0 or y1 <= max_downward_y)


@dataclass
class EnvSnapshot:
    """Complete snapshot of ALE emulator state and all stateful Gymnasium wrappers."""

    ale_state: object
    detector_state: tuple
    signals_state: tuple
    tracker_state: tuple
    preproc_buffers: list | None
    preproc_lives: int | None
    preproc_game_over: bool | None
    obs_queue: list | None
    stacked_obs: np.ndarray
    raw_score: float
    reward_lives: int | None
    wall_extinction: float
    ball_speed: float
    game_mode: int = field(default=0, kw_only=True)
    game_difficulty: int = field(default=0, kw_only=True)


class BucketedSnapshotPool:
    """Bounded multi-bucket snapshot pool with uniform-across-nonempty-buckets sampling."""

    def __init__(self, buckets, bucket_capacity=32):
        if not buckets:
            raise ValueError("buckets must not be empty")
        if bucket_capacity <= 0:
            raise ValueError("bucket_capacity must be positive")
        self.buckets = tuple((float(low), float(high)) for low, high in buckets)
        self.bucket_capacity = int(bucket_capacity)
        self.storage = [deque(maxlen=self.bucket_capacity) for _ in self.buckets]

    def __len__(self):
        return sum(len(bucket) for bucket in self.storage)

    def bucket_index(self, value):
        """Return matching bucket index for `value`, or None if outside all ranges."""
        val = float(value)
        for idx, (low, high) in enumerate(self.buckets):
            if low <= val < high:
                return idx
        return None

    def add(self, value, snapshot):
        """Insert `snapshot` into the bucket matching `value`. Return True if stored."""
        idx = self.bucket_index(value)
        if idx is None:
            return False
        self.storage[idx].append(snapshot)
        return True

    def sample(self, rng=random):
        """Sample uniformly across non-empty buckets, then uniformly within that bucket."""
        non_empty = [bucket for bucket in self.storage if bucket]
        if not non_empty:
            return None
        chosen_bucket = rng.choice(non_empty)
        return rng.choice(chosen_bucket)

    def bucket_counts(self):
        """Return list of current item counts per bucket."""
        return [len(bucket) for bucket in self.storage]


def _find_wrapper(env, predicate):
    cur = env
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if predicate(cur):
            return cur
        cur = getattr(cur, "env", None)
    return None


class SnapshotEnvWrapper(gym.Wrapper):
    """Keep normal games, wall/velocity/endgame pools, and optional multi-mode/difficulty sampling."""

    def __init__(
        self,
        env,
        *,
        enable_wall_pool=True,
        enable_velocity_pool=True,
        wall_pool_prob=0.30,
        velocity_pool_prob=0.30,
        late_pool_prob=0.0,
        second_pool_prob=0.0,
        bucket_capacity=32,
        capture_cooldown=25,
        wall_buckets=WALL_EXTINCTION_BUCKETS,
        velocity_buckets=VELOCITY_BUCKETS,
        mode_difficulty_pool=None,
    ):
        super().__init__(env)
        if not all(0 <= p <= 1 for p in (wall_pool_prob, velocity_pool_prob, late_pool_prob, second_pool_prob)):
            raise ValueError("Pool reset probabilities must lie in [0, 1]")
        active_prob = (wall_pool_prob if enable_wall_pool else 0.0) + (
            velocity_pool_prob if enable_velocity_pool else 0.0
        )
        if active_prob + late_pool_prob + second_pool_prob > 1.0 + 1e-9:
            raise ValueError("Active snapshot pool probabilities must sum to at most 1.0")
        if capture_cooldown < 1:
            raise ValueError("capture_cooldown must be >= 1")

        self.enable_wall_pool = bool(enable_wall_pool)
        self.enable_velocity_pool = bool(enable_velocity_pool)
        self.wall_pool_prob = float(wall_pool_prob)
        self.velocity_pool_prob = float(velocity_pool_prob)
        self.late_pool_prob = float(late_pool_prob)
        self.second_pool_prob = float(second_pool_prob)
        self.capture_cooldown = int(capture_cooldown)

        unwrapped = self.env.unwrapped
        default_mode = int(getattr(unwrapped, "_game_mode", 0))
        default_diff = int(getattr(unwrapped, "_game_difficulty", 0))
        if mode_difficulty_pool:
            self.mode_difficulty_pool = tuple((int(m), int(d)) for m, d in mode_difficulty_pool)
        else:
            self.mode_difficulty_pool = ((default_mode, default_diff),)
        self.current_mode = default_mode
        self.current_difficulty = default_diff
        self.mode_episode_counts = {f"{m}:{d}": 0 for m, d in self.mode_difficulty_pool}

        self.wall_pool = BucketedSnapshotPool(wall_buckets, bucket_capacity=bucket_capacity)
        self.velocity_pool = BucketedSnapshotPool(velocity_buckets, bucket_capacity=bucket_capacity)
        self.late_pool, self.second_pool = {}, {}
        self.late_pool_resets = self.second_pool_resets = 0
        self.captures = dict(late_pool=0, second_pool=0)
        self.fallbacks = dict(wall_pool=0, velocity_pool=0, late_pool=0, second_pool=0)

        self._reward_wrapper = _find_wrapper(env, lambda w: hasattr(w, "signals") and hasattr(w, "raw_score"))
        self._framestack = _find_wrapper(env, lambda w: hasattr(w, "obs_queue") and hasattr(w, "stacked_obs"))
        self._preproc = _find_wrapper(env, lambda w: hasattr(w, "obs_buffer") and hasattr(w, "frame_skip"))
        self._signals = getattr(self._reward_wrapper, "signals", None)

        self._latest_native_frame = None
        self.baseline_brick_pixels = 0
        self.brick_pixels = 0
        self.wall_extinction = 0.0
        self.ball_speed = 0.0
        self.last_obs = None
        self.steps_since_reset = 0
        self.steps_since_wall_capture = 0
        self.steps_since_velocity_capture = 0
        self.steps_since_special_capture = 0
        self._has_initialized_reset = False

        self.normal_resets = 0
        self.wall_pool_resets = 0
        self.velocity_pool_resets = 0
        self.last_reset_source = "normal"

        if self._signals is not None and not getattr(self._signals, "_snapshot_hooked", False):
            original_observe = self._signals.observe

            def hooked_observe(observation, reward, lives, terminal=False):
                self._latest_native_frame = observation
                return original_observe(observation, reward, lives, terminal)

            self._signals.observe = hooked_observe
            self._signals._snapshot_hooked = True

    def _apply_mode_difficulty(self, mode, difficulty):
        mode, difficulty = int(mode), int(difficulty)
        self.current_mode = mode
        self.current_difficulty = difficulty
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "_game_mode"):
            unwrapped._game_mode = mode
        if hasattr(unwrapped, "_game_difficulty"):
            unwrapped._game_difficulty = difficulty
        if hasattr(unwrapped, "set_mode_difficulty"):
            unwrapped.set_mode_difficulty(mode, difficulty)
        elif hasattr(unwrapped, "ale"):
            unwrapped.ale.setMode(mode)
            unwrapped.ale.setDifficulty(difficulty)

    def _record_mode_episode(self):
        key = f"{self.current_mode}:{self.current_difficulty}"
        self.mode_episode_counts[key] = self.mode_episode_counts.get(key, 0) + 1

    def _update_metrics(self, raw_score):
        if self.current_mode in INVISIBLE_WALL_MODES:
            # Avoid corrupting baseline on brief 2-frame brick-hit flashes in invisible-wall modes.
            self.baseline_brick_pixels = 0
            self.brick_pixels = 0
        elif self._latest_native_frame is not None:
            self.brick_pixels = count_brick_pixels(self._latest_native_frame)
            if self.brick_pixels > self.baseline_brick_pixels:
                self.baseline_brick_pixels = self.brick_pixels
        self.wall_extinction = estimate_wall_extinction(
            self.brick_pixels, self.baseline_brick_pixels, raw_score=raw_score
        )
        history = getattr(self._signals, "history", None)
        self.ball_speed = estimate_ball_speed(history)

    def _clone_low_level_state(self):
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "clone_state"):
            return unwrapped.clone_state()
        if hasattr(unwrapped, "ale"):
            return unwrapped.ale.cloneState()
        return None

    def _restore_low_level_state(self, low_level_state):
        if low_level_state is None:
            return
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "restore_state"):
            unwrapped.restore_state(low_level_state)
        elif hasattr(unwrapped, "ale"):
            unwrapped.ale.restoreState(low_level_state)

    def capture_snapshot(self):
        """Capture a complete `EnvSnapshot` of the current game and wrapper state."""
        if self.last_obs is None:
            raise RuntimeError("Cannot capture snapshot before initial reset")

        ale_state = self._clone_low_level_state()
        det_state = ()
        sig_state = ()
        if self._signals is not None:
            det = self._signals.detector
            det_state = (det.last_ball, det.contact, det.last_frame, det.direction, det.last_bounce)
            sig_state = (
                self._signals.total_bonus,
                self._signals.bounces,
                self._signals.frame,
                self._signals.lives,
                list(self._signals.history),
                self._signals.phi,
                self._signals.rally_points,
                self._signals.active,
                self._signals.prev_action,
                self._signals.paddle_dx,
                self._signals.paddle_x,
                self._signals.since_point,
            )

        preproc_buffers = None
        preproc_lives = None
        preproc_game_over = None
        if self._preproc is not None:
            preproc_buffers = [np.array(buf, copy=True) for buf in self._preproc.obs_buffer]
            preproc_lives = self._preproc.lives
            preproc_game_over = self._preproc.game_over

        obs_queue = None
        if self._framestack is not None:
            obs_queue = [np.array(frame, copy=True) for frame in self._framestack.obs_queue]

        raw_score = float(getattr(self._reward_wrapper, "raw_score", 0.0))
        reward_lives = getattr(self._reward_wrapper, "lives", None)

        return EnvSnapshot(
            ale_state=ale_state,
            detector_state=det_state,
            signals_state=sig_state,
            tracker_state=(self.baseline_brick_pixels, self.brick_pixels),
            preproc_buffers=preproc_buffers,
            preproc_lives=preproc_lives,
            preproc_game_over=preproc_game_over,
            obs_queue=obs_queue,
            stacked_obs=np.array(self.last_obs, copy=True),
            raw_score=raw_score,
            reward_lives=reward_lives,
            wall_extinction=self.wall_extinction,
            ball_speed=self.ball_speed,
            game_mode=self.current_mode,
            game_difficulty=self.current_difficulty,
        )

    def restore_snapshot(self, snapshot, source="snapshot"):
        """Restore `snapshot` into the live environment and return `(observation, info)`."""
        if not self._has_initialized_reset:
            self.env.reset()
            self._has_initialized_reset = True

        self._apply_mode_difficulty(snapshot.game_mode, snapshot.game_difficulty)
        self._restore_low_level_state(snapshot.ale_state)

        if self._signals is not None and snapshot.signals_state:
            det = self._signals.detector
            (det.last_ball, det.contact, det.last_frame, det.direction, det.last_bounce) = snapshot.detector_state
            (
                self._signals.total_bonus,
                self._signals.bounces,
                self._signals.frame,
                self._signals.lives,
                history,
                self._signals.phi,
                self._signals.rally_points,
                self._signals.active,
                self._signals.prev_action,
                self._signals.paddle_dx,
                self._signals.paddle_x,
                self._signals.since_point,
            ) = snapshot.signals_state
            self._signals.history = list(history)

        if self._preproc is not None and snapshot.preproc_buffers is not None:
            for dst, src in zip(self._preproc.obs_buffer, snapshot.preproc_buffers):
                dst[:] = src
            self._preproc.lives = snapshot.preproc_lives
            self._preproc.game_over = snapshot.preproc_game_over

        if self._framestack is not None and snapshot.obs_queue is not None:
            self._framestack.obs_queue.clear()
            for frame in snapshot.obs_queue:
                self._framestack.obs_queue.append(np.array(frame, copy=True))
            self._framestack.stacked_obs[...] = snapshot.stacked_obs

        if self._reward_wrapper is not None:
            self._reward_wrapper.raw_score = float(snapshot.raw_score)
            self._reward_wrapper.lives = snapshot.reward_lives

        self.baseline_brick_pixels, self.brick_pixels = snapshot.tracker_state
        self.wall_extinction = float(snapshot.wall_extinction)
        self.ball_speed = float(snapshot.ball_speed)
        self.last_obs = np.array(snapshot.stacked_obs, copy=True)
        self.steps_since_reset = 0
        self.steps_since_wall_capture = 0
        self.steps_since_velocity_capture = 0
        self.steps_since_special_capture = 0
        self.last_reset_source = source
        self._record_mode_episode()

        info = {
            "lives": snapshot.reward_lives,
            "raw_score": float(snapshot.raw_score),
            "wall_extinction": self.wall_extinction,
            "ball_speed": self.ball_speed,
            "reset_source": source,
            "mode": self.current_mode,
            "difficulty": self.current_difficulty,
        }
        return np.array(self.last_obs, copy=True), info

    def special_stats(self):
        total = (
            self.normal_resets
            + self.wall_pool_resets
            + self.velocity_pool_resets
            + self.late_pool_resets
            + self.second_pool_resets
        )
        return {
            name: dict(
                size=len(getattr(self, name)),
                captures=self.captures[name],
                resets=count,
                fallbacks=self.fallbacks[name],
                reset_rate=count / max(total, 1),
            )
            for name, count in (("late_pool", self.late_pool_resets), ("second_pool", self.second_pool_resets))
        }

    def reset(self, *, seed=None, options=None, allow_snapshot=False, rng=random):
        """One draw per reset. An empty pool falls back to a normal game (with optional mode sampling)."""
        if allow_snapshot and seed is None and self._has_initialized_reset:
            draw, cutoff = rng.random(), 0.0
            for source, probability in (
                ("wall_pool", self.wall_pool_prob if self.enable_wall_pool else 0.0),
                ("velocity_pool", self.velocity_pool_prob if self.enable_velocity_pool else 0.0),
                ("late_pool", self.late_pool_prob),
                ("second_pool", self.second_pool_prob),
            ):
                cutoff += probability
                if draw >= cutoff:
                    continue
                pool = getattr(self, source)
                if not pool:
                    self.fallbacks[source] += 1
                    break
                snap = (
                    pool.sample(rng)
                    if isinstance(pool, BucketedSnapshotPool)
                    else rng.choice(tuple(pool.values()))
                )
                result = self.restore_snapshot(snap, source=source)
                setattr(self, source + "_resets", getattr(self, source + "_resets") + 1)
                return result

        if len(self.mode_difficulty_pool) > 1 and (seed is None or self._has_initialized_reset):
            next_mode, next_diff = rng.choice(self.mode_difficulty_pool)
            self._apply_mode_difficulty(next_mode, next_diff)
        elif not self._has_initialized_reset:
            self._apply_mode_difficulty(self.mode_difficulty_pool[0][0], self.mode_difficulty_pool[0][1])

        obs, info = self.env.reset(seed=seed, options=options)
        self._has_initialized_reset = True
        self.normal_resets += 1
        self.last_reset_source = "normal"
        self.last_obs = np.array(obs, copy=True)
        if self.current_mode in INVISIBLE_WALL_MODES:
            self.baseline_brick_pixels = 0
        else:
            self.baseline_brick_pixels = count_brick_pixels(self._latest_native_frame)
        self.brick_pixels = self.baseline_brick_pixels
        self.wall_extinction = 0.0
        self.ball_speed = 0.0
        self.steps_since_reset = 0
        self.steps_since_wall_capture = 0
        self.steps_since_velocity_capture = 0
        self.steps_since_special_capture = 0
        self._record_mode_episode()
        info = dict(
            info,
            wall_extinction=0.0,
            ball_speed=0.0,
            reset_source="normal",
            mode=self.current_mode,
            difficulty=self.current_difficulty,
        )
        return obs, info

    def _special_candidate(self, score, lives, history):
        if self.current_mode in INVISIBLE_WALL_MODES:
            return None
        if self.steps_since_special_capture < self.capture_cooldown or self._latest_native_frame is None:
            return None
        if self.second_pool_prob and FULL_WALL_POINTS <= score < MAX_TWO_WALL_POINTS:
            name = "second_pool"
        elif self.late_pool_prob and FULL_WALL_POINTS - 8 * 7 <= score < FULL_WALL_POINTS:
            name = "late_pool"
        else:
            return None
        if name == self.last_reset_source:
            return None
        grid = brick_grid(self._latest_native_frame)
        if not grid.any() or (name == "late_pool" and grid.sum() > 8):
            return None
        (_, x0, y0), (_, x, y) = history[-2:]
        key = (
            self.current_mode,
            self.current_difficulty,
            np.packbits(grid.astype(bool)).tobytes(),
            lives,
            x > x0,
            y > y0,
        )
        return (name, key) if key not in getattr(self, name) else None

    def _maybe_capture_snapshots(self, terminated, truncated, info):
        if not (
            self.enable_wall_pool or self.enable_velocity_pool or self.late_pool_prob or self.second_pool_prob
        ):
            return
        if info.get("learning_terminal", False) or info.get("raw_score", 0) >= MAX_TWO_WALL_POINTS:
            return
        history = getattr(self._signals, "history", None)
        lives = info.get("lives", getattr(self._reward_wrapper, "lives", None))
        if not is_playable_snapshot(history, lives, terminated=terminated, truncated=truncated):
            return

        want_wall = (
            self.enable_wall_pool
            and self.steps_since_wall_capture >= self.capture_cooldown
            and self.wall_pool.bucket_index(self.wall_extinction) is not None
        )
        want_vel = (
            self.enable_velocity_pool
            and self.steps_since_velocity_capture >= self.capture_cooldown
            and self.velocity_pool.bucket_index(self.ball_speed) is not None
        )
        special = self._special_candidate(info.get("raw_score", 0), lives, history)
        if not (want_wall or want_vel or special):
            return

        snapshot = self.capture_snapshot()
        if want_wall and self.wall_pool.add(self.wall_extinction, snapshot):
            self.steps_since_wall_capture = 0
        if want_vel and self.velocity_pool.add(self.ball_speed, snapshot):
            self.steps_since_velocity_capture = 0
        if special:
            name, key = special
            pool = getattr(self, name)
            if len(pool) == self.wall_pool.bucket_capacity:
                del pool[next(iter(pool))]
            pool[key] = snapshot
            self.captures[name] += 1
            self.steps_since_special_capture = 0

    def step(self, action):
        prev_extinction = self.wall_extinction
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_obs = np.array(obs, copy=True)
        self.steps_since_reset += 1
        self.steps_since_wall_capture += 1
        self.steps_since_velocity_capture += 1
        self.steps_since_special_capture += 1

        raw_score = float(info.get("raw_score", getattr(self._reward_wrapper, "raw_score", 0.0)))
        self._update_metrics(raw_score)
        self._maybe_capture_snapshots(terminated, truncated, info)

        info = dict(
            info,
            prev_wall_extinction=prev_extinction,
            wall_extinction=self.wall_extinction,
            ball_speed=self.ball_speed,
            reset_source=self.last_reset_source,
            mode=self.current_mode,
            difficulty=self.current_difficulty,
        )
        return obs, reward, terminated, truncated, info
