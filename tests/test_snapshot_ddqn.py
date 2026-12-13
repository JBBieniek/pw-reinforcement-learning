"""Unit tests for SnapshotDDQN (Wall Pool, Velocity Pool, Value Scale Shift, and CLI toggles)."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from experiments.ConceptCheck.rewards import NativeSignals, RewardWrapper
from experiments.SnapshotDDQN.snapshots import (
    BucketedSnapshotPool,
    SnapshotEnvWrapper,
    WALL_EXTINCTION_BUCKETS,
    VELOCITY_BUCKETS,
    count_brick_pixels,
    estimate_ball_speed,
    estimate_wall_extinction,
    is_playable_snapshot,
)
from experiments.SnapshotDDQN.train import build_config, main as train_main, parse_args, train_step
from experiments.SnapshotDDQN.value_scale import (
    compute_targets,
    extinction_loss_weights,
    scale_value,
    shape_extinction_reward,
    unscale_value,
)


def make_synthetic_native_frame(brick_fraction=1.0, ball_xy=(70, 140), paddle_x=64):
    """Build a native 210x160x3 uint8 frame with controllable brick density, ball, and paddle."""
    image = np.zeros((210, 160, 3), dtype=np.uint8)
    total_cols = 144
    filled_cols = int(round(max(0.0, min(1.0, brick_fraction)) * total_cols))
    if filled_cols > 0:
        image[57:93, 8 : 8 + filled_cols] = (200, 72, 72)
    image[189:193, paddle_x : paddle_x + 16] = (200, 72, 72)
    if ball_xy is not None:
        bx, by = ball_xy
        image[by : by + 4, bx : bx + 2] = (200, 72, 72)
    return image


class CloneableMockNativeEnv(gym.Env):
    """Deterministic native-frame mock environment supporting `clone_state` / `restore_state`."""

    observation_space = gym.spaces.Box(0, 255, (210, 160, 3), dtype=np.uint8)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, episode_length=12):
        super().__init__()
        self.episode_length = episode_length
        self.t = 0
        self.lives = 5
        self.brick_fraction = 1.0
        self.ball_x = 40
        self.ball_y = 150
        self.vx = 2
        self.vy = -2

    def clone_state(self):
        return (self.t, self.lives, self.brick_fraction, self.ball_x, self.ball_y, self.vx, self.vy)

    def restore_state(self, state):
        (self.t, self.lives, self.brick_fraction, self.ball_x, self.ball_y, self.vx, self.vy) = state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.lives = 5
        self.brick_fraction = 1.0
        self.ball_x = 40
        self.ball_y = 150
        self.vx = 2
        self.vy = -2
        return make_synthetic_native_frame(self.brick_fraction, (self.ball_x, self.ball_y)), {"lives": self.lives}

    def step(self, action):
        self.t += 1
        self.ball_x = max(12, min(140, self.ball_x + self.vx))
        self.ball_y = max(100, min(170, self.ball_y + self.vy))
        # Progressively destroy wall into >50% extinction while moving at fast speed (hypot(2,-2)=2.83)
        self.brick_fraction = max(0.10, 1.0 - 0.12 * self.t)
        raw_reward = 4.0 if self.t % 2 == 0 else 1.0
        terminated = self.t >= self.episode_length
        obs = make_synthetic_native_frame(self.brick_fraction, (self.ball_x, self.ball_y))
        return obs, raw_reward, terminated, False, {"lives": self.lives}


class FastStackWrapper(gym.Wrapper):
    """Lightweight 4x84x84 wrapper around NativeSignals for fast unit-test execution."""

    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)

    def reset(self, **kwargs):
        native_obs, info = self.env.reset(**kwargs)
        small = native_obs[:84, :84, 0]
        stacked = np.stack([small] * 4, axis=0)
        return stacked, info

    def step(self, action):
        native_obs, reward, terminated, truncated, info = self.env.step(action)
        small = native_obs[:84, :84, 0]
        stacked = np.stack([small] * 4, axis=0)
        return stacked, reward, terminated, truncated, info


def build_mock_reward_env(episode_length=12):
    native = CloneableMockNativeEnv(episode_length=episode_length)
    signals = NativeSignals(native)
    stacked = FastStackWrapper(signals)
    return RewardWrapper(stacked, signals, "raw", 0.995)


class SnapshotDDQNTests(unittest.TestCase):
    def test_value_scale_invertibility_and_argmax_invariance(self):
        values = torch.tensor([-50.0, -7.0, -0.25, 0.0, 0.15, 1.0, 12.5, 85.0, 432.0])
        for eps in (0.0, 0.01, 0.05):
            scaled = scale_value(values, eps=eps)
            recovered = unscale_value(scaled, eps=eps)
            torch.testing.assert_close(recovered, values, rtol=1e-5, atol=1e-5)
            # Strictly increasing: differences must all remain positive
            self.assertTrue(torch.all(torch.diff(scaled) > 0))

    def test_compute_targets_scaled_vs_unscaled_and_terminal_mask(self):
        policy, target = nn.Linear(1, 2), nn.Linear(1, 2)
        with torch.no_grad():
            policy.weight.zero_()
            target.weight.zero_()
            policy.bias.copy_(torch.tensor([9.0, 2.0]))
            # Target stores rescaled values when value_scale=True
            true_next_q = torch.tensor([10.0, 40.0])
            target.bias.copy_(scale_value(true_next_q, eps=0.01))

        states = torch.zeros(2, 1)
        rewards = torch.tensor([[4.0], [7.0]])
        terminal = torch.tensor([[False], [True]])
        ddqn_scaled = compute_targets(
            policy, target, states, rewards, terminal, 0.5, "double-dqn", value_scale=True, value_scale_eps=0.01
        )
        # Policy picks action 0 -> true_next_q[0] = 10.0 -> non-terminal target = h(4 + 0.5*10 = 9), terminal = h(7)
        expected_scaled = scale_value(torch.tensor([[9.0], [7.0]]), eps=0.01)
        torch.testing.assert_close(ddqn_scaled, expected_scaled, rtol=1e-5, atol=1e-5)

        # With value_scale=False, matches standard ConceptCheck Double DQN
        with torch.no_grad():
            target.bias.copy_(torch.tensor([1.0, 4.0]))
        ddqn_raw = compute_targets(
            policy, target, states, torch.tensor([[2.0], [3.0]]), terminal, 0.5, "double-dqn", value_scale=False
        )
        torch.testing.assert_close(ddqn_raw, torch.tensor([[2.5], [3.0]]))

    def test_extinction_reward_and_loss_weights_respect_toggle(self):
        # Zero raw reward stays zero (no bounce farming); potential aux reward stays unscaled
        self.assertAlmostEqual(
            shape_extinction_reward(0.0, 0.05, 0.8, enabled=True, extinction_reward_scale=1.0), 0.05
        )
        self.assertAlmostEqual(
            shape_extinction_reward(4.0, 0.05, 0.75, enabled=True, extinction_reward_scale=1.0),
            4.0 * 1.75 + 0.05,
        )
        self.assertAlmostEqual(
            shape_extinction_reward(4.0, 0.05, 0.75, enabled=False, extinction_reward_scale=1.0),
            4.05,
        )

        ext = torch.tensor([[0.0], [0.5], [1.0]])
        weights_on = extinction_loss_weights(ext, enabled=True, extinction_loss_scale=1.0)
        self.assertAlmostEqual(float(weights_on.mean()), 1.0, places=6)
        self.assertGreater(float(weights_on[2]), float(weights_on[0]))

        weights_off = extinction_loss_weights(ext, enabled=False, extinction_loss_scale=1.0)
        torch.testing.assert_close(weights_off, torch.ones_like(ext))

    def test_wall_extinction_and_ball_speed_estimators(self):
        full_frame = make_synthetic_native_frame(1.0)
        quarter_left = make_synthetic_native_frame(0.25)
        base_px = count_brick_pixels(full_frame)
        self.assertEqual(base_px, 36 * 144)
        self.assertAlmostEqual(estimate_wall_extinction(count_brick_pixels(quarter_left), base_px), 0.75, places=2)
        # Invisible wall fallback (baseline_brick_pixels == 0) uses raw_score modulo 432
        self.assertAlmostEqual(estimate_wall_extinction(0, 0, raw_score=324.0), 0.75, places=5)

        # Ball moving at dx=2, dy=-3 per native frame -> speed = hypot(2, -3) = sqrt(13) ~= 3.60555
        history = [(t, 30.0 + 2.0 * t, 170.0 - 3.0 * t) for t in range(1, 7)]
        self.assertAlmostEqual(estimate_ball_speed(history), 13.0**0.5, places=4)
        self.assertTrue(is_playable_snapshot(history, lives=3))
        # Low downward ball near bottom gutter is rejected as unplayable
        late_drop = [(t, 60.0, 170.0 + 4.0 * t) for t in range(1, 5)]
        self.assertFalse(is_playable_snapshot(late_drop, lives=3))

    def test_bucketed_pool_balances_sampling_across_buckets(self):
        pool = BucketedSnapshotPool(WALL_EXTINCTION_BUCKETS, bucket_capacity=4)
        for i in range(4):
            self.assertTrue(pool.add(0.30, f"low-{i}"))
        self.assertTrue(pool.add(0.90, "high-0"))
        self.assertEqual(pool.bucket_counts(), [4, 0, 0, 1])

        rng = random.Random(42)
        draws = [pool.sample(rng) for _ in range(400)]
        high_share = sum(d == "high-0" for d in draws) / len(draws)
        # Uniform across non-empty buckets -> ~50% despite 1 vs 4 items
        self.assertTrue(0.40 <= high_share <= 0.60)

    def test_snapshot_wrapper_captures_restores_and_honors_pool_toggles(self):
        # 1. Both pools enabled
        env = SnapshotEnvWrapper(
            build_mock_reward_env(episode_length=10),
            enable_wall_pool=True,
            enable_velocity_pool=True,
            wall_pool_prob=0.5,
            velocity_pool_prob=0.5,
            bucket_capacity=8,
            capture_cooldown=2,
        )
        env.reset(seed=7, allow_snapshot=False)
        for _ in range(10):
            _, _, terminated, _, info = env.step(2)
            if terminated:
                break
        self.assertGreater(len(env.wall_pool), 0)
        self.assertGreater(len(env.velocity_pool), 0)

        rng = random.Random(123)
        sources = set()
        for _ in range(20):
            _, r_info = env.reset(allow_snapshot=True, rng=rng)
            sources.add(r_info["reset_source"])
        self.assertIn("wall_pool", sources)
        self.assertIn("velocity_pool", sources)

        # Verify restored snapshot deterministically replays identical trajectory
        snap = env.wall_pool.sample(random.Random(1))
        obs1, info1 = env.restore_snapshot(snap, source="wall_pool")
        step1 = env.step(2)
        obs2, info2 = env.restore_snapshot(snap, source="wall_pool")
        step2 = env.step(2)
        self.assertTrue(np.array_equal(obs1, obs2))
        self.assertEqual(info1["raw_score"], info2["raw_score"])
        self.assertEqual(step1[1], step2[1])
        self.assertEqual(step1[4]["raw_score"], step2[4]["raw_score"])

        # 2. Both pools disabled -> zero captures and only normal resets
        env_off = SnapshotEnvWrapper(
            build_mock_reward_env(episode_length=10),
            enable_wall_pool=False,
            enable_velocity_pool=False,
            capture_cooldown=1,
        )
        env_off.reset(seed=7, allow_snapshot=False)
        for _ in range(8):
            env_off.step(2)
        self.assertEqual(len(env_off.wall_pool), 0)
        self.assertEqual(len(env_off.velocity_pool), 0)
        _, off_info = env_off.reset(allow_snapshot=True)
        self.assertEqual(off_info["reset_source"], "normal")

    def test_cli_flags_and_end_to_end_training_smoke(self):
        # Verify CLI toggle parsing (--no-wall-pool, --velocity-pool, --no-value-scale)
        parser, args = parse_args(
            [
                "--output",
                "dummy_out",
                "--no-wall-pool",
                "--velocity-pool",
                "--velocity-pool-prob",
                "0.75",
                "--no-value-scale",
            ]
        )
        cfg = build_config(args, {}, parser)
        self.assertFalse(cfg["wall_pool"])
        self.assertTrue(cfg["velocity_pool"])
        self.assertEqual(cfg["velocity_pool_prob"], 0.75)
        self.assertFalse(cfg["value_scale"])

        # End-to-end training smoke test with all 3 features active on CPU
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            with patch(
                "experiments.SnapshotDDQN.train.make_env",
                side_effect=lambda *a, **kw: build_mock_reward_env(episode_length=8),
            ):
                train_main(
                    [
                        "--output",
                        str(out_dir),
                        "--decisions",
                        "24",
                        "--min-replay-size",
                        "8",
                        "--batch-size",
                        "4",
                        "--train-freq",
                        "2",
                        "--snapshot-cooldown",
                        "2",
                        "--eval-every",
                        "0",
                        "--device",
                        "cpu",
                        "--seed",
                        "42",
                    ]
                )
            progress = json.loads((out_dir / "model.progress.json").read_text(encoding="utf-8"))
            self.assertEqual(progress["status"], "completed")
            self.assertEqual(progress["decisions"], 24)
            self.assertGreater(progress["gradient_updates"], 0)
            self.assertTrue(progress["wall_pool_enabled"])
            self.assertTrue(progress["velocity_pool_enabled"])
            self.assertTrue(progress["value_scale_enabled"])
            self.assertGreater(progress["wall_pool_size"], 0)
            self.assertGreater(progress["velocity_pool_size"], 0)
            self.assertTrue((out_dir / "model.pt").exists())


if __name__ == "__main__":
    unittest.main()
