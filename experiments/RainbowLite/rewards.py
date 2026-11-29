"""Breakout environment and reward variants for Rainbow-Lite."""

import math
from pathlib import Path
import sys
import ale_py
import gymnasium as gym

try:
    from experiments.ConceptCheck.rewards import NativeSignals
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.ConceptCheck.rewards import NativeSignals


def extra_reward(variant, native_bonus, phi, next_phi, terminal, gamma):
    """Compute auxiliary shaping reward for the selected variant."""
    if variant == "raw":
        return 0.0
    if variant == "small-bounce":
        return 0.05 * native_bonus
    if variant == "landing":
        return 0.1 * (gamma * (0.0 if terminal else next_phi) - phi)
    if variant == "combined":
        return 0.05 * native_bonus + 0.03 * (gamma * (0.0 if terminal else next_phi) - phi)
    raise ValueError(f"Unknown reward variant: {variant}")


class RewardWrapper(gym.Wrapper):
    """Attach raw_reward, aux_reward, and life-loss learning_terminal metadata."""

    def __init__(self, env, signals, variant, gamma):
        super().__init__(env)
        if variant not in ("raw", "small-bounce", "landing", "combined"):
            raise ValueError("Unknown reward variant")
        if not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be finite and between zero and one")
        self.signals = signals
        self.variant = variant
        self.gamma = gamma
        self.raw_score = 0.0
        self.lives = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.raw_score = 0.0
        self.lives = info.get("lives")
        return observation, info

    def step(self, action):
        phi = self.signals.phi
        bonus = self.signals.total_bonus
        bounces = self.signals.bounces
        observation, raw, terminated, truncated, info = self.env.step(action)
        lives = info.get("lives")
        lost = self.lives is not None and lives is not None and lives < self.lives
        learning_terminal = bool(terminated or lost)
        aux = extra_reward(
            self.variant,
            self.signals.total_bonus - bonus,
            phi,
            self.signals.phi,
            learning_terminal,
            self.gamma,
        )
        self.raw_score += float(raw)
        self.lives = lives
        info = dict(
            info,
            raw_reward=float(raw),
            aux_reward=float(aux),
            raw_score=self.raw_score,
            learning_terminal=learning_terminal,
            paddle_bounces=self.signals.bounces - bounces,
        )
        return observation, float(raw) + aux, terminated, truncated, info


def make_env(variant="raw", mode=0, difficulty=0, frame_skip=4, sticky=0.25, gamma=0.99, render_mode=None):
    """Create wrapped ALE/Breakout-v5 environment with 4x84x84 grayscale observations."""
    gym.register_envs(ale_py)
    native = gym.make(
        "ALE/Breakout-v5",
        mode=mode,
        difficulty=difficulty,
        frameskip=1,
        repeat_action_probability=sticky,
        render_mode=render_mode,
    )
    signals = NativeSignals(native)
    env = gym.wrappers.AtariPreprocessing(
        signals,
        frame_skip=frame_skip,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return RewardWrapper(env, signals, variant, gamma)
