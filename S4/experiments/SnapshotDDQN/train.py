"""Snapshot 4 + Step A Pure-RL Training (Dueling, N-step, Munchausen DDQN, PER, Multi-Mode RL)."""

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import sys
import time
import numpy as np
import torch
from torch import nn

# Allow direct execution even when the working directory contains the older experiments/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ConceptCheck.model import Network, configure
from experiments.ConceptCheck.motion import motion_observation
from experiments.ConceptCheck.rewards import REWARD_VARIANTS, COMBO_BOUNCE_WEIGHT, make_env
from experiments.ConceptCheck.evaluate import Serve

if __package__:
    from .replay import FrameReplayBuffer, NStepAccumulator
    from .masked_env import MaskedSnapshotEnv
    from .snapshots import ALL_BENCHMARK_MODES, ALL_DIFFICULTIES
    from .value_scale import compute_targets, extinction_loss_weights, shape_extinction_reward
else:
    from replay import FrameReplayBuffer, NStepAccumulator
    from masked_env import MaskedSnapshotEnv
    from snapshots import ALL_BENCHMARK_MODES, ALL_DIFFICULTIES
    from value_scale import compute_targets, extinction_loss_weights, shape_extinction_reward


DEFAULT_CONFIG = {
    "lr": 5e-5,
    "gamma": 0.995,
    "buffer_capacity": 700_000,
    "train_freq": 2,
    "batch_size": 32,
    "min_replay_size": 20_000,
    "target_update_freq": 10_000,
    "target_tau": 0.0,
    "algorithm": "double-dqn",
    "mode": 0,
    "difficulty": 0,
    "multi_mode": False,
    "train_modes": list(ALL_BENCHMARK_MODES),
    "train_difficulties": list(ALL_DIFFICULTIES),
    "frame_skip": 4,
    "sticky_action_probability": 0.25,
    "epsilon_start": 1.0,
    "epsilon_end": 0.1,
    "epsilon_decay_steps": 1_000_000,
    "wall_pool": True,
    "wall_pool_prob": 0.30,
    "velocity_pool": True,
    "velocity_pool_prob": 0.30,
    "late_pool_prob": 0.0,
    "second_pool_prob": 0.0,
    "brick_map": False,
    "extra_physics": False,
    "dueling": False,
    "n_step": 1,
    "munchausen": False,
    "munchausen_alpha": 0.90,
    "munchausen_tau": 0.03,
    "munchausen_clip": -1.0,
    "per": False,
    "per_alpha": 0.50,
    "per_beta_start": 0.40,
    "per_beta_end": 1.00,
    "per_eps": 1e-6,
    "aux_anneal_steps": 0,
    "terminal_on_life_loss": True,
    "fade_bounce": False,
    "pool_bucket_capacity": 32,
    "snapshot_cooldown": 25,
    "value_scale": True,
    "value_scale_eps": 0.01,
    "extinction_reward_scale": 1.0,
    "extinction_loss_scale": 1.0,
}


def step_a_preset_overrides(*, has_start):
    """Pure-RL Step A preset: Dueling + 3-step + Munchausen + PER + Multi-Mode + Shaping Anneal."""
    return {
        "dueling": True,
        "n_step": 3,
        "munchausen": True,
        "munchausen_alpha": 0.90,
        "munchausen_tau": 0.03,
        "munchausen_clip": -1.0,
        "per": True,
        "per_alpha": 0.50,
        "per_beta_start": 0.40,
        "per_beta_end": 1.00,
        "multi_mode": True,
        "train_modes": list(ALL_BENCHMARK_MODES),
        "train_difficulties": list(ALL_DIFFICULTIES),
        "epsilon_start": 0.05 if has_start else 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay_steps": 1_000_000,
        "aux_anneal_steps": 1_500_000,
        "target_tau": 0.002,
        "batch_size": 64,
    }


@dataclass
class RunState:
    """Mutable metrics and counters tracked across the SnapshotDDQN training loop."""

    began: float = field(default_factory=time.perf_counter)
    status: str = "running"
    error: str | None = None
    step: int = 0
    updates: int = 0
    episode_score: float = 0.0
    last_score: float = 0.0
    last_full_episode_score: float = 0.0
    last_peak_raw_score: float = 0.0
    aux_total: float = 0.0
    episode_aux: float = 0.0
    last_aux: float = 0.0
    aux_scale: float = 1.0
    loss_value: float = 0.0
    grad_norm: float = 0.0
    q_std: float = 0.0
    feature_std: float | None = None
    collapsed_checks: int = 0
    epsilon: float = 1.0
    per_beta: float = 0.4
    fire_retries: int = 0
    serve_timeouts: int = 0
    trace: object = field(default_factory=hashlib.sha256)


def digest(value):
    """Compute deterministic SHA-256 hex digest over tensors, arrays, and containers."""
    hasher = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            hasher.update(str((item.dtype, item.shape)).encode())
            hasher.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            for element in item:
                add(element)
        else:
            hasher.update(repr(item).encode())

    add(value)
    return hasher.hexdigest()


def publish(temporary, path):
    # Windows readers can hold the destination without FILE_SHARE_DELETE briefly.
    for attempt in range(25):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def write_json(path, value):
    """Atomically write JSON file via a `.tmp` sibling."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    publish(temporary, path)


def capture_rng(device):
    """Snapshot Python, NumPy, PyTorch CPU, and optional CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(state, device):
    """Restore Python, NumPy, PyTorch CPU, and optional CUDA RNG states."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def select_action(policy, state, epsilon, env, device):
    """Choose an epsilon-greedy action from the images and ball motion."""
    if epsilon > 0 and random.random() < epsilon:
        return env.action_space.sample()
    with torch.no_grad():
        obs = tuple(torch.from_numpy(part).unsqueeze(0).to(device) for part in state)
        return int(policy(obs).argmax(1))


def compute_epsilon(cfg, progress_step):
    """Linearly decay epsilon from `epsilon_start` to `epsilon_end`."""
    span = cfg["epsilon_start"] - cfg["epsilon_end"]
    decayed = cfg["epsilon_start"] - span * progress_step / cfg["epsilon_decay_steps"]
    return max(cfg["epsilon_end"], decayed)


def compute_per_beta(cfg, step, total_steps):
    """Linearly anneal PER importance-sampling beta over `total_steps`."""
    if not cfg["per"]:
        return 1.0
    frac = min(1.0, max(0.0, float(step) / max(1, int(total_steps))))
    return cfg["per_beta_start"] + frac * (cfg["per_beta_end"] - cfg["per_beta_start"])


def compute_aux_scale(cfg, step):
    """Linearly anneal heuristic auxiliary reward multiplier from 1.0 down to 0.0."""
    horizon = int(cfg.get("aux_anneal_steps", 0))
    if horizon <= 0:
        return 1.0
    return max(0.0, 1.0 - float(step) / float(horizon))


@torch.no_grad()
def polyak_update(policy, target, tau):
    """Soft-update `target` parameters toward `policy` with weight `tau`."""
    tau = float(tau)
    for t_param, p_param in zip(target.parameters(), policy.parameters()):
        t_param.data.lerp_(p_param.data, tau)


def check_feature_collapse(policy, states, collapsed_checks):
    """Measure conv feature std and raise if features stay collapsed for 3 consecutive checks."""
    with torch.no_grad():
        feature_std = float(policy.conv(states[0].float() / 255.0).std(dim=0).mean())
    collapsed_checks = collapsed_checks + 1 if feature_std < 1e-10 else 0
    if collapsed_checks >= 3:
        raise RuntimeError("Image features collapsed")
    return feature_std, collapsed_checks


def stack_observations(states, device):
    images, motion = zip(*states)
    return torch.as_tensor(np.stack(images), device=device), torch.as_tensor(np.stack(motion), device=device)


def feature_flags(cfg):
    return dict(brick_map=cfg["brick_map"], extra_physics=cfg["extra_physics"])


def model_flags(cfg):
    return dict(brick_map=cfg["brick_map"], extra_physics=cfg["extra_physics"], dueling=cfg["dueling"])


def load_network_weights(network, weights):
    """Load policy weights with lossless warm-start for zero-init branches and Dueling value head."""
    initial = network.state_dict()
    extra = {
        key: value
        for key, value in initial.items()
        if key.startswith(("bricks.", "physics."))
        and not any(k.startswith(key.split(".")[0] + ".") for k in weights)
    }
    if getattr(network, "value", None) is not None and "value.weight" not in weights:
        # Lossless Dueling decomposition: V(h) = mean_a Q_old(h, a), so V(h) + (A(h, a) - mean_a A(h, a)) == Q_old(h, a)
        extra["value.weight"] = weights["fc.2.weight"].mean(dim=0, keepdim=True).clone()
        extra["value.bias"] = weights["fc.2.bias"].mean(dim=0, keepdim=True).reshape(1).clone()
    network.load_state_dict({**extra, **weights}, strict=True)


def initialize_models(cfg, start, device):
    policy = Network(**model_flags(cfg)).to(device)
    target = Network(**model_flags(cfg)).to(device)
    # Original image and motion parameter order must match the optimizer in Snapshot 3.
    groups = [
        {"params": [p for k, p in policy.named_parameters() if k.startswith(("conv.", "fc."))]},
        {"params": policy.motion.parameters()},
    ]
    for name in ("bricks", "physics", "value"):
        branch = getattr(policy, name, None)
        if branch is not None:
            groups.append({"params": branch.parameters()})
    optimizer = torch.optim.Adam(groups, lr=cfg["lr"])
    if start:
        load_network_weights(policy, start["policy_net"])
    if "optimizer" in start:
        load_network_weights(target, start["target_net"])
        optimizer.load_state_dict(start["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = cfg["lr"]
        if "rng" in start:
            restore_rng(start["rng"], device)
    else:
        target.load_state_dict(policy.state_dict())
    target.eval().requires_grad_(False)
    return policy, target, optimizer


def train_step(policy, target, optimizer, replay, cfg, device, *, per_beta=0.4):
    """Run one DDQN / Munchausen-DDQN gradient step with optional n-step, PER, and value scaling."""
    indices, batch, is_weights_np = replay.sample_batch(cfg["batch_size"], beta=per_beta)
    if len(batch[0]) == 7:
        states, actions, rewards, next_states, terminal, extinctions, discounts = zip(*batch)
        discounts_t = torch.tensor(discounts, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        states, actions, rewards, next_states, terminal, extinctions = zip(*batch)
        discounts_t = None

    states_t = stack_observations(states, device)
    next_states_t = stack_observations(next_states, device)
    actions_t = torch.tensor(actions, device=device).unsqueeze(1)
    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    terminal_t = torch.tensor(terminal, dtype=torch.bool, device=device).unsqueeze(1)
    extinctions_t = torch.tensor(extinctions, dtype=torch.float32, device=device).unsqueeze(1)
    is_weights_t = torch.tensor(is_weights_np, dtype=torch.float32, device=device).unsqueeze(1)

    q_values = policy(states_t)
    predicted = q_values.gather(1, actions_t)
    expected = compute_targets(
        policy,
        target,
        next_states_t,
        rewards_t,
        terminal_t,
        cfg["gamma"],
        cfg["algorithm"],
        value_scale=cfg["value_scale"],
        value_scale_eps=cfg["value_scale_eps"],
        discounts=discounts_t,
        munchausen=cfg["munchausen"],
        states=states_t,
        actions=actions_t,
        munchausen_alpha=cfg["munchausen_alpha"],
        munchausen_tau=cfg["munchausen_tau"],
        munchausen_clip=cfg["munchausen_clip"],
    )
    td_errors = (expected - predicted).detach().squeeze(1).cpu().numpy()
    elementwise = nn.functional.smooth_l1_loss(predicted, expected, reduction="none")
    ext_weights = extinction_loss_weights(
        extinctions_t,
        enabled=cfg["value_scale"],
        extinction_loss_scale=cfg["extinction_loss_scale"],
    )
    loss = (is_weights_t * ext_weights * elementwise).mean()

    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), 10.0))
    if not torch.isfinite(loss) or not math.isfinite(grad_norm):
        raise FloatingPointError("Non-finite update")
    optimizer.step()
    replay.update_priorities(indices, td_errors)
    return float(loss.detach()), grad_norm, float(q_values.detach().std()), states_t


def _parse_int_csv(raw):
    try:
        values = [int(part.strip()) for part in str(raw).split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers, got {raw!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("CSV integer list must not be empty")
    return values


def parse_args(argv=None):
    """Parse CLI arguments for SnapshotDDQN + Step A pure-RL training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("step-a",),
        default=None,
        help="Activate full Step A pure-RL upgrade preset (individual CLI flags still override)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the config and print it without starting or creating files",
    )
    parser.add_argument("--start", type=Path, help="Snapshot 3/4 policy export or trusted full training checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=1_000_000)
    parser.add_argument("--reward", choices=REWARD_VARIANTS)
    parser.add_argument("--algorithm", choices=["dqn", "double-dqn"], default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=500_000, help="Absolute decision interval, 0 disables evaluation")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--export-only", action="store_true", help="Publish policy snapshots for the six-mode CPU evaluator")
    parser.add_argument("--eval-seed", type=int, default=1847319063)
    parser.add_argument("--prefill-games", type=int, default=0, help="Optional frozen-policy training games for snapshot pools")
    parser.add_argument("--prefill-seed", type=int, default=2891786210)
    parser.add_argument("--train-modes", type=_parse_int_csv, default=None, help="Comma-separated Breakout/Breakthru modes for --multi-mode")
    parser.add_argument("--train-difficulties", type=_parse_int_csv, default=None, help="Comma-separated difficulties (0,1) for --multi-mode")

    for flag in (
        "brick-map",
        "extra-physics",
        "terminal-on-life-loss",
        "fade-bounce",
        "dueling",
        "munchausen",
        "per",
        "multi-mode",
        "wall-pool",
        "velocity-pool",
        "value-scale",
    ):
        parser.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=None)

    for name, kind in (
        ("lr", float),
        ("gamma", float),
        ("buffer-capacity", int),
        ("train-freq", int),
        ("batch-size", int),
        ("min-replay-size", int),
        ("target-update-freq", int),
        ("target-tau", float),
        ("mode", int),
        ("difficulty", int),
        ("frame-skip", int),
        ("sticky-action-probability", float),
        ("epsilon-start", float),
        ("epsilon-end", float),
        ("epsilon-decay-steps", int),
        ("wall-pool-prob", float),
        ("velocity-pool-prob", float),
        ("late-pool-prob", float),
        ("second-pool-prob", float),
        ("pool-bucket-capacity", int),
        ("snapshot-cooldown", int),
        ("value-scale-eps", float),
        ("extinction-reward-scale", float),
        ("extinction-loss-scale", float),
        ("n-step", int),
        ("munchausen-alpha", float),
        ("munchausen-tau", float),
        ("munchausen-clip", float),
        ("per-alpha", float),
        ("per-beta-start", float),
        ("per-beta-end", float),
        ("per-eps", float),
        ("aux-anneal-steps", int),
    ):
        parser.add_argument("--" + name, type=kind, default=None)
    return parser, parser.parse_args(argv)


def build_config(args, start, parser):
    """Merge defaults, checkpoint config, optional `--preset step-a`, and CLI overrides."""
    previous = start.get("config", {})
    preset = step_a_preset_overrides(has_start=bool(start)) if args.preset == "step-a" else {}
    cfg = {}
    for name, default in DEFAULT_CONFIG.items():
        value = getattr(args, name, None)
        if value is not None:
            cfg[name] = value
        elif name in preset:
            cfg[name] = preset[name]
        else:
            cfg[name] = previous.get(name, default)
    cfg["reward"] = args.reward or previous.get("reward", "combo")
    cfg["seed"] = args.seed if args.seed is not None else previous.get("seed", secrets.randbits(32))
    cfg["train_modes"] = [int(m) for m in cfg["train_modes"]]
    cfg["train_difficulties"] = [int(d) for d in cfg["train_difficulties"]]

    active_pool_prob = (
        (cfg["wall_pool_prob"] if cfg["wall_pool"] else 0.0)
        + (cfg["velocity_pool_prob"] if cfg["velocity_pool"] else 0.0)
        + cfg["late_pool_prob"]
        + cfg["second_pool_prob"]
    )
    if (
        not cfg["multi_mode"]
        and (cfg["brick_map"] or cfg["extra_physics"] or cfg["late_pool_prob"] or cfg["second_pool_prob"])
        and cfg["mode"] != 0
    ):
        parser.error("Single-mode brick detector and special pools require mode 0 (or enable --multi-mode)")
    if cfg["fade_bounce"] and cfg["reward"] != "combo":
        parser.error("--fade-bounce requires the combo reward")
    if start and ("optimizer" in start) != ("target_net" in start):
        parser.error("Incomplete training checkpoint: target and Adam must be present together")
    if "optimizer" in start and any(cfg[k] != previous.get(k, False) for k in model_flags(cfg)):
        parser.error("Use a numbered policy export to change the architecture, not a full resume file")
    eval_ranges = ((args.eval_seed, args.eval_episodes), (1847319063, 100))
    if any(first <= cfg["seed"] < first + length for first, length in eval_ranges):
        parser.error("Training and evaluation must use separate seeds")
    if args.prefill_games:
        if not start or args.prefill_games < 0 or not 0 <= args.prefill_seed <= 2**32 - args.prefill_games:
            parser.error("Pool preparation requires starting weights and a valid range of seeds")
        for first, length in eval_ranges:
            if max(first, args.prefill_seed) < min(first + length, args.prefill_seed + args.prefill_games):
                parser.error("Pool preparation must not use evaluation seeds")

    valid_ale_modes = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44}
    invalid = (
        args.decisions <= 0
        or args.eval_every < 0
        or args.eval_episodes <= 0
        or not 0 <= args.eval_seed <= 2**32 - args.eval_episodes
        or not 1 <= cfg["batch_size"] <= cfg["min_replay_size"] <= cfg["buffer_capacity"]
        or cfg["train_freq"] <= 0
        or not math.isfinite(cfg["lr"])
        or cfg["lr"] <= 0
        or cfg["target_update_freq"] <= 0
        or not 0.0 <= cfg["target_tau"] <= 1.0
        or cfg["frame_skip"] <= 0
        or not 0 <= cfg["sticky_action_probability"] <= 1
        or not 0 <= cfg["epsilon_end"] <= cfg["epsilon_start"] <= 1
        or cfg["epsilon_decay_steps"] <= 0
        or not 0 <= cfg["gamma"] <= 1
        or not 0 <= cfg["seed"] < 2**32
        or not 0.0 <= cfg["wall_pool_prob"] <= 1.0
        or not 0.0 <= cfg["velocity_pool_prob"] <= 1.0
        or not 0 <= cfg["late_pool_prob"] <= 1
        or not 0 <= cfg["second_pool_prob"] <= 1
        or active_pool_prob > 1.0 + 1e-9
        or cfg["pool_bucket_capacity"] <= 0
        or cfg["snapshot_cooldown"] <= 0
        or cfg["value_scale_eps"] < 0.0
        or cfg["extinction_reward_scale"] < 0.0
        or cfg["extinction_loss_scale"] < 0.0
        or cfg["n_step"] <= 0
        or not 0.0 <= cfg["munchausen_alpha"] <= 1.0
        or cfg["munchausen_tau"] <= 0.0
        or cfg["munchausen_clip"] >= 0.0
        or not 0.0 <= cfg["per_alpha"] <= 1.0
        or not 0.0 <= cfg["per_beta_start"] <= cfg["per_beta_end"] <= 1.0
        or cfg["per_eps"] <= 0.0
        or cfg["aux_anneal_steps"] < 0
        or not cfg["train_modes"]
        or not cfg["train_difficulties"]
        or any(m not in valid_ale_modes for m in cfg["train_modes"])
        or any(d not in (0, 1) for d in cfg["train_difficulties"])
    )
    if invalid:
        parser.error("Invalid decision budget, replay, RL parameters, snapshot pool, value scale, or seed")
    return cfg


def build_mode_difficulty_pool(cfg):
    if not cfg["multi_mode"]:
        return ((cfg["mode"], cfg["difficulty"]),)
    return tuple((m, d) for m in cfg["train_modes"] for d in cfg["train_difficulties"])


def make_snapshot_env(cfg):
    """Construct the training environment with the configured snapshot pools and mode curriculum."""
    base_env = make_env(
        cfg["reward"],
        cfg["mode"],
        cfg["difficulty"],
        cfg["frame_skip"],
        cfg["sticky_action_probability"],
        cfg["gamma"],
    )
    return MaskedSnapshotEnv(
        base_env,
        enable_wall_pool=cfg["wall_pool"],
        enable_velocity_pool=cfg["velocity_pool"],
        wall_pool_prob=cfg["wall_pool_prob"],
        velocity_pool_prob=cfg["velocity_pool_prob"],
        late_pool_prob=cfg["late_pool_prob"],
        second_pool_prob=cfg["second_pool_prob"],
        bucket_capacity=cfg["pool_bucket_capacity"],
        capture_cooldown=cfg["snapshot_cooldown"],
        mode_difficulty_pool=build_mode_difficulty_pool(cfg),
    )


@torch.inference_mode()
def prepare_pools(args, cfg, env, policy, device):
    """Collect playable positions on separate training seeds, without gradients or replay."""
    opts = feature_flags(cfg)
    mode_pool = env.mode_difficulty_pool
    stats = dict(games=0, decisions=0, reached_432=0, capped=0, first_seed=args.prefill_seed)
    for game in range(args.prefill_games):
        target_mode, target_diff = mode_pool[game % len(mode_pool)]
        env._apply_mode_difficulty(target_mode, target_diff)
        state, _ = env.reset(seed=args.prefill_seed + game, allow_snapshot=False)
        serve = Serve()
        for _ in range(27_000):
            obs = motion_observation(env, state, **opts)
            action = 1 if serve.pending else select_action(policy, obs, 0, env, device)
            state, _, terminated, truncated, info = env.step(action)
            stats["decisions"] += 1
            serve.update(env, info["life_lost"])
            if terminated or truncated:
                break
        stats["games"] += 1
        stats["reached_432"] += int(info["raw_score"] >= 432)
        stats["capped"] += int(not terminated)
        write_json(
            args.output / "prefill.progress.json",
            {
                **stats,
                "total_games": args.prefill_games,
                "special_pools": env.special_stats(),
                "wall_pool": len(env.wall_pool),
                "velocity_pool": len(env.velocity_pool),
            },
        )
        if stats["games"] % 10 == 0 or stats["games"] == args.prefill_games:
            print(
                f"prefill {stats['games']}/{args.prefill_games} games, {stats['decisions']} decisions, "
                f"late={len(env.late_pool)}, second={len(env.second_pool)}",
                flush=True,
            )
    if cfg["second_pool_prob"] and not env.second_pool:
        print("No second-wall snapshot yet. Unavailable starts fall back to normal games.", flush=True)
    env.normal_resets = 0


def setup_training(args, cfg, start, device):
    """Initialize RNGs, snapshot environment, DDQN networks, optimizer, and state hashes."""
    configure(device)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    policy, target, optimizer = initialize_models(cfg, start, device)
    env = make_snapshot_env(cfg)
    try:
        if args.prefill_games:
            prepare_pools(args, cfg, env, policy, device)
        state, _ = env.reset(seed=cfg["seed"], allow_snapshot=False)
        state = motion_observation(env, state, **feature_flags(cfg))
        env.action_space.seed(cfg["seed"])
    except BaseException:
        env.close()
        raise

    write_json(
        args.output / "initial_state_hashes.json",
        {
            "policy": digest(policy.state_dict()),
            "target": digest(target.state_dict()),
            "optimizer": digest(optimizer.state_dict()),
            "rng": digest(capture_rng(device)),
            "observation": digest(state),
        },
    )
    return env, policy, target, optimizer, state


def write_progress(output_dir, run, args, cfg, replay, env, source_step):
    """Persist live training and snapshot-pool metrics to `model.progress.json`."""
    elapsed = time.perf_counter() - run.began
    write_json(
        output_dir / "model.progress.json",
        {
            "status": run.status,
            "pid": os.getpid(),
            "decisions": run.step,
            "absolute_step": source_step + run.step,
            "total_steps": args.decisions,
            "training_steps_per_second": run.step / elapsed if elapsed else None,
            "elapsed_seconds": elapsed,
            "epsilon": run.epsilon,
            "per_beta": run.per_beta,
            "aux_scale": run.aux_scale,
            "loss": run.loss_value,
            "gradient_norm": run.grad_norm,
            "q_std": run.q_std,
            "feature_std": run.feature_std,
            "replay_size": len(replay),
            "gradient_updates": run.updates,
            "last_episode_reward": run.last_score,
            "last_full_episode_reward": run.last_full_episode_score,
            "last_peak_raw_score": run.last_peak_raw_score,
            "last_episode_aux": run.last_aux,
            "total_aux": run.aux_total,
            "rl_features": {
                "dueling": cfg["dueling"],
                "n_step": cfg["n_step"],
                "munchausen": cfg["munchausen"],
                "per": cfg["per"],
                "multi_mode": cfg["multi_mode"],
                "target_tau": cfg["target_tau"],
                "aux_anneal_steps": cfg["aux_anneal_steps"],
            },
            "wall_pool_enabled": cfg["wall_pool"],
            "wall_pool_size": len(env.wall_pool),
            "wall_pool_buckets": env.wall_pool.bucket_counts(),
            "velocity_pool_enabled": cfg["velocity_pool"],
            "velocity_pool_size": len(env.velocity_pool),
            "velocity_pool_buckets": env.velocity_pool.bucket_counts(),
            "special_pools": env.special_stats(),
            "mode_episode_counts": env.mode_episode_counts,
            "fire_retries": run.fire_retries,
            "serve_timeouts": run.serve_timeouts,
            "value_scale_enabled": cfg["value_scale"],
            "resets": {
                "normal": env.normal_resets,
                "wall_pool": env.wall_pool_resets,
                "velocity_pool": env.velocity_pool_resets,
                "late_pool": env.late_pool_resets,
                "second_pool": env.second_pool_resets,
            },
            "warmup_trace_sha256": run.trace.hexdigest() if run.step >= cfg["min_replay_size"] else None,
            "error": run.error,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def save_checkpoint(output_dir, policy, target, optimizer, cfg, device, run, source_step):
    """Atomically save DDQN weights, optimizer state, config, and RNG state."""
    temporary = output_dir / "model.tmp"
    torch.save(
        {
            "policy_net": policy.state_dict(),
            "target_net": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg,
            "rng": capture_rng(device),
            "epsilon": run.epsilon,
            "step": source_step + run.step,
            "source_step": source_step,
            "trained_decisions": run.step,
            "warmup_trace_sha256": run.trace.hexdigest(),
        },
        temporary,
    )
    publish(temporary, output_dir / "model.pt")


def run_evaluation(args, absolute_step, device, policy, cfg):
    """Evaluate checkpoint on unmodified Breakout seeds without disturbing training RNG."""
    if __package__:
        from .evaluate import evaluate
    else:
        from evaluate import evaluate

    checkpoint = args.output / f"model-{absolute_step:09d}.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"policy_net": policy.state_dict(), "config": cfg, "step": absolute_step}, temporary)
    publish(temporary, checkpoint)
    if args.export_only:
        return
    training_rng = capture_rng(device)
    try:
        report = evaluate(
            checkpoint,
            args.output / f"eval-{absolute_step:09d}.json",
            args.eval_episodes,
            args.eval_seed,
            args.device,
        )
    finally:
        restore_rng(training_rng, device)

    metrics = args.output / "comparison.csv"
    row = {"step": absolute_step, **report["summary"]}
    with metrics.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def run_training_loop(
    args,
    cfg,
    env,
    policy,
    target,
    optimizer,
    initial_state,
    source_step,
    initial_epsilon,
    local_epsilon_schedule,
    device,
):
    """Execute Step A / SnapshotDDQN loop (n-step, PER, Munchausen DDQN, multi-mode curriculum)."""
    per_alpha = cfg["per_alpha"] if cfg["per"] else 0.0
    replay = FrameReplayBuffer(cfg["buffer_capacity"], per_alpha=per_alpha, per_eps=cfg["per_eps"])
    nstep = NStepAccumulator(n_step=cfg["n_step"], gamma=cfg["gamma"])
    run = RunState(epsilon=initial_epsilon, per_beta=compute_per_beta(cfg, 0, args.decisions))
    state = initial_state
    episode_from_normal = True
    opts = feature_flags(cfg)
    serve = Serve()

    write_progress(args.output, run, args, cfg, replay, env, source_step)
    try:
        for step in range(1, args.decisions + 1):
            action = 1 if serve.pending else select_action(policy, state, run.epsilon, env, device)
            next_state, _, terminated, truncated, info = env.step(action)
            retries, timeouts = serve.fire_retries, serve.serve_timeouts
            serve.update(env, info["life_lost"])
            run.fire_retries += serve.fire_retries - retries
            run.serve_timeouts += serve.serve_timeouts - timeouts
            next_state = motion_observation(env, next_state, **opts)

            raw_reward = float(info["raw_reward"])
            aux_reward = float(info["aux_reward"])
            prev_extinction = float(info.get("prev_wall_extinction", 0.0))
            if cfg["fade_bounce"]:
                aux_reward -= COMBO_BOUNCE_WEIGHT * prev_extinction * info["paddle_bounces"]
            run.aux_scale = compute_aux_scale(cfg, step)
            effective_aux = aux_reward * run.aux_scale

            run.episode_score += raw_reward
            run.episode_aux += effective_aux
            run.aux_total += effective_aux

            if step <= cfg["min_replay_size"]:
                run.trace.update(state[0].tobytes())
                run.trace.update(state[1].tobytes())
                run.trace.update(bytes([action]))
                run.trace.update(repr(raw_reward).encode())

            learning_reward = shape_extinction_reward(
                raw_reward,
                effective_aux,
                prev_extinction,
                enabled=cfg["value_scale"],
                extinction_reward_scale=cfg["extinction_reward_scale"],
            )
            learning_terminal = bool(terminated or (cfg["terminal_on_life_loss"] and info["life_lost"]))
            episode_done = bool(terminated or truncated)
            for completed in nstep.add(
                state,
                action,
                learning_reward,
                next_state,
                learning_terminal,
                prev_extinction,
                episode_done=episode_done,
            ):
                replay.append(completed)

            run.step = step
            state = next_state

            if episode_done:
                nstep.reset()
                run.last_score = run.episode_score
                run.last_aux = run.episode_aux
                run.last_peak_raw_score = float(info.get("raw_score", run.episode_score))
                if episode_from_normal:
                    run.last_full_episode_score = run.episode_score
                run.episode_score = 0.0
                run.episode_aux = 0.0

                state, reset_info = env.reset(allow_snapshot=True, rng=random)
                state = motion_observation(env, state, **opts)
                episode_from_normal = reset_info.get("reset_source", "normal") == "normal"
                serve = Serve(pending=episode_from_normal)

            absolute = source_step + step
            eps_progress = step if local_epsilon_schedule else absolute
            run.epsilon = compute_epsilon(cfg, eps_progress)
            run.per_beta = compute_per_beta(cfg, step, args.decisions)

            if len(replay) >= cfg["min_replay_size"] and absolute % cfg["train_freq"] == 0:
                run.loss_value, run.grad_norm, run.q_std, states_t = train_step(
                    policy, target, optimizer, replay, cfg, device, per_beta=run.per_beta
                )
                run.updates += 1
                if cfg["target_tau"] > 0.0:
                    polyak_update(policy, target, cfg["target_tau"])
                if absolute % 1000 == 0:
                    run.feature_std, run.collapsed_checks = check_feature_collapse(
                        policy, states_t, run.collapsed_checks
                    )

            if cfg["target_tau"] <= 0.0 and absolute % cfg["target_update_freq"] == 0:
                target.load_state_dict(policy.state_dict())

            evaluation_due = args.eval_every and absolute % args.eval_every == 0
            if step % 250_000 == 0 or evaluation_due:
                save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)

            if evaluation_due:
                run.status = "evaluating"
                write_progress(args.output, run, args, cfg, replay, env, source_step)
                run_evaluation(args, absolute, device, policy, cfg)
                run.status = "running"
                write_progress(args.output, run, args, cfg, replay, env, source_step)

            if step % 1000 == 0:
                write_progress(args.output, run, args, cfg, replay, env, source_step)
                print(
                    f"snapshot-ddqn({cfg['reward']},n={cfg['n_step']})"
                    f" {step}/{args.decisions} "
                    f"loss={run.loss_value:.4f} raw={run.last_score:.1f} "
                    f"peak={run.last_peak_raw_score:.1f} eps={run.epsilon:.4f} "
                    f"pools=W:{len(env.wall_pool)}/V:{len(env.velocity_pool)}"
                    f"/late:{len(env.late_pool)}/second:{len(env.second_pool)}",
                    flush=True,
                )
                if shutil.disk_usage(args.output).free < 256 * 1024**2:
                    run.status = "stopped"
                    run.error = "Free disk space below 256 MiB"
                    print(run.error, file=sys.stderr, flush=True)
                    return

        run.status = "completed"
    except BaseException as exc:
        run.status, run.error = "failed", repr(exc)
        raise
    finally:
        save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)
        write_progress(args.output, run, args, cfg, replay, env, source_step)
        env.close()


def main(argv=None):
    """CLI entry point for SnapshotDDQN + Step A pure-RL training."""
    parser, args = parse_args(argv)
    start = torch.load(args.start, map_location="cpu", weights_only=False) if args.start else {}
    cfg = build_config(args, start, parser)

    cfg["architecture"] = "cnn-4conv-48-96-96-96-with-masks-and-motion"
    for name, enabled in model_flags(cfg).items():
        if enabled:
            cfg["architecture"] += "+" + name

    device = torch.device(args.device)
    source_step = int(start.get("step", start.get("source_step", 0)))
    # Use local fine-tune epsilon schedule when warm-starting from a policy export or overriding --epsilon-start
    local_epsilon_schedule = bool(
        args.epsilon_start is not None or args.preset == "step-a" or (start and "optimizer" not in start)
    )
    if "epsilon" in start and args.epsilon_start is None and args.preset is None:
        initial_epsilon = float(start["epsilon"])
    else:
        initial_epsilon = compute_epsilon(cfg, 0 if local_epsilon_schedule else source_step)

    root = Path(__file__).resolve().parents[2]
    sources = sorted((root / "experiments").rglob("*.py"))
    manifest = dict(
        preset=args.preset,
        config=cfg,
        device=str(device),
        output=str(args.output.resolve()),
        start=str(args.start.resolve()) if args.start else None,
        start_sha256=hashlib.sha256(args.start.read_bytes()).hexdigest() if args.start else None,
        source_step=source_step,
        additional_decisions=args.decisions,
        initial_epsilon=initial_epsilon,
        local_epsilon_schedule=local_epsilon_schedule,
        resume_adam_and_target="optimizer" in start,
        initial_replay_size=0,
        prefill_games=args.prefill_games,
        prefill_seed=args.prefill_seed,
        eval_every=args.eval_every,
        eval_seed=args.eval_seed,
        eval_episodes=args.eval_episodes,
        export_only=args.export_only,
        source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a short test.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose another --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    write_json(args.output / "model.config.json", cfg)
    try:
        env, policy, target, optimizer, state = setup_training(args, cfg, start, device)
    except BaseException as exc:
        write_json(
            args.output / "model.progress.json",
            {
                "status": "failed",
                "phase": "setup",
                "error": repr(exc),
                "decisions": 0,
                "absolute_step": source_step,
            },
        )
        raise
    run_training_loop(
        args,
        cfg,
        env,
        policy,
        target,
        optimizer,
        state,
        source_step,
        initial_epsilon,
        local_epsilon_schedule,
        device,
    )


if __name__ == "__main__":
    main()
