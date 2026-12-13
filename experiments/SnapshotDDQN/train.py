"""Double DQN training with toggleable Wall Snapshot Pool, Velocity Snapshot Pool, and Value Scale Shift."""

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

try:
    from experiments.ConceptCheck.model import Network, configure
    from experiments.ConceptCheck.rewards import REWARD_VARIANTS, make_env
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.ConceptCheck.model import Network, configure
    from experiments.ConceptCheck.rewards import REWARD_VARIANTS, make_env

if __package__:
    from .snapshots import SnapshotEnvWrapper
    from .value_scale import compute_targets, extinction_loss_weights, shape_extinction_reward
else:
    from snapshots import SnapshotEnvWrapper
    from value_scale import compute_targets, extinction_loss_weights, shape_extinction_reward


DEFAULT_CONFIG = {
    "lr": 5e-5,
    "gamma": 0.995,
    "buffer_capacity": 500_000,
    "train_freq": 2,
    "batch_size": 32,
    "min_replay_size": 20_000,
    "target_update_freq": 10_000,
    "algorithm": "double-dqn",
    "mode": 0,
    "difficulty": 0,
    "frame_skip": 4,
    "sticky_action_probability": 0.25,
    "epsilon_start": 1.0,
    "epsilon_end": 0.1,
    "epsilon_decay_steps": 1_000_000,
    "wall_pool": True,
    "wall_pool_prob": 0.30,
    "velocity_pool": True,
    "velocity_pool_prob": 0.30,
    "pool_bucket_capacity": 32,
    "snapshot_cooldown": 25,
    "value_scale": True,
    "value_scale_eps": 0.01,
    "extinction_reward_scale": 1.0,
    "extinction_loss_scale": 1.0,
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
    loss_value: float = 0.0
    grad_norm: float = 0.0
    q_std: float = 0.0
    feature_std: float | None = None
    collapsed_checks: int = 0
    epsilon: float = 1.0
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


def write_json(path, value):
    """Atomically write JSON file via a `.tmp` sibling."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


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
    """Choose an epsilon-greedy action for a single 4x84x84 observation."""
    if random.random() < epsilon:
        return env.action_space.sample()
    with torch.no_grad():
        obs = torch.from_numpy(state).unsqueeze(0).to(device)
        return int(policy(obs).argmax(1))


def compute_epsilon(cfg, absolute_step):
    """Linearly decay epsilon from `epsilon_start` to `epsilon_end`."""
    span = cfg["epsilon_start"] - cfg["epsilon_end"]
    decayed = cfg["epsilon_start"] - span * absolute_step / cfg["epsilon_decay_steps"]
    return max(cfg["epsilon_end"], decayed)


def check_feature_collapse(policy, states, collapsed_checks):
    """Measure conv feature std and raise if features stay collapsed for 3 consecutive checks."""
    with torch.no_grad():
        feature_std = float(policy.conv(states.float() / 255.0).std(dim=0).mean())
    collapsed_checks = collapsed_checks + 1 if feature_std < 1e-10 else 0
    if collapsed_checks >= 3:
        raise RuntimeError("Image features collapsed")
    return feature_std, collapsed_checks


def train_step(policy, target, optimizer, replay, cfg, device):
    """Run one DDQN / DQN gradient step with optional wall-extinction value scaling."""
    batch = random.sample(replay, cfg["batch_size"])
    states, actions, rewards, next_states, terminal, extinctions = zip(*batch)

    states_t = torch.as_tensor(np.stack(states), device=device)
    next_states_t = torch.as_tensor(np.stack(next_states), device=device)
    actions_t = torch.tensor(actions, device=device).unsqueeze(1)
    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    terminal_t = torch.tensor(terminal, dtype=torch.bool, device=device).unsqueeze(1)
    extinctions_t = torch.tensor(extinctions, dtype=torch.float32, device=device).unsqueeze(1)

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
    )
    elementwise = nn.functional.smooth_l1_loss(predicted, expected, reduction="none")
    weights = extinction_loss_weights(
        extinctions_t,
        enabled=cfg["value_scale"],
        extinction_loss_scale=cfg["extinction_loss_scale"],
    )
    loss = (weights * elementwise).mean()

    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), 10.0))
    if not torch.isfinite(loss) or not math.isfinite(grad_norm):
        raise FloatingPointError("Non-finite update")
    optimizer.step()
    return float(loss.detach()), grad_norm, float(q_values.detach().std()), states_t


def parse_args(argv=None):
    """Parse CLI arguments for SnapshotDDQN training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, help="Trusted DDQN weights/Adam checkpoint; starts fresh replay/pools")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=10_000_000)
    parser.add_argument("--reward", choices=REWARD_VARIANTS, default="raw")
    parser.add_argument("--algorithm", choices=["dqn", "double-dqn"], default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=1_000_000, help="Decision interval; 0 disables evaluation")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1847319063)

    # Independent on/off toggles for the 3 mechanisms
    parser.add_argument(
        "--wall-pool",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Wall Snapshot Pool resets (--wall-pool / --no-wall-pool)",
    )
    parser.add_argument(
        "--velocity-pool",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Velocity Snapshot Pool resets (--velocity-pool / --no-velocity-pool)",
    )
    parser.add_argument(
        "--value-scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Value Scale Shift across wall extinction (--value-scale / --no-value-scale)",
    )

    for name, kind in (
        ("lr", float),
        ("gamma", float),
        ("buffer-capacity", int),
        ("train-freq", int),
        ("batch-size", int),
        ("min-replay-size", int),
        ("target-update-freq", int),
        ("mode", int),
        ("difficulty", int),
        ("frame-skip", int),
        ("sticky-action-probability", float),
        ("epsilon-start", float),
        ("epsilon-end", float),
        ("epsilon-decay-steps", int),
        ("wall-pool-prob", float),
        ("velocity-pool-prob", float),
        ("pool-bucket-capacity", int),
        ("snapshot-cooldown", int),
        ("value-scale-eps", float),
        ("extinction-reward-scale", float),
        ("extinction-loss-scale", float),
    ):
        parser.add_argument("--" + name, type=kind, default=None)
    return parser, parser.parse_args(argv)


def build_config(args, start, parser):
    """Merge defaults, checkpoint config, and CLI overrides, then validate."""
    previous = start.get("config", {})
    cfg = {}
    for name, default in DEFAULT_CONFIG.items():
        value = getattr(args, name, None)
        cfg[name] = value if value is not None else previous.get(name, default)
    cfg["reward"] = args.reward
    cfg["seed"] = args.seed if args.seed is not None else previous.get("seed", secrets.randbits(32))

    active_pool_prob = (cfg["wall_pool_prob"] if cfg["wall_pool"] else 0.0) + (
        cfg["velocity_pool_prob"] if cfg["velocity_pool"] else 0.0
    )
    invalid = (
        args.decisions <= 0
        or args.eval_every < 0
        or args.eval_episodes <= 0
        or not 0 <= args.eval_seed < 2**32
        or not 1 <= cfg["batch_size"] <= cfg["min_replay_size"] <= cfg["buffer_capacity"]
        or cfg["train_freq"] <= 0
        or not math.isfinite(cfg["lr"])
        or cfg["lr"] <= 0
        or cfg["target_update_freq"] <= 0
        or cfg["frame_skip"] <= 0
        or not 0 <= cfg["sticky_action_probability"] <= 1
        or not 0 <= cfg["epsilon_end"] <= cfg["epsilon_start"] <= 1
        or cfg["epsilon_decay_steps"] <= 0
        or not 0 <= cfg["gamma"] <= 1
        or not 0 <= cfg["seed"] < 2**32
        or not 0.0 <= cfg["wall_pool_prob"] <= 1.0
        or not 0.0 <= cfg["velocity_pool_prob"] <= 1.0
        or active_pool_prob > 1.0 + 1e-9
        or cfg["pool_bucket_capacity"] <= 0
        or cfg["snapshot_cooldown"] <= 0
        or cfg["value_scale_eps"] < 0.0
        or cfg["extinction_reward_scale"] < 0.0
        or cfg["extinction_loss_scale"] < 0.0
    )
    if invalid:
        parser.error("Invalid decision budget, replay, snapshot pool, value scale, learning rate, gamma, or seed")
    return cfg


def make_snapshot_env(cfg):
    """Construct Breakout environment wrapped with Wall & Velocity Snapshot Pools."""
    base_env = make_env(
        cfg["reward"],
        cfg["mode"],
        cfg["difficulty"],
        cfg["frame_skip"],
        cfg["sticky_action_probability"],
        cfg["gamma"],
    )
    return SnapshotEnvWrapper(
        base_env,
        enable_wall_pool=cfg["wall_pool"],
        enable_velocity_pool=cfg["velocity_pool"],
        wall_pool_prob=cfg["wall_pool_prob"],
        velocity_pool_prob=cfg["velocity_pool_prob"],
        bucket_capacity=cfg["pool_bucket_capacity"],
        capture_cooldown=cfg["snapshot_cooldown"],
    )


def setup_training(args, cfg, start, device):
    """Initialize RNGs, snapshot environment, DDQN networks, optimizer, and state hashes."""
    configure(device)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env = make_snapshot_env(cfg)
    state, _ = env.reset(seed=cfg["seed"], allow_snapshot=False)
    state = np.array(state)
    env.action_space.seed(cfg["seed"])

    policy, target = Network().to(device), Network().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    if start:
        policy.load_state_dict(start["policy_net"])
        target.load_state_dict(start["target_net"])
        optimizer.load_state_dict(start["optimizer"])
        if "rng" in start:
            restore_rng(start["rng"], device)
    else:
        target.load_state_dict(policy.state_dict())
    for group in optimizer.param_groups:
        group["lr"] = cfg["lr"]
    target.eval().requires_grad_(False)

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
            "wall_pool_enabled": cfg["wall_pool"],
            "wall_pool_size": len(env.wall_pool),
            "wall_pool_buckets": env.wall_pool.bucket_counts(),
            "velocity_pool_enabled": cfg["velocity_pool"],
            "velocity_pool_size": len(env.velocity_pool),
            "velocity_pool_buckets": env.velocity_pool.bucket_counts(),
            "value_scale_enabled": cfg["value_scale"],
            "resets": {
                "normal": env.normal_resets,
                "wall_pool": env.wall_pool_resets,
                "velocity_pool": env.velocity_pool_resets,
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
    temporary.replace(output_dir / "model.pt")


def run_evaluation(args, absolute_step, device):
    """Evaluate checkpoint on unmodified Breakout seeds without disturbing training RNG."""
    if __package__:
        from .evaluate import evaluate
    else:
        from evaluate import evaluate

    checkpoint = args.output / f"model-{absolute_step:09d}.pt"
    shutil.copyfile(args.output / "model.pt", checkpoint)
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
    args, cfg, env, policy, target, optimizer, initial_state, source_step, initial_epsilon, device
):
    """Execute Double DQN decision, snapshot-pool curriculum, value-scaled TD update, and eval loop."""
    replay = []
    position = 0
    run = RunState(epsilon=initial_epsilon)
    state = initial_state
    episode_from_normal = True

    write_progress(args.output, run, args, cfg, replay, env, source_step)
    try:
        for step in range(1, args.decisions + 1):
            run.step = step
            action = select_action(policy, state, run.epsilon, env, device)
            next_state, _, terminated, truncated, info = env.step(action)
            next_state = np.array(next_state)

            raw_reward = float(info["raw_reward"])
            aux_reward = float(info["aux_reward"])
            prev_extinction = float(info.get("prev_wall_extinction", 0.0))
            run.episode_score += raw_reward
            run.episode_aux += aux_reward
            run.aux_total += aux_reward

            if step <= cfg["min_replay_size"]:
                run.trace.update(state.tobytes())
                run.trace.update(bytes([action]))
                run.trace.update(repr(raw_reward).encode())

            learning_reward = shape_extinction_reward(
                raw_reward,
                aux_reward,
                prev_extinction,
                enabled=cfg["value_scale"],
                extinction_reward_scale=cfg["extinction_reward_scale"],
            )
            transition = (
                state,
                action,
                learning_reward,
                next_state,
                bool(info["learning_terminal"]),
                prev_extinction,
            )
            if len(replay) < cfg["buffer_capacity"]:
                replay.append(transition)
            else:
                replay[position] = transition
            position = (position + 1) % cfg["buffer_capacity"]
            state = next_state

            if terminated or truncated:
                run.last_score = run.episode_score
                run.last_aux = run.episode_aux
                run.last_peak_raw_score = float(info.get("raw_score", run.episode_score))
                if episode_from_normal:
                    run.last_full_episode_score = run.episode_score
                run.episode_score = 0.0
                run.episode_aux = 0.0

                state, reset_info = env.reset(allow_snapshot=True, rng=random)
                state = np.array(state)
                episode_from_normal = reset_info.get("reset_source", "normal") == "normal"

            absolute = source_step + step
            run.epsilon = compute_epsilon(cfg, absolute)

            if len(replay) >= cfg["min_replay_size"] and absolute % cfg["train_freq"] == 0:
                run.loss_value, run.grad_norm, run.q_std, states_t = train_step(
                    policy, target, optimizer, replay, cfg, device
                )
                run.updates += 1
                if step % 1000 == 0:
                    run.feature_std, run.collapsed_checks = check_feature_collapse(
                        policy, states_t, run.collapsed_checks
                    )

            if absolute % cfg["target_update_freq"] == 0:
                target.load_state_dict(policy.state_dict())

            if step % 250_000 == 0:
                save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)

            if args.eval_every and step % args.eval_every == 0:
                save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)
                run.status = "evaluating"
                write_progress(args.output, run, args, cfg, replay, env, source_step)
                run_evaluation(args, absolute, device)
                run.status = "running"
                write_progress(args.output, run, args, cfg, replay, env, source_step)

            if step % 1000 == 0:
                write_progress(args.output, run, args, cfg, replay, env, source_step)
                print(
                    f"snapshot-ddqn({args.reward}) {step}/{args.decisions} "
                    f"loss={run.loss_value:.4f} raw={run.last_score:.1f} "
                    f"peak={run.last_peak_raw_score:.1f} "
                    f"pools=W:{len(env.wall_pool)}/V:{len(env.velocity_pool)}",
                    flush=True,
                )

        run.status = "completed"
    except BaseException as exc:
        run.status, run.error = "failed", repr(exc)
        raise
    finally:
        save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)
        write_progress(args.output, run, args, cfg, replay, env, source_step)
        env.close()


def main(argv=None):
    """CLI entry point for SnapshotDDQN training."""
    parser, args = parse_args(argv)
    start = torch.load(args.start, map_location="cpu", weights_only=False) if args.start else {}
    cfg = build_config(args, start, parser)

    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "model.progress.json").exists():
        parser.error("Output directory already contains a run")

    device = torch.device(args.device)
    source_step = int(start.get("step", start.get("source_step", 0)))
    initial_epsilon = float(
        args.epsilon_start if args.epsilon_start is not None else start.get("epsilon", cfg["epsilon_start"])
    )
    env, policy, target, optimizer, state = setup_training(args, cfg, start, device)
    run_training_loop(args, cfg, env, policy, target, optimizer, state, source_step, initial_epsilon, device)


if __name__ == "__main__":
    main()
