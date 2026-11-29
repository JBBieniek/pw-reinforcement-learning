"""Rainbow-Lite training: Double DQN + Dueling + N-step + PER + Reward Clipping."""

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
import time
import numpy as np
import torch
from torch import nn

if __package__:
    from .model import DuelingNetwork, configure
    from .replay import NStepBuffer, PrioritizedReplayBuffer
    from .rewards import make_env
else:
    from model import DuelingNetwork, configure
    from replay import NStepBuffer, PrioritizedReplayBuffer
    from rewards import make_env


DEFAULT_CONFIG = {
    "lr": 5e-5,
    "gamma": 0.99,
    "buffer_capacity": 300_000,
    "train_freq": 4,
    "batch_size": 32,
    "min_replay_size": 20_000,
    "target_update_freq": 10_000,
    "n_step": 3,
    "per_alpha": 0.5,
    "per_beta_start": 0.4,
    "per_beta_end": 1.0,
    "per_eps": 1e-6,
    "clip_reward": True,
    "mode": 0,
    "difficulty": 0,
    "frame_skip": 4,
    "sticky_action_probability": 0.25,
    "epsilon_start": 1.0,
    "epsilon_end": 0.1,
    "epsilon_decay_steps": 1_000_000,
}


@dataclass
class RunState:
    """Mutable metrics and counters tracked across the training loop."""

    began: float = field(default_factory=time.perf_counter)
    status: str = "running"
    error: str | None = None
    step: int = 0
    updates: int = 0
    episode_score: float = 0.0
    last_score: float = 0.0
    aux_total: float = 0.0
    episode_aux: float = 0.0
    last_aux: float = 0.0
    loss_value: float = 0.0
    grad_norm: float = 0.0
    q_std: float = 0.0
    feature_std: float | None = None
    collapsed_checks: int = 0
    epsilon: float = 1.0
    beta: float = 0.4
    trace: object = field(default_factory=hashlib.sha256)


@torch.no_grad()
def compute_targets(policy, target, next_states, rewards, terminal, discounts):
    """Compute Double DQN n-step Bellman target Q-values."""
    best_actions = policy(next_states).argmax(1, keepdim=True)
    next_q = target(next_states).gather(1, best_actions)
    return rewards + discounts * (~terminal).float() * next_q


def sample_batch(replay, batch_size, beta, device):
    """Sample a prioritized batch from replay and move tensors to `device`."""
    indices, batch, weights = replay.sample(batch_size, beta=beta)
    states, actions, rewards, next_states, terminal, discounts = zip(*batch)
    return indices, (
        torch.as_tensor(np.stack(states), device=device),
        torch.tensor(actions, device=device).unsqueeze(1),
        torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
        torch.as_tensor(np.stack(next_states), device=device),
        torch.tensor(terminal, dtype=torch.bool, device=device).unsqueeze(1),
        torch.tensor(discounts, dtype=torch.float32, device=device).unsqueeze(1),
        torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(1),
    )


def compute_loss(policy, target, batch):
    """Compute IS-weighted Smooth L1 loss and return `(loss, td_errors, q_values)`."""
    states, actions, rewards, next_states, terminal, discounts, weights = batch
    q_values = policy(states)
    predicted = q_values.gather(1, actions)
    expected = compute_targets(policy, target, next_states, rewards, terminal, discounts)
    td_errors = (expected - predicted).detach().squeeze(1).cpu().numpy()
    elementwise = nn.functional.smooth_l1_loss(predicted, expected, reduction="none")
    loss = (weights * elementwise).mean()
    return loss, td_errors, q_values


def train_step(policy, target, optimizer, replay, cfg, beta, device):
    """One gradient update on a prioritized n-step batch."""
    indices, batch = sample_batch(replay, cfg["batch_size"], beta, device)
    states = batch[0]
    loss, td_errors, q_values = compute_loss(policy, target, batch)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), 10.0))
    if not torch.isfinite(loss) or not math.isfinite(grad_norm):
        raise FloatingPointError("Non-finite update")
    optimizer.step()
    replay.update_priorities(indices, td_errors)
    return float(loss.detach()), grad_norm, float(q_values.detach().std()), states


def select_action(policy, state, epsilon, env, device):
    """Choose an epsilon-greedy action for a single observation."""
    if random.random() < epsilon:
        return env.action_space.sample()
    with torch.no_grad():
        obs = torch.from_numpy(state).unsqueeze(0).to(device)
        return int(policy(obs).argmax(1))


def compute_epsilon(cfg, absolute_step):
    """Linearly decay epsilon from start to end over `epsilon_decay_steps`."""
    span = cfg["epsilon_start"] - cfg["epsilon_end"]
    decayed = cfg["epsilon_start"] - span * absolute_step / cfg["epsilon_decay_steps"]
    return max(cfg["epsilon_end"], decayed)


def compute_beta(cfg, step, total_steps):
    """Linearly anneal PER importance-sampling beta from start to end."""
    fraction = min(1.0, step / max(1, total_steps))
    return cfg["per_beta_start"] + fraction * (cfg["per_beta_end"] - cfg["per_beta_start"])


def check_feature_collapse(policy, states, collapsed_checks):
    """Measure conv feature std and raise if features stay collapsed for 3 checks."""
    with torch.no_grad():
        feature_std = float(policy.conv(states.float() / 255.0).std(dim=0).mean())
    collapsed_checks = collapsed_checks + 1 if feature_std < 1e-10 else 0
    if collapsed_checks >= 3:
        raise RuntimeError("Image features collapsed")
    return feature_std, collapsed_checks


def digest(value):
    """Compute a deterministic SHA-256 hex digest of tensors, arrays, and nested containers."""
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
    """Atomically write JSON to `path` via a `.tmp` sibling file."""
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


def parse_args(argv=None):
    """Parse CLI arguments for Rainbow-Lite training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, help="Trusted Rainbow-Lite weights/Adam checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=10_000_000)
    parser.add_argument(
        "--reward",
        choices=["raw", "small-bounce", "landing", "combined"],
        default="raw",
    )
    parser.add_argument("--no-clip-reward", action="store_true", help="Disable clipping raw_reward to [-1, 1]")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=1_000_000, help="Decision interval; 0 disables evaluation")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1847319063)
    for name, kind in (
        ("lr", float),
        ("gamma", float),
        ("buffer-capacity", int),
        ("train-freq", int),
        ("batch-size", int),
        ("min-replay-size", int),
        ("target-update-freq", int),
        ("n-step", int),
        ("per-alpha", float),
        ("per-beta-start", float),
        ("per-beta-end", float),
        ("mode", int),
        ("difficulty", int),
        ("frame-skip", int),
        ("sticky-action-probability", float),
    ):
        parser.add_argument("--" + name, type=kind, default=None)
    return parser, parser.parse_args(argv)


def build_config(args, start, parser):
    """Merge defaults, checkpoint config, and CLI overrides, then validate."""
    previous = start.get("config", {})
    cfg = {}
    for name, default in DEFAULT_CONFIG.items():
        if name == "clip_reward":
            continue
        value = getattr(args, name, None)
        cfg[name] = value if value is not None else previous.get(name, default)
    cfg["clip_reward"] = not args.no_clip_reward if args.no_clip_reward else previous.get("clip_reward", True)
    cfg["reward"] = args.reward
    cfg["seed"] = args.seed if args.seed is not None else previous.get("seed", secrets.randbits(32))

    invalid = (
        args.decisions <= 0
        or args.eval_every < 0
        or args.eval_episodes <= 0
        or not 0 <= args.eval_seed < 2**32
        or not 1 <= cfg["batch_size"] <= cfg["min_replay_size"] <= cfg["buffer_capacity"]
        or cfg["train_freq"] <= 0
        or cfg["n_step"] <= 0
        or cfg["lr"] <= 0
        or not math.isfinite(cfg["lr"])
        or cfg["target_update_freq"] <= 0
        or cfg["frame_skip"] <= 0
        or not 0 <= cfg["sticky_action_probability"] <= 1
        or not 0 <= cfg["gamma"] <= 1
        or not 0 <= cfg["per_alpha"] <= 1
        or not 0 <= cfg["per_beta_start"] <= cfg["per_beta_end"] <= 1
        or not 0 <= cfg["seed"] < 2**32
    )
    if invalid:
        parser.error("Invalid decision budget, replay, PER, n-step, learning rate, gamma, or seed")
    return cfg


def setup_training(args, cfg, start, device):
    """Initialize RNGs, environment, networks, optimizer, and initial state hashes."""
    configure(device)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env = make_env(
        args.reward,
        cfg["mode"],
        cfg["difficulty"],
        cfg["frame_skip"],
        cfg["sticky_action_probability"],
        cfg["gamma"],
    )
    state, _ = env.reset(seed=cfg["seed"])
    state = np.array(state)
    env.action_space.seed(cfg["seed"])

    policy, target = DuelingNetwork().to(device), DuelingNetwork().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    if start:
        policy.load_state_dict(start["policy_net"])
        target.load_state_dict(start["target_net"])
        optimizer.load_state_dict(start["optimizer"])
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


def write_progress(output_dir, run, args, cfg, replay, source_step):
    """Persist live training progress to `model.progress.json`."""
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
            "beta": run.beta,
            "loss": run.loss_value,
            "gradient_norm": run.grad_norm,
            "q_std": run.q_std,
            "feature_std": run.feature_std,
            "replay_size": len(replay),
            "gradient_updates": run.updates,
            "episode_score": run.last_score,
            "episode_aux_reward": run.last_aux,
            "cumulative_aux_reward": run.aux_total,
            "reward": args.reward,
            "clip_reward": cfg["clip_reward"],
            "n_step": cfg["n_step"],
            "seed": cfg["seed"],
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "error": run.error,
        },
    )


def save_checkpoint(output_dir, policy, target, optimizer, cfg, device, run, source_step):
    """Atomically save model weights, optimizer state, config, and RNG state."""
    temporary = output_dir / "model.pt.tmp"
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
    """Snapshot checkpoint, run evaluation without disturbing training RNG, and log CSV metrics."""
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
    """Execute the Rainbow-Lite decision, n-step PER, optimization, checkpoint, and eval loop."""
    replay = PrioritizedReplayBuffer(
        cfg["buffer_capacity"], alpha=cfg["per_alpha"], eps=cfg["per_eps"]
    )
    nstep = NStepBuffer(n_step=cfg["n_step"], gamma=cfg["gamma"])
    run = RunState(epsilon=initial_epsilon, beta=cfg["per_beta_start"])
    state = initial_state

    write_progress(args.output, run, args, cfg, replay, source_step)
    try:
        for step in range(1, args.decisions + 1):
            run.step = step
            action = select_action(policy, state, run.epsilon, env, device)
            next_state, _, terminated, truncated, info = env.step(action)
            next_state = np.array(next_state)

            raw_reward = float(info["raw_reward"])
            aux_reward = float(info["aux_reward"])
            run.episode_score += raw_reward
            run.episode_aux += aux_reward
            run.aux_total += aux_reward

            if step <= cfg["min_replay_size"]:
                run.trace.update(state.tobytes())
                run.trace.update(bytes([action]))
                run.trace.update(repr(raw_reward).encode())

            clipped_raw = float(np.clip(raw_reward, -1.0, 1.0)) if cfg["clip_reward"] else raw_reward
            learning_reward = clipped_raw + aux_reward
            done = bool(terminated or truncated)
            for transition in nstep.add(
                state, action, learning_reward, next_state, info["learning_terminal"], episode_done=done
            ):
                replay.add(transition)

            state = next_state
            if done:
                nstep.reset()
                state, _ = env.reset()
                state = np.array(state)
                run.last_score, run.last_aux = run.episode_score, run.episode_aux
                run.episode_score, run.episode_aux = 0.0, 0.0

            absolute = source_step + step
            run.epsilon = compute_epsilon(cfg, absolute)
            run.beta = compute_beta(cfg, step, args.decisions)

            if len(replay) >= cfg["min_replay_size"] and absolute % cfg["train_freq"] == 0:
                run.loss_value, run.grad_norm, run.q_std, states = train_step(
                    policy, target, optimizer, replay, cfg, run.beta, device
                )
                run.updates += 1
                if step % 1000 == 0:
                    run.feature_std, run.collapsed_checks = check_feature_collapse(
                        policy, states, run.collapsed_checks
                    )

            if absolute % cfg["target_update_freq"] == 0:
                target.load_state_dict(policy.state_dict())

            if step % 250_000 == 0:
                save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)

            if args.eval_every and step % args.eval_every == 0:
                save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)
                run.status = "evaluating"
                write_progress(args.output, run, args, cfg, replay, source_step)
                run_evaluation(args, absolute, device)
                run.status = "running"
                write_progress(args.output, run, args, cfg, replay, source_step)

            if step % 1000 == 0:
                write_progress(args.output, run, args, cfg, replay, source_step)
                print(
                    f"rainbow-lite({args.reward}) {step}/{args.decisions} "
                    f"loss={run.loss_value:.4f} raw={run.last_score}",
                    flush=True,
                )

        run.status = "completed"
    except BaseException as exc:
        run.status, run.error = "failed", repr(exc)
        raise
    finally:
        save_checkpoint(args.output, policy, target, optimizer, cfg, device, run, source_step)
        write_progress(args.output, run, args, cfg, replay, source_step)
        env.close()


def main(argv=None):
    """CLI entry point for Rainbow-Lite training."""
    parser, args = parse_args(argv)
    start = torch.load(args.start, map_location="cpu", weights_only=False) if args.start else {}
    cfg = build_config(args, start, parser)

    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "model.progress.json").exists():
        parser.error("Output directory already contains a run")

    device = torch.device(args.device)
    source_step = int(start.get("step", start.get("source_step", 0)))
    initial_epsilon = float(start.get("epsilon", cfg["epsilon_start"]))
    env, policy, target, optimizer, state = setup_training(args, cfg, start, device)
    run_training_loop(args, cfg, env, policy, target, optimizer, state, source_step, initial_epsilon, device)


if __name__ == "__main__":
    main()
