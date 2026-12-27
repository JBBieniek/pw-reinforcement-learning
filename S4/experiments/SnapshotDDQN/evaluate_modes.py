"""Evaluate a SnapshotDDQN / Step A policy across all 6 Breakout/Breakthru modes x 2 difficulties."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.ConceptCheck.evaluate import Serve
from experiments.ConceptCheck.model import Network, configure
from experiments.ConceptCheck.motion import motion_observation
from experiments.ConceptCheck.rewards import make_env


BENCHMARK_MODES = (
    (0, "Breakout (standard)"),
    (4, "Breakout (steerable ball)"),
    (12, "Breakout (invisible wall)"),
    (32, "Breakthru (standard)"),
    (36, "Breakthru (steerable ball)"),
    (44, "Breakthru (invisible wall)"),
)
BENCHMARK_DIFFICULTIES = (0, 1)


@torch.inference_mode()
def evaluate_all_modes(
    model_path,
    output=None,
    episodes=10,
    seed=1847319063,
    device="cuda",
    max_steps=27000,
    modes=BENCHMARK_MODES,
    difficulties=BENCHMARK_DIFFICULTIES,
):
    if episodes <= 0 or max_steps <= 0 or not 0 <= seed < 2**32:
        raise ValueError("episodes/max_steps must be positive and seed must fit uint32")
    configure(device)
    model_path = Path(model_path)
    saved = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {})
    features = {key: cfg.get(key, False) for key in ("brick_map", "extra_physics")}
    dueling = bool(cfg.get("dueling", "value.weight" in saved.get("policy_net", {})))
    model = Network(**features, dueling=dueling).to(device)
    model.load_state_dict(saved["policy_net"])
    model.eval()

    frame_skip = cfg.get("frame_skip", 4)
    sticky = cfg.get("sticky_action_probability", 0.25)
    gamma = cfg.get("gamma", 0.995)

    rows = []
    started = time.perf_counter()
    for mode, label in modes:
        for difficulty in difficulties:
            env = make_env(
                "raw",
                mode=mode,
                difficulty=difficulty,
                frame_skip=frame_skip,
                sticky=sticky,
                gamma=gamma,
            )
            scores = []
            try:
                for ep in range(episodes):
                    game_seed = (seed + ep) % 2**32
                    env.action_space.seed(game_seed)
                    state, info = env.reset(seed=game_seed)
                    previous_lives, serve, score = info["lives"], Serve(), 0.0
                    for _ in range(1, max_steps + 1):
                        if serve.pending:
                            action = 1
                        else:
                            images, motion = (
                                torch.from_numpy(value).unsqueeze(0).to(device)
                                for value in motion_observation(env, state, **features)
                            )
                            action = int(model(images, motion).argmax(1).item())
                        state, reward, terminated, truncated, info = env.step(action)
                        score += float(reward)
                        serve.update(env, info["lives"] < previous_lives)
                        previous_lives = info["lives"]
                        if terminated or truncated:
                            break
                    scores.append(score)
            finally:
                env.close()

            row = {
                "mode": mode,
                "label": label,
                "difficulty": difficulty,
                "episodes": len(scores),
                "mean_reward": statistics.mean(scores),
                "median_reward": statistics.median(scores),
                "min_reward": min(scores),
                "max_reward": max(scores),
                "std_reward": statistics.pstdev(scores),
                "scores": scores,
            }
            rows.append(row)
            print(
                f"Mode {mode:2d} diff={difficulty} ({label:27s}) | "
                f"mean={row['mean_reward']:6.2f} | med={row['median_reward']:5.1f} | "
                f"min={row['min_reward']:5.1f} | max={row['max_reward']:5.1f} | sd={row['std_reward']:5.1f}",
                flush=True,
            )

    overall_mean = statistics.mean(row["mean_reward"] for row in rows)
    with model_path.open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "checkpoint_sha256": checkpoint_sha256,
        "training_step": saved.get("step"),
        "evaluation_seed": seed,
        "episodes_per_mode": episodes,
        "overall_12_mode_mean": overall_mean,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "modes": rows,
    }
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(output)
    print(f"\nOverall 12-mode mean reward: {overall_mean:.2f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default=None, help="Optional JSON report output path")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1847319063)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, default=27000)
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0 or not 0 <= args.seed < 2**32:
        parser.error("episodes/max-steps must be positive and seed must fit uint32")
    evaluate_all_modes(
        args.model,
        output=args.output,
        episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
