"""Evaluate one policy in unmodified Breakout on a shared set of game seeds."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

if __package__:
    from .model import Network, configure
    from .motion import motion_observation
    from .rewards import make_env
else:
    from model import Network, configure
    from motion import motion_observation
    from rewards import make_env


class Serve:
    """Only force FIRE at the start of a life, never when the ball disappears above the wall."""
    MAX_ATTEMPTS = 8

    def __init__(self, pending=True):
        self.pending = pending
        self.attempts = self.forced_fire = self.fire_retries = 0
        self.serve_timeouts = self.early_deaths = 0
        self.age = None

    def update(self, env, lost_life):
        if self.age is not None:
            self.age += 1
        if self.pending:
            self.forced_fire += 1
            self.fire_retries += int(self.attempts > 0)
            self.attempts += 1
            if env.get_wrapper_attr("signals").history:
                self.pending, self.age = False, 0
            elif self.attempts >= self.MAX_ATTEMPTS:
                self.pending = False
                self.serve_timeouts += 1
        if lost_life:
            if self.age is not None and self.age <= 35:
                self.early_deaths += 1
            self.pending, self.attempts, self.age = True, 0, None


THRESHOLDS = (400, 420, 432)


def summarize(records):
    scores = [row["reward"] for row in records]
    summary = dict(episodes=len(scores), mean_reward=statistics.mean(scores),
                   median_reward=statistics.median(scores), max_reward=max(scores),
                   std_reward=statistics.pstdev(scores),
                   wins_864=sum(score >= 864 for score in scores),
                   hit_step_limit=sum(row["capped"] for row in records))
    for threshold in THRESHOLDS:
        lives = [r["lives_at_" + str(threshold)] for r in records if r["reward"] >= threshold]
        summary[f"reached_{threshold}"] = len(lives)
        summary[f"mean_lives_at_{threshold}"] = statistics.mean(lives) if lives else None
    cleared = [row for row in records if row["reward"] >= 432]
    summary["fraction_400_to_432"] = len(cleared) / summary["reached_400"] if summary["reached_400"] else None
    summary["median_steps_400_to_432"] = (
        statistics.median(row["step_at_432"] - row["step_at_400"] for row in cleared) if cleared else None
    )
    summary["reached_432_with_2_lives"] = sum(row["lives_at_432"] >= 2 for row in cleared)
    summary["mean_second_wall_points"] = (
        statistics.mean(row["second_wall_points"] for row in cleared) if cleared else None
    )
    for key in ("forced_fire", "fire_retries", "serve_timeouts", "early_deaths"):
        summary[key] = sum(row[key] for row in records)
    return summary


@torch.inference_mode()
def evaluate(model_path, output, episodes=100, seed=1847319063, device="cuda", max_steps=27000):
    if episodes <= 0 or max_steps <= 0 or not 0 <= seed < 2**32:
        raise ValueError("episodes/max_steps must be positive and seed must fit uint32")
    configure(device)
    saved = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {})
    features = {key: cfg.get(key, False) for key in ("brick_map", "extra_physics")}
    dueling = bool(cfg.get("dueling", "value.weight" in saved.get("policy_net", {})))
    model = Network(**features, dueling=dueling).to(device)
    model.load_state_dict(saved["policy_net"])
    model.eval()
    settings = dict(mode=cfg.get("mode", 0), difficulty=cfg.get("difficulty", 0),
                    frame_skip=cfg.get("frame_skip", 4), sticky=cfg.get("sticky_action_probability", 0.25),
                    gamma=cfg.get("gamma", 0.995))
    env = make_env("raw", **settings)
    records = []
    started = time.perf_counter()
    try:
        for episode in range(episodes):
            game_seed = (seed + episode) % 2**32
            env.action_space.seed(game_seed)
            state, info = env.reset(seed=game_seed)
            previous_lives, serve, score = info["lives"], Serve(), 0.0
            marks = {f"{key}_at_{t}": None for t in THRESHOLDS for key in ("lives", "step")}
            actions = bytearray()
            for step in range(1, max_steps + 1):
                if serve.pending:
                    action = 1
                else:
                    images, motion = (torch.from_numpy(value).unsqueeze(0).to(device)
                                      for value in motion_observation(env, state, **features))
                    action = int(model(images, motion).argmax(1).item())
                actions.append(action)
                state, reward, terminated, truncated, info = env.step(action)
                score += float(reward)
                serve.update(env, info["lives"] < previous_lives)
                previous_lives = info["lives"]
                if reward > 0:
                    for t in THRESHOLDS:
                        if score >= t and marks[f"step_at_{t}"] is None:
                            marks[f"lives_at_{t}"] = int(previous_lives)
                            marks[f"step_at_{t}"] = step
                if terminated or truncated:
                    break
            records.append({"seed": game_seed, "reward": score, "steps": step,
                            "capped": bool(truncated or not terminated), **marks,
                            "second_wall_points": max(0.0, score - 432),
                            "forced_fire": serve.forced_fire, "fire_retries": serve.fire_retries,
                            "serve_timeouts": serve.serve_timeouts, "early_deaths": serve.early_deaths})
            if score >= 864:
                records[-1]["actions"] = list(actions)
    finally:
        env.close()
    with Path(model_path).open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "checkpoint_sha256": checkpoint_sha256, "training_step": saved.get("step"),
        "evaluation_seed": seed, "max_steps": max_steps,
        "protocol": {**settings, **features, "reward": "raw", "greedy": True,
                     "fire_protocol": "rgb_retry", "max_fire_attempts": Serve.MAX_ATTEMPTS},
        "episode_seeds": [record["seed"] for record in records], "episodes": records,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "summary": summarize(records),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1847319063)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=27000)
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0 or not 0 <= args.seed < 2**32:
        parser.error("episodes/max-steps must be positive and seed must fit uint32")
    print(json.dumps(evaluate(args.model, args.output, args.episodes, args.seed,
                             args.device, args.max_steps)["summary"]))


if __name__ == "__main__":
    main()
