"""Run a ConceptCheck checkpoint: 10 fast headless games for stats, then 1 visible game."""

import argparse
from pathlib import Path
import statistics
import sys
import time

import ale_py
import gymnasium as gym
import numpy as np
import torch

try:
    from experiments.ConceptCheck.model import Network, configure
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.ConceptCheck.model import Network, configure


def make_breakout_env(mode=0, difficulty=0, frame_skip=4, sticky=0.25, render_mode=None):
    gym.register_envs(ale_py)
    env = gym.make(
        "ALE/Breakout-v5",
        mode=mode,
        difficulty=difficulty,
        frameskip=1,
        repeat_action_probability=sticky,
        render_mode=render_mode,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        frame_skip=frame_skip,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    return gym.wrappers.FrameStackObservation(env, stack_size=4)


def play_episode(env, model, device, max_steps=27000, seed=None, fps=None):
    """Run one episode with greedy actions (and FIRE on serve/life-loss)."""
    if seed is not None:
        env.action_space.seed(seed)
    state, info = env.reset(seed=seed)
    previous_lives = info["lives"]
    fire = True
    score = 0.0
    steps = 0

    for step in range(1, max_steps + 1):
        with torch.inference_mode():
            obs = torch.from_numpy(np.asarray(state)).unsqueeze(0).to(device)
            action = 1 if fire else int(model(obs).argmax(1).item())
        state, reward, terminated, truncated, info = env.step(action)
        score += float(reward)
        steps = step
        fire = info["lives"] < previous_lives
        previous_lives = info["lives"]
        if fps:
            time.sleep(1.0 / fps)
        if terminated or truncated:
            break

    return score, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to ConceptCheck .pt checkpoint")
    parser.add_argument(
        "--mode",
        type=int,
        default=None,
        help="Breakout game mode (defaults to checkpoint mode; pass 0 for normal mode)",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Number of headless games to average")
    parser.add_argument("--no-watch", action="store_true", help="Skip rendering 1 visible game after stats")
    parser.add_argument("--seed", type=int, default=1847319063, help="Base seed for headless evaluation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, default=27000)
    parser.add_argument("--fps", type=float, default=30.0, help="Playback speed for the watched game")
    args = parser.parse_args()

    configure(args.device)
    saved = torch.load(args.model, map_location="cpu", weights_only=False)
    model = Network().to(args.device)
    model.load_state_dict(saved["policy_net"])
    model.eval()

    cfg = saved.get("config", {})
    mode = cfg.get("mode", 0) if args.mode is None else args.mode
    difficulty = cfg.get("difficulty", 0)
    frame_skip = cfg.get("frame_skip", 4)
    sticky = cfg.get("sticky_action_probability", 0.25)

    if args.episodes > 0:
        env = make_breakout_env(mode, difficulty, frame_skip, sticky, render_mode=None)
        scores = []
        try:
            for i in range(args.episodes):
                game_seed = (args.seed + i) % 2**32
                score, steps = play_episode(env, model, args.device, args.max_steps, seed=game_seed)
                scores.append(score)
                print(f"Game {i + 1:2d}/{args.episodes} (mode={mode}): score = {score:.1f} (steps = {steps})")
        finally:
            env.close()

        print(f"\nAverage score over {len(scores)} games (mode={mode}): {statistics.mean(scores):.2f}")
        print(f"Min: {min(scores):.1f} | Max: {max(scores):.1f} | Median: {statistics.median(scores):.1f}\n")

    if not args.no_watch:
        env = make_breakout_env(mode, difficulty, frame_skip, sticky, render_mode="human")
        try:
            score, steps = play_episode(env, model, args.device, args.max_steps, seed=(args.seed + 8) % 2**32, fps=args.fps)
            print(f"Watched game (mode={mode}) -> score: {score:.1f}, steps: {steps}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
