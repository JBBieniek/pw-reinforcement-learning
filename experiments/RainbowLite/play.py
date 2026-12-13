"""Run a trained Rainbow-Lite checkpoint on normal Breakout (mode=0) visually or headlessly."""

import argparse
import statistics
import time

import numpy as np
import torch

if __package__:
    from .model import DuelingNetwork, configure
    from .rewards import make_env
else:
    from model import DuelingNetwork, configure
    from rewards import make_env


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
    parser.add_argument("--model", required=True, help="Path to Rainbow-Lite .pt checkpoint")
    parser.add_argument("--mode", type=int, default=0, help="Breakout game mode (0 = normal)")
    parser.add_argument("--episodes", type=int, default=10, help="Number of headless games to average")
    parser.add_argument("--no-watch", action="store_true", help="Skip rendering 1 visible game after stats")
    parser.add_argument("--seed", type=int, default=1847319063, help="Base seed for headless evaluation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, default=27000)
    parser.add_argument("--fps", type=float, default=30.0, help="Playback speed for the watched game")
    args = parser.parse_args()

    configure(args.device)
    saved = torch.load(args.model, map_location="cpu", weights_only=False)
    model = DuelingNetwork().to(args.device)
    model.load_state_dict(saved["policy_net"])
    model.eval()

    cfg = saved.get("config", {})
    difficulty = cfg.get("difficulty", 0)
    frame_skip = cfg.get("frame_skip", 4)
    sticky = cfg.get("sticky_action_probability", 0.25)
    gamma = cfg.get("gamma", 0.99)

    if args.episodes > 0:
        env = make_env(
            "raw",
            mode=args.mode,
            difficulty=difficulty,
            frame_skip=frame_skip,
            sticky=sticky,
            gamma=gamma,
            render_mode=None,
        )
        scores = []
        try:
            for i in range(args.episodes):
                game_seed = (args.seed + i) % 2**32
                score, steps = play_episode(env, model, args.device, args.max_steps, seed=game_seed)
                scores.append(score)
                print(
                    f"Game {i + 1:2d}/{args.episodes} (mode={args.mode}): "
                    f"score = {score:.1f} (steps = {steps})"
                )
        finally:
            env.close()

        print(f"\nAverage score over {len(scores)} games (mode={args.mode}): {statistics.mean(scores):.2f}")
        print(f"Min: {min(scores):.1f} | Max: {max(scores):.1f} | Median: {statistics.median(scores):.1f}\n")

    if not args.no_watch:
        env = make_env(
            "raw",
            mode=args.mode,
            difficulty=difficulty,
            frame_skip=frame_skip,
            sticky=sticky,
            gamma=gamma,
            render_mode="human",
        )
        try:
            score, steps = play_episode(env, model, args.device, args.max_steps, fps=args.fps)
            print(f"Watched game (mode={args.mode}) -> score: {score:.1f}, steps: {steps}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
