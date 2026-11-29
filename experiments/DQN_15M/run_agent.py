import os
import time
import argparse
import numpy as np
import torch

from neural_network import BreakoutBasicNetwork, make_breakout_env


def parse_args():
    parser = argparse.ArgumentParser(description="Watch trained DQN agent play Breakout")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to trained PyTorch model checkpoint (.pth). If omitted, automatically selects the latest available in models/",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Specify which stage to watch ('1M', '2M', '4M', '7M', '10M', '15M', 'final')",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory containing the model checkpoints",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Playback frames per second (default: 30.0)")
    parser.add_argument("--episodes", type=int, default=3, help="Number of full games to play (default: 3)")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda', 'cpu'; default: auto-detect)")
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # Determine model path
    model_path = args.model_path
    if model_path is None and args.stage:
        model_path = os.path.join(args.models_dir, f"dqn_{args.stage}.pth")
    elif model_path is None:
        candidates = [
            os.path.join(args.models_dir, "dqn_15M.pth"),
            os.path.join(args.models_dir, "dqn_final.pth"),
            os.path.join(args.models_dir, "dqn_10M.pth"),
            os.path.join(args.models_dir, "dqn_7M.pth"),
            os.path.join(args.models_dir, "dqn_4M.pth"),
            os.path.join(args.models_dir, "dqn_2M.pth"),
            os.path.join(args.models_dir, "dqn_1M.pth"),
            os.path.join(args.models_dir, "dqn_latest.pth"),
        ]
        for cand in candidates:
            if os.path.exists(cand):
                model_path = cand
                break

    env = make_breakout_env(render_mode="human")
    n_actions = env.action_space.n
    model = BreakoutBasicNetwork(in_channels=4, n_actions=n_actions).to(device)

    if model_path and os.path.exists(model_path):
        print(f"Loading checkpoint: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"[WARNING] No checkpoint found at '{model_path}'. Running with untrained random weights.")

    model.eval()

    frame_delay = 1.0 / args.fps if args.fps > 0 else 0.0

    print(f"\nStarting {args.episodes} game(s) of Breakout with agent...")
    try:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset()
            state = np.array(obs, dtype=np.uint8)
            prev_lives = info.get("lives", 5)

            # Action 1 = FIRE to launch initial ball
            next_obs, init_r, terminated, truncated, info = env.step(1)
            state = np.array(next_obs, dtype=np.uint8)

            total_reward = float(init_r)
            steps = 0
            done = terminated or truncated

            while not done:
                with torch.no_grad():
                    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                    q_values = model(state_tensor)
                    action = q_values.argmax(dim=1).item()

                next_obs, reward, terminated, truncated, info = env.step(action)
                state = np.array(next_obs, dtype=np.uint8)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated

                # Re-launch ball on life loss
                current_lives = info.get("lives", 5)
                if current_lives < prev_lives and not done:
                    next_obs, fire_r, terminated, truncated, info = env.step(1)
                    state = np.array(next_obs, dtype=np.uint8)
                    total_reward += float(fire_r)
                    steps += 1
                    done = terminated or truncated
                    prev_lives = current_lives

                if frame_delay > 0:
                    time.sleep(frame_delay)

            print(f"Game {ep}/{args.episodes} Finished -> Score: {total_reward:.1f} | Steps: {steps}")

    except KeyboardInterrupt:
        print("\nPlayback interrupted by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()

