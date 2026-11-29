import time
import argparse
import gymnasium as gym

from neural_network import make_breakout_env


def parse_args():
    parser = argparse.ArgumentParser(description="Run random agent baseline on Breakout")
    parser.add_argument("--episodes", type=int, default=3, help="Number of games to play (default: 3)")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback FPS (default: 30.0)")
    return parser.parse_args()


def main():
    args = parse_args()
    env = make_breakout_env(render_mode="human")
    frame_delay = 1.0 / args.fps if args.fps > 0 else 0.0

    print("Starting Breakout with random action agent (5 lives)...")
    try:
        for ep in range(1, args.episodes + 1):
            _, info = env.reset()
            prev_lives = info.get("lives", 5)

            # Action 1 = FIRE to launch initial ball
            _, init_reward, terminated, truncated, info = env.step(1)
            total_reward = float(init_reward)
            steps = 0
            done = terminated or truncated

            while not done:
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated

                # Re-launch ball on life loss
                current_lives = info.get("lives", 5)
                if current_lives < prev_lives and not done:
                    _, fire_reward, terminated, truncated, info = env.step(1)
                    total_reward += float(fire_reward)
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

