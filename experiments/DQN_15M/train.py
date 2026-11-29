import os
import random
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from neural_network import BreakoutBasicNetwork, make_breakout_env


DEFAULT_CHECKPOINT_STAGES = [
    1_000_000,
    2_000_000,
    4_000_000,
    7_000_000,
    10_000_000,
    15_000_000,
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN agent on Breakout for 15M steps with milestone checkpoints")
    parser.add_argument("--steps", type=int, default=15_000_000, help="Total training environment steps (default: 15,000,000)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for gradient descent (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor (default: 0.99)")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial exploration rate (default: 1.0)")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="Final exploration rate (default: 0.05)")
    parser.add_argument(
        "--epsilon-decay-steps",
        type=int,
        default=1_000_000,
        help="Steps over which epsilon decays linearly (default: 1,000,000)",
    )
    parser.add_argument("--buffer-capacity", type=int, default=100_000, help="Replay buffer max capacity (default: 100,000)")
    parser.add_argument("--min-replay-size", type=int, default=10_000, help="Minimum transitions before training (default: 10,000)")
    parser.add_argument("--target-update-freq", type=int, default=1_000, help="Frequency of target net update (steps, default: 1,000)")
    parser.add_argument("--train-freq", type=int, default=1, help="Environment steps between gradient updates (default: 1)")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Periodic latest checkpoint save frequency (default: 50,000)")
    parser.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory where model checkpoints will be saved (default: ./models)",
    )
    parser.add_argument(
        "--checkpoint-stages",
        type=int,
        nargs="+",
        default=DEFAULT_CHECKPOINT_STAGES,
        help="Milestone stages (step numbers) at which to save named model checkpoints (default: 1M 2M 4M 7M 10M 15M)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        nargs="?",
        const="latest",
        default=None,
        help="Path to checkpoint (.pth) to resume training from. If passed as '--resume' without arguments, auto-resumes from models/dqn_latest.pth or models/dqn_interrupted.pth",
    )
    parser.add_argument("--render", action="store_true", help="Render environment window during training (slows down training)")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda', 'cpu'; default: auto-detect)")
    return parser.parse_args()


def stage_to_filename(step: int) -> str:
    """Formats a step number into a clean filename like dqn_1M.pth."""
    if step % 1_000_000 == 0:
        return f"dqn_{step // 1_000_000}M.pth"
    elif step % 1_000 == 0:
        return f"dqn_{step // 1_000}k.pth"
    return f"dqn_{step}.pth"


def save_checkpoint(path, policy_net, target_net, optimizer, step, epsilon, episodes, avg_reward, is_stage=False):
    """
    Saves a checkpoint.
    For milestone stages, saves direct policy state_dict for seamless loading into inference scripts,
    as well as full training metadata.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if is_stage:
        # Save standard weights directly for evaluation/inference compatibility
        torch.save(policy_net.state_dict(), path)
        print(f"\n[STAGE CHECKPOINT] Milestone reached! Saved weights to: {path} (Step: {step:,})")
    else:
        # Full resume checkpoint
        checkpoint = {
            "step": step,
            "model_state_dict": policy_net.state_dict(),
            "target_state_dict": target_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epsilon": epsilon,
            "episodes": episodes,
            "avg_reward": avg_reward,
        }
        torch.save(checkpoint, path)


def train():
    args = parse_args()

    if args.min_replay_size < args.batch_size:
        raise ValueError(
            f"min-replay-size ({args.min_replay_size}) must be greater than or equal to batch-size ({args.batch_size})"
        )

    # Setup device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Ensure models directory exists
    os.makedirs(args.models_dir, exist_ok=True)
    print(f"Models directory: {args.models_dir}")

    # Format and print milestone stages
    stages_set = set(args.checkpoint_stages)
    stage_names = [f"{s:,} steps -> {stage_to_filename(s)}" for s in sorted(stages_set)]
    print("Checkpoint milestone stages configured:")
    for sn in stage_names:
        print(f"  - {sn}")

    # Setup environment
    render_mode = "human" if args.render else None
    env = make_breakout_env(render_mode=render_mode)
    n_actions = env.action_space.n

    # Neural networks
    policy_net = BreakoutBasicNetwork(in_channels=4, n_actions=n_actions).to(device)
    target_net = BreakoutBasicNetwork(in_channels=4, n_actions=n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()

    replay_buffer = deque(maxlen=args.buffer_capacity)

    start_step = 1
    epsilon = args.epsilon_start
    episodes_completed = 0
    recent_rewards = deque(maxlen=100)
    recent_loss = 0.0

    # Resume if requested
    resume_path = args.resume
    if resume_path == "latest":
        candidates = [
            os.path.join(args.models_dir, "dqn_interrupted.pth"),
            os.path.join(args.models_dir, "dqn_latest.pth"),
        ]
        resume_path = None
        for cand in candidates:
            if os.path.exists(cand):
                resume_path = cand
                break
        if resume_path is None:
            print(f"[INFO] No interrupted or latest checkpoint found in {args.models_dir}. Starting fresh.")

    if resume_path:
        if os.path.exists(resume_path):
            print(f"Resuming training from checkpoint: {resume_path}")
            ckpt = torch.load(resume_path, map_location=device)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                policy_net.load_state_dict(ckpt["model_state_dict"])
                if "target_state_dict" in ckpt:
                    target_net.load_state_dict(ckpt["target_state_dict"])
                else:
                    target_net.load_state_dict(policy_net.state_dict())
                if "optimizer_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_step = ckpt.get("step", 0) + 1
                epsilon = ckpt.get("epsilon", args.epsilon_end)
                episodes_completed = ckpt.get("episodes", 0)
                print(f"Successfully resumed at step {start_step:,} (Epsilon: {epsilon:.4f}, Episodes: {episodes_completed})")
            else:
                policy_net.load_state_dict(ckpt)
                target_net.load_state_dict(policy_net.state_dict())
                # Try inferring step from filename like dqn_2M.pth or dqn_1000000.pth
                base = os.path.basename(resume_path).lower().replace(".pth", "")
                inferred_step = 0
                if "m" in base:
                    try:
                        inferred_step = int(base.split("dqn_")[1].split("m")[0]) * 1_000_000
                    except (IndexError, ValueError):
                        pass
                elif "k" in base:
                    try:
                        inferred_step = int(base.split("dqn_")[1].split("k")[0]) * 1_000
                    except (IndexError, ValueError):
                        pass
                if inferred_step > 0:
                    start_step = inferred_step + 1
                    # Recalculate epsilon
                    if start_step <= args.epsilon_decay_steps:
                        epsilon = args.epsilon_start - (args.epsilon_start - args.epsilon_end) * (start_step / args.epsilon_decay_steps)
                    else:
                        epsilon = args.epsilon_end
                    print(f"Loaded weights from stage checkpoint. Resuming from step {start_step:,} (Inferred Epsilon: {epsilon:.4f}).")
                else:
                    print("Loaded model weights from checkpoint (training state metadata not present; starting counter from 1).")
        else:
            print(f"[WARNING] Checkpoint file '{resume_path}' not found. Starting training from scratch.")

    # Initialize environment state
    obs, info = env.reset()
    state = np.array(obs, dtype=np.uint8)
    prev_lives = info.get("lives", 5)

    # Initial FIRE action to start the ball
    next_obs, r, term, trunc, info = env.step(1)
    state = np.array(next_obs, dtype=np.uint8)
    episode_reward = float(r)
    last_episode_reward = 0.0

    latest_ckpt_path = os.path.join(args.models_dir, "dqn_latest.pth")
    final_model_path = os.path.join(args.models_dir, "dqn_15M.pth" if args.steps == 15_000_000 else f"dqn_{args.steps}.pth")

    pbar = tqdm(
        range(start_step, args.steps + 1),
        desc="Training DQN 15M",
        unit="step",
        initial=start_step - 1,
        total=args.steps,
    )

    current_step = start_step
    training_completed = False

    try:
        for step in pbar:
            current_step = step
            # Action selection: if a life was lost, press FIRE to launch next ball; otherwise epsilon-greedy
            current_lives = info.get("lives", 5)
            if current_lives < prev_lives:
                action = 1  # Action 1 = FIRE to serve new ball
                prev_lives = current_lives
            elif random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                    q_values = policy_net(state_tensor)
                    action = q_values.argmax(dim=1).item()

            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = np.array(next_obs, dtype=np.uint8)
            done = terminated or truncated

            episode_reward += float(reward)
            replay_buffer.append((state, action, float(reward), next_state, done))

            if done:
                obs, info = env.reset()
                prev_lives = info.get("lives", 5)
                # Fire ball on reset
                next_obs, init_r, term, trunc, info = env.step(1)
                state = np.array(next_obs, dtype=np.uint8)
                last_episode_reward = episode_reward
                recent_rewards.append(episode_reward)
                episode_reward = float(init_r)
                episodes_completed += 1
            else:
                state = next_state

            # Epsilon decay
            if step <= args.epsilon_decay_steps:
                epsilon = args.epsilon_start - (args.epsilon_start - args.epsilon_end) * (step / args.epsilon_decay_steps)
            else:
                epsilon = args.epsilon_end

            # Gradient descent step
            if len(replay_buffer) >= args.min_replay_size and (step % args.train_freq == 0):
                batch = random.sample(replay_buffer, args.batch_size)
                b_states, b_actions, b_rewards, b_next_states, b_dones = zip(*batch)

                b_states = torch.from_numpy(np.array(b_states)).to(device)
                b_actions = torch.tensor(b_actions, dtype=torch.long, device=device).unsqueeze(1)
                b_rewards = torch.tensor(b_rewards, dtype=torch.float32, device=device).unsqueeze(1)
                b_next_states = torch.from_numpy(np.array(b_next_states)).to(device)
                b_dones = torch.tensor(b_dones, dtype=torch.float32, device=device).unsqueeze(1)

                current_q = policy_net(b_states).gather(1, b_actions)

                with torch.no_grad():
                    max_next_q = target_net(b_next_states).max(1)[0].unsqueeze(1)
                    target_q = b_rewards + (1.0 - b_dones) * args.gamma * max_next_q

                loss = loss_fn(current_q, target_q)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
                optimizer.step()

                recent_loss = loss.item()

            # Target network update
            if step % args.target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

            # Check if this step is a designated milestone stage checkpoint
            if step in stages_set:
                stage_filename = stage_to_filename(step)
                stage_save_path = os.path.join(args.models_dir, stage_filename)
                avg_rew = float(np.mean(recent_rewards)) if recent_rewards else last_episode_reward
                save_checkpoint(
                    stage_save_path,
                    policy_net,
                    target_net,
                    optimizer,
                    step,
                    epsilon,
                    episodes_completed,
                    avg_rew,
                    is_stage=True,
                )

            # Periodic latest checkpoint for crash recovery / resuming
            if step % args.save_freq == 0:
                avg_rew = float(np.mean(recent_rewards)) if recent_rewards else last_episode_reward
                save_checkpoint(
                    latest_ckpt_path,
                    policy_net,
                    target_net,
                    optimizer,
                    step,
                    epsilon,
                    episodes_completed,
                    avg_rew,
                    is_stage=False,
                )

            # Update progress bar metrics
            if step % 50 == 0 or step == args.steps or step in stages_set:
                avg_rew = float(np.mean(recent_rewards)) if recent_rewards else last_episode_reward
                pbar.set_postfix({
                    "loss": f"{recent_loss:.4f}",
                    "eps": f"{epsilon:.3f}",
                    "buf": len(replay_buffer),
                    "last_ep": f"{last_episode_reward:.1f}",
                    "avg100": f"{avg_rew:.2f}",
                    "episodes": episodes_completed,
                })

        training_completed = True

    except KeyboardInterrupt:
        print("\n\n[INFO] Training paused / interrupted by user (KeyboardInterrupt).")
        interrupted_path = os.path.join(args.models_dir, "dqn_interrupted.pth")
        avg_rew = float(np.mean(recent_rewards)) if recent_rewards else last_episode_reward
        # Save both interrupted and latest checkpoint
        save_checkpoint(
            interrupted_path,
            policy_net,
            target_net,
            optimizer,
            current_step,
            epsilon,
            episodes_completed,
            avg_rew,
            is_stage=False,
        )
        save_checkpoint(
            latest_ckpt_path,
            policy_net,
            target_net,
            optimizer,
            current_step,
            epsilon,
            episodes_completed,
            avg_rew,
            is_stage=False,
        )
        print(f"Progress safely saved at step {current_step:,}!")
        print(f"Checkpoints: {interrupted_path}")
        print("\nTo continue training right where you stopped, run:")
        print("  python experiments/DQN_15M/train.py --resume")
    finally:
        env.close()
        if training_completed:
            # Save final model weights only if training completed all steps
            torch.save(policy_net.state_dict(), final_model_path)
            torch.save(policy_net.state_dict(), os.path.join(args.models_dir, "dqn_final.pth"))
            print(f"\n[DONE] All {args.steps:,} steps completed!")
            print(f"Final model weights saved to: {final_model_path}")
        else:
            print("\nEnvironment closed cleanly.")


if __name__ == "__main__":
    train()

