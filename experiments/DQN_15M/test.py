import os
import sys
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_dqn"))
import time
import argparse
import csv
import numpy as np
import torch
from tqdm import tqdm

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_dqn"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
# Ensure experiment directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neural_network import BreakoutBasicNetwork, make_breakout_env


STAGES = ["1M", "2M", "4M", "7M", "10M", "15M", "final"]
DEFAULT_STAGES = ["1M", "2M", "4M", "7M", "10M"]


def stage_to_steps(stage_str: str) -> int:
    """Converts a stage label (e.g. '1M', '500k', '10M') to an integer step count."""
    s = str(stage_str).strip().upper()
    if s.endswith("M"):
        return int(float(s[:-1]) * 1_000_000)
    elif s.endswith("K"):
        return int(float(s[:-1]) * 1_000)
    elif s == "FINAL":
        return 15_000_000
    return int(s)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DQN agent on Breakout: points, relative stability, platform hits, and plotting."
        description="Evaluate DQN checkpoints across training stages (1M, 2M, 4M, 7M, 10M): "
                    "computes average points, relative stability (std/mean), and average platform hits, "
                    "then plots metrics vs training steps (X-axis = steps, Y-axis = metric)."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a specific PyTorch checkpoint (.pth). If omitted, resolves via --stage or defaults to latest.",
        "--stages",
        nargs="+",
        default=DEFAULT_STAGES,
        help="Milestone stages to evaluate (default: 1M 2M 4M 7M 10M). Example: --stages 1M 2M 4M 7M 10M 15M",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Evaluate a specific checkpoint stage: '1M', '2M', '4M', '7M', '10M', '15M', or 'final'",
    )
    parser.add_argument(
        "--all-stages",
        action="store_true",
        help="Evaluate all available checkpoint stages in models/ and plot a comparative progression",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory containing the saved model checkpoints",
    )
    parser.add_argument(
        "--plots-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"),
        help="Directory where output plots will be saved",
    )
    parser.add_argument(
        "--runs",
        "--episodes",
        dest="runs",
        type=int,
        default=20,
        help="Number of test runs of standard game mode to evaluate (default: 20)",
        help="Number of test runs in standard game mode per stage (default: 20)",
    )
    parser.add_argument(
        "--mode",
        type=int,
        default=0,
        help="Atari Breakout game mode (default: 0 = Standard game mode)",
    )
    parser.add_argument(
        "--difficulty",
        type=int,
        default=0,
        help="Atari Breakout game difficulty (default: 0 = Standard)",
    )
    parser.add_argument(
        "--render-mode",
        "--models-dir",
        type=str,
        default="none",
        choices=["human", "none"],
        help="Render mode ('human' or 'none', default: none)",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory containing the model checkpoints (default: ./models)",
    )
    parser.add_argument(
        "--plots-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"),
        help="Directory where output plots and summary data will be saved (default: ./plots)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Maximum steps per episode (default: 10000)",
        help="Maximum environment steps per run (default: 10000)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target FPS for human rendering playback (default: 30.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on ('cpu', 'cuda')",
        help="Device to run inference on ('cpu', 'cuda'; default: auto-detect)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating and saving plot images",
    )
    return parser.parse_args()


def load_model_weights(model, path, device):
    """Loads model weights whether saved as direct state_dict or dictionary checkpoint."""
    """Loads weights whether saved as direct state_dict or dictionary checkpoint."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()


def run_evaluation_episodes(model, env, device, num_runs, max_steps, render_mode, fps):
def evaluate_stage_runs(model, env, device, num_runs, max_steps, stage_label):
    """
    Runs evaluation episodes and measures:
    1. Points achieved per run (total score)
    2. Platform (paddle) hits per run
    3. Total steps per run
    Evaluates a model over `num_runs` in standard game mode and records:
    - Points achieved per run
    - Platform (paddle) hits per run
    - Steps survived per run
    """
    episode_points = []
    episode_platform_hits = []
    episode_steps = []
    points_list = []
    platform_hits_list = []
    steps_list = []

    frame_delay = (1.0 / fps) if (render_mode == "human" and fps > 0) else 0.0
    pbar = tqdm(range(1, num_runs + 1), desc=f"Stage {stage_label} ({num_runs} runs)", unit="run", leave=False)

    pbar = tqdm(range(1, num_runs + 1), desc="Evaluating runs", unit="run")

    for run_idx in pbar:
    for _ in pbar:
        obs, info = env.reset()
        state = np.array(obs, dtype=np.uint8)
        prev_lives = info.get("lives", 5)

        # Initial FIRE action (action 1) to serve the initial ball
        # Action 1 = FIRE to launch initial ball
        next_obs, init_r, terminated, truncated, info = env.step(1)
        state = np.array(next_obs, dtype=np.uint8)

        total_points = float(init_r)
        platform_hits = 0
        steps = 0
        done = terminated or truncated

        prev_by = int(env.unwrapped.ale.getRAM()[101])
        prev_vy = 0

        while not done and steps < max_steps:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                q_values = model(state_tensor)
                action = q_values.argmax(dim=1).item()

            next_obs, reward, terminated, truncated, info = env.step(action)
            state = np.array(next_obs, dtype=np.uint8)
            total_points += float(reward)
            steps += 1
            done = terminated or truncated

            # --- Platform (Paddle) Hit Detection ---
            # Ball Y is at RAM[101], Paddle is around Y ~ 170-189
            # Platform (paddle) hit detection via RAM[101] (ball Y) reversal near paddle height
            ram = env.unwrapped.ale.getRAM()
            new_by = int(ram[101])
            current_lives = info.get("lives", 5)

            if new_by != 0 and prev_by != 0:
                vy = new_by - prev_by
                # Hit occurs when ball moving downward (prev_vy > 0) near paddle (prev_by >= 160)
                # reverses upward (vy < 0) without losing a life
                if prev_by >= 160 and prev_vy > 0 and vy < 0 and current_lives == prev_lives:
                    platform_hits += 1
                prev_vy = vy

            # Check if life was lost
            # Ball relaunch on life loss
            if current_lives < prev_lives and not done:
                # Re-launch ball with FIRE (action 1)
                next_obs, fire_r, terminated, truncated, info = env.step(1)
                state = np.array(next_obs, dtype=np.uint8)
                total_points += float(fire_r)
                steps += 1
                done = terminated or truncated
                prev_lives = current_lives
                prev_by = 0
                prev_vy = 0
            else:
                prev_by = new_by

            if frame_delay > 0:
                time.sleep(frame_delay)
        points_list.append(total_points)
        platform_hits_list.append(platform_hits)
        steps_list.append(steps)

        episode_points.append(total_points)
        episode_platform_hits.append(platform_hits)
        episode_steps.append(steps)
        pbar.set_postfix({"pts": f"{total_points:.1f}", "hits": platform_hits})

        pbar.set_postfix({
            "points": f"{total_points:.1f}",
            "hits": platform_hits,
            "steps": steps,
        })
    points_arr = np.array(points_list, dtype=np.float64)
    hits_arr = np.array(platform_hits_list, dtype=np.float64)

    return {
        "points": np.array(episode_points, dtype=np.float64),
        "platform_hits": np.array(episode_platform_hits, dtype=np.int64),
        "steps": np.array(episode_steps, dtype=np.int64),
    }


def compute_metrics(points_arr, hits_arr):
    """Computes all requested metrics."""
    avg_points = float(np.mean(points_arr))
    std_points = float(np.std(points_arr))
    rel_stability = float(std_points / avg_points) if avg_points > 0 else 0.0

    # Relative stability = std / mean
    if avg_points > 0:
        rel_stability = float(std_points / avg_points)
    else:
        rel_stability = 0.0

    avg_hits = float(np.mean(hits_arr))
    std_hits = float(np.std(hits_arr))

    return {
        "points_runs": points_arr,
        "hits_runs": hits_arr,
        "avg_points": avg_points,
        "std_points": std_points,
        "relative_stability": rel_stability,
        "avg_platform_hits": avg_hits,
        "std_platform_hits": std_hits,
        "min_points": float(np.min(points_arr)),
        "max_points": float(np.max(points_arr)),
        "min_hits": int(np.min(hits_arr)),
        "max_hits": int(np.max(hits_arr)),
    }


def plot_single_model_metrics(results, metrics, model_label, output_path):
def plot_metrics_vs_steps(stage_data_list, plots_dir):
    """
    Generates a 4-panel visual plot of the evaluation metrics:
    1. Points achieved per run (with Mean & +/- 1 Std Dev)
    2. Platform hits per run (with Mean & +/- 1 Std Dev)
    3. Distribution of Points and Platform Hits
    4. Platform Hits vs Points correlation scatter plot + Metrics Scorecard
    Plots the three requested metrics with:
      - X-axis = Amount of Steps (in Millions)
      - Y-axis = The metric value

    Generates:
      1. Combined 3-panel figure: 'plots/metrics_vs_steps_combined.png'
      2. Individual plot: 'plots/average_points_vs_steps.png'
      3. Individual plot: 'plots/relative_stability_vs_steps.png'
      4. Individual plot: 'plots/platform_hits_vs_steps.png'
    """
    runs = np.arange(1, len(results["points"]) + 1)
    points = results["points"]
    hits = results["platform_hits"]
    os.makedirs(plots_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"DQN Agent Evaluation: {model_label}\nStandard Game Mode ({len(runs)} Runs)",
        fontsize=16,
        fontweight="bold",
    )
    stage_labels = [d["stage"] for d in stage_data_list]
    steps_millions = np.array([d["steps"] / 1_000_000 for d in stage_data_list], dtype=np.float64)

    # Palette
    avg_points = np.array([d["metrics"]["avg_points"] for d in stage_data_list])
    std_points = np.array([d["metrics"]["std_points"] for d in stage_data_list])

    rel_stability = np.array([d["metrics"]["relative_stability"] for d in stage_data_list])

    avg_hits = np.array([d["metrics"]["avg_platform_hits"] for d in stage_data_list])
    std_hits = np.array([d["metrics"]["std_platform_hits"] for d in stage_data_list])

    # Color scheme
    c_points = "#1f77b4"
    c_stability = "#ff7f0e"
    c_hits = "#2ca02c"
    c_mean = "#d62728"
    c_std = "#aec7e8"
    c_std_hits = "#a1d99b"

    # --- Panel 1: Points per run ---
    ax1 = axes[0, 0]
    ax1.bar(runs, points, color=c_points, alpha=0.7, edgecolor="black", label="Run Points")
    ax1.axhline(metrics["avg_points"], color=c_mean, linestyle="--", linewidth=2, label=f"Mean: {metrics['avg_points']:.2f}")
    ax1.axhspan(
        max(0, metrics["avg_points"] - metrics["std_points"]),
        metrics["avg_points"] + metrics["std_points"],
        color=c_std,
        alpha=0.35,
        label=f"±1 Std Dev (±{metrics['std_points']:.2f})",
    # =========================================================================
    # 1. COMBINED 3-PANEL FIGURE
    # =========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(11, 14), sharex=True)
    fig.suptitle(
        "DQN 15M: Metrics vs. Training Steps Across Stages\n(Standard Game Mode, 20 Runs per Stage)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    ax1.set_title("Points (Score) Achieved per Agent Run", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Run Index", fontsize=11)
    ax1.set_ylabel("Points", fontsize=11)
    ax1.set_xticks(runs)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Annotation badge for relative stability
    rel_stab_str = f"Relative Stability (Std/Mean): {metrics['relative_stability']:.3f}"
    ax1.text(
        0.03,
        0.92,
        rel_stab_str,
        transform=ax1.transAxes,
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff3cd", edgecolor="#ffeeba"),
    # --- Subplot 1: Average Points Achieved per Agent ---
    ax1 = axes[0]
    ax1.plot(steps_millions, avg_points, marker="o", markersize=9, color=c_points, linewidth=2.5, label="Mean Points")
    ax1.fill_between(
        steps_millions,
        np.maximum(0, avg_points - std_points),
        avg_points + std_points,
        color=c_points,
        alpha=0.2,
        label="±1 Std Dev",
    )
    for x, y, s in zip(steps_millions, avg_points, std_points):
        ax1.annotate(
            f"{y:.1f} ± {s:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#0b3c61",
        )
    ax1.set_ylabel("Average Points Achieved", fontsize=12, fontweight="bold")
    ax1.set_title("1. Average Points Achieved per Agent (with ±1 Std Dev)", fontsize=13, fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", framealpha=0.9)

    # --- Panel 2: Platform Hits per run ---
    ax2 = axes[0, 1]
    ax2.bar(runs, hits, color=c_hits, alpha=0.7, edgecolor="black", label="Platform Hits")
    ax2.axhline(metrics["avg_platform_hits"], color=c_mean, linestyle="--", linewidth=2, label=f"Mean: {metrics['avg_platform_hits']:.2f}")
    ax2.axhspan(
        max(0, metrics["avg_platform_hits"] - metrics["std_platform_hits"]),
        metrics["avg_platform_hits"] + metrics["std_platform_hits"],
        color=c_std_hits,
        alpha=0.35,
        label=f"±1 Std Dev (±{metrics['std_platform_hits']:.2f})",
    )
    ax2.set_title("Platform (Paddle) Hits per Run", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Run Index", fontsize=11)
    ax2.set_ylabel("Platform Hits", fontsize=11)
    ax2.set_xticks(runs)
    ax2.grid(True, linestyle=":", alpha=0.5)
    # --- Subplot 2: Relative Stability (Std Dev / Mean) ---
    ax2 = axes[1]
    ax2.plot(steps_millions, rel_stability, marker="s", markersize=9, color=c_stability, linewidth=2.5, label="Relative Stability")
    for x, y in zip(steps_millions, rel_stability):
        ax2.annotate(
            f"{y:.3f} ({y*100:.1f}%)",
            (x, y),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#8c3b00",
        )
    ax2.set_ylabel("Relative Stability (Std / Mean)", fontsize=12, fontweight="bold")
    ax2.set_title("2. Relative Stability: Std Dev / Mean of Points (Lower = More Consistent)", fontsize=13, fontweight="bold", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9)

    # --- Panel 3: Distributions (Boxplots) ---
    ax3 = axes[1, 0]
    box_data = [points, hits]
    bp = ax3.boxplot(box_data, tick_labels=["Points", "Platform Hits"], patch_artist=True, widths=0.5)
    colors = [c_points, c_hits]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set(color="black", linewidth=2)
    ax3.set_title("Metric Distributions & Spread", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Count / Value", fontsize=11)
    ax3.grid(True, linestyle=":", alpha=0.5)
    # --- Subplot 3: Average Platform Hits ---
    ax3 = axes[2]
    ax3.plot(steps_millions, avg_hits, marker="^", markersize=9, color=c_hits, linewidth=2.5, label="Mean Platform Hits")
    ax3.fill_between(
        steps_millions,
        np.maximum(0, avg_hits - std_hits),
        avg_hits + std_hits,
        color=c_hits,
        alpha=0.2,
        label="±1 Std Dev",
    )
    for x, y, s in zip(steps_millions, avg_hits, std_hits):
        ax3.annotate(
            f"{y:.1f} ± {s:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#0f5119",
        )
    ax3.set_xlabel("Training Steps (Millions)", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Average Platform Hits", fontsize=12, fontweight="bold")
    ax3.set_title("3. Average Platform (Paddle) Hits per Game (with ±1 Std Dev)", fontsize=13, fontweight="bold", pad=8)
    ax3.set_xticks(steps_millions)
    ax3.set_xticklabels([f"{lbl}\n({m:g}M)" for lbl, m in zip(stage_labels, steps_millions)])
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper left", framealpha=0.9)

    # --- Panel 4: Platform Hits vs Points Correlation & Summary Card ---
    ax4 = axes[1, 1]
    ax4.scatter(hits, points, color="#8c564b", s=70, edgecolors="black", alpha=0.85, zorder=3, label="Runs")
    if len(points) > 1 and np.std(hits) > 0:
        # Fit trendline
        m, b = np.polyfit(hits, points, 1)
        x_vals = np.linspace(min(hits), max(hits), 50)
        ax4.plot(x_vals, m * x_vals + b, color="#e377c2", linestyle="--", linewidth=2, label="Trendline")
    ax4.set_title("Platform Hits vs. Points Achieved", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Platform Hits", fontsize=11)
    ax4.set_ylabel("Points Achieved", fontsize=11)
    ax4.grid(True, linestyle=":", alpha=0.5)
    ax4.legend(loc="upper left")
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    combined_path = os.path.join(plots_dir, "metrics_vs_steps_combined.png")
    plt.savefig(combined_path, dpi=200)
    plt.close()
    print(f"[PLOT] Combined metrics plot saved to: {combined_path}")

    # Scorecard text box
    summary_text = (
        "Evaluation Scorecard:\n"
        f"• Avg Points: {metrics['avg_points']:.2f} ± {metrics['std_points']:.2f}\n"
        f"• Rel Stability (Std/Mean): {metrics['relative_stability']:.3f}\n"
        f"• Avg Platform Hits: {metrics['avg_platform_hits']:.2f} ± {metrics['std_platform_hits']:.2f}\n"
        f"• Min / Max Points: {metrics['min_points']:.1f} / {metrics['max_points']:.1f}\n"
        f"• Min / Max Hits: {metrics['min_hits']} / {metrics['max_hits']}"
    # =========================================================================
    # 2. INDIVIDUAL PLOT: Average Points vs Steps
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps_millions, avg_points, marker="o", markersize=9, color=c_points, linewidth=2.5, label="Average Points")
    ax.fill_between(
        steps_millions,
        np.maximum(0, avg_points - std_points),
        avg_points + std_points,
        color=c_points,
        alpha=0.2,
        label="±1 Std Dev",
    )
    ax4.text(
        0.48,
        0.05,
        summary_text,
        transform=ax4.transAxes,
        fontsize=10,
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#ced4da"),
    )
    for x, y, s in zip(steps_millions, avg_points, std_points):
        ax.annotate(f"{y:.2f}\n(±{s:.2f})", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Average Points Achieved vs. Training Steps", fontsize=14, fontweight="bold")
    ax.set_xlabel("Training Steps (Millions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Average Points Achieved", fontsize=12, fontweight="bold")
    ax.set_xticks(steps_millions)
    ax.set_xticklabels([f"{lbl}\n({m:g}M)" for lbl, m in zip(stage_labels, steps_millions)])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    plt.tight_layout()
    pts_path = os.path.join(plots_dir, "average_points_vs_steps.png")
    plt.savefig(pts_path, dpi=200)
    plt.close()
    print(f"[PLOT] Points vs. steps plot saved to: {pts_path}")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    # =========================================================================
    # 3. INDIVIDUAL PLOT: Relative Stability vs Steps
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps_millions, rel_stability, marker="s", markersize=9, color=c_stability, linewidth=2.5, label="Relative Stability")
    for x, y in zip(steps_millions, rel_stability):
        ax.annotate(f"{y:.3f}\n({y*100:.1f}%)", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Relative Stability (Std Dev / Mean) vs. Training Steps", fontsize=14, fontweight="bold")
    ax.set_xlabel("Training Steps (Millions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Relative Stability (Std / Mean)", fontsize=12, fontweight="bold")
    ax.set_xticks(steps_millions)
    ax.set_xticklabels([f"{lbl}\n({m:g}M)" for lbl, m in zip(stage_labels, steps_millions)])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    plt.tight_layout()
    stab_path = os.path.join(plots_dir, "relative_stability_vs_steps.png")
    plt.savefig(stab_path, dpi=200)
    plt.close()
    print(f"\n[PLOT] Metric plot saved to: {output_path}")
    print(f"[PLOT] Relative stability vs. steps plot saved to: {stab_path}")

    # =========================================================================
    # 4. INDIVIDUAL PLOT: Platform Hits vs Steps
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps_millions, avg_hits, marker="^", markersize=9, color=c_hits, linewidth=2.5, label="Average Platform Hits")
    ax.fill_between(
        steps_millions,
        np.maximum(0, avg_hits - std_hits),
        avg_hits + std_hits,
        color=c_hits,
        alpha=0.2,
        label="±1 Std Dev",
    )
    for x, y, s in zip(steps_millions, avg_hits, std_hits):
        ax.annotate(f"{y:.2f}\n(±{s:.2f})", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Average Platform (Paddle) Hits vs. Training Steps", fontsize=14, fontweight="bold")
    ax.set_xlabel("Training Steps (Millions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Average Platform Hits", fontsize=12, fontweight="bold")
    ax.set_xticks(steps_millions)
    ax.set_xticklabels([f"{lbl}\n({m:g}M)" for lbl, m in zip(stage_labels, steps_millions)])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    plt.tight_layout()
    hits_path = os.path.join(plots_dir, "platform_hits_vs_steps.png")
    plt.savefig(hits_path, dpi=200)
    plt.close()
    print(f"[PLOT] Platform hits vs. steps plot saved to: {hits_path}")

def plot_all_stages_metrics(stage_results, output_path):
    """Plots comparative progression across milestone checkpoint stages."""
    stages = [s["stage"] for s in stage_results]
    avg_pts = [s["metrics"]["avg_points"] for s in stage_results]
    std_pts = [s["metrics"]["std_points"] for s in stage_results]
    rel_stabs = [s["metrics"]["relative_stability"] for s in stage_results]
    avg_hits = [s["metrics"]["avg_platform_hits"] for s in stage_results]
    std_hits = [s["metrics"]["std_platform_hits"] for s in stage_results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("DQN 15M: Metrics Progression Across Training Stages", fontsize=16, fontweight="bold")
def save_summary_csv(stage_data_list, csv_path):
    """Saves the metric table as a CSV file for analysis and reproducibility."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "stage",
            "steps",
            "steps_millions",
            "runs",
            "avg_points",
            "std_points",
            "relative_stability",
            "avg_platform_hits",
            "std_platform_hits",
            "min_points",
            "max_points",
            "min_hits",
            "max_hits",
        ])
        for d in stage_data_list:
            m = d["metrics"]
            writer.writerow([
                d["stage"],
                d["steps"],
                d["steps"] / 1_000_000,
                d["runs"],
                f"{m['avg_points']:.4f}",
                f"{m['std_points']:.4f}",
                f"{m['relative_stability']:.4f}",
                f"{m['avg_platform_hits']:.4f}",
                f"{m['std_platform_hits']:.4f}",
                m["min_points"],
                m["max_points"],
                m["min_hits"],
                m["max_hits"],
            ])
    print(f"[DATA] Metrics summary CSV saved to: {csv_path}")

    # Panel 1: Average Points
    ax1 = axes[0]
    ax1.errorbar(stages, avg_pts, yerr=std_pts, fmt="-o", color="#1f77b4", ecolor="#aec7e8", elinewidth=3, capsize=5, linewidth=2)
    ax1.set_title("Average Points Achieved", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Training Stage", fontsize=11)
    ax1.set_ylabel("Points", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Relative Stability
    ax2 = axes[1]
    ax2.plot(stages, rel_stabs, "-s", color="#ff7f0e", linewidth=2, markersize=8)
    ax2.set_title("Relative Stability (Std / Mean)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Training Stage", fontsize=11)
    ax2.set_ylabel("Std / Mean (Lower = More Stable)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
def print_comparison_table(stage_data_list):
    """Prints a clean ASCII summary table to the console."""
    print("\n" + "=" * 88)
    print("      DQN 15M: METRICS ACROSS TRAINING STAGES (20 RUNS PER STAGE, STANDARD MODE)")
    print("=" * 88)
    header = (
        f"{'Stage':<7} | {'Steps (M)':<10} | {'Avg Points (±Std)':<20} | "
        f"{'Rel Stability (Std/Mean)':<24} | {'Avg Hits (±Std)':<18}"
    )
    print(header)
    print("-" * 88)
    for d in stage_data_list:
        m = d["metrics"]
        steps_m = f"{d['steps'] / 1_000_000:.1f}M"
        pts_str = f"{m['avg_points']:.2f} ± {m['std_points']:.2f}"
        rel_str = f"{m['relative_stability']:.4f} ({m['relative_stability']*100:.1f}%)"
        hits_str = f"{m['avg_platform_hits']:.2f} ± {m['std_platform_hits']:.2f}"
        print(f"{d['stage']:<7} | {steps_m:<10} | {pts_str:<20} | {rel_str:<24} | {hits_str:<18}")
    print("=" * 88 + "\n")

    # Panel 3: Average Platform Hits
    ax3 = axes[2]
    ax3.errorbar(stages, avg_hits, yerr=std_hits, fmt="-^", color="#2ca02c", ecolor="#a1d99b", elinewidth=3, capsize=5, linewidth=2)
    ax3.set_title("Average Platform Hits", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Training Stage", fontsize=11)
    ax3.set_ylabel("Platform Hits", fontsize=11)
    ax3.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"\n[PLOT] Stages comparison plot saved to: {output_path}")


def print_summary(metrics, model_label, num_runs):
    """Prints a clean, formatted terminal summary of the required metrics."""
    print("\n" + "=" * 62)
    print(f"       DQN EVALUATION METRICS SUMMARY ({num_runs} RUNS)")
    print("=" * 62)
    print(f"Model:                   {model_label}")
    print("Game Mode:               Standard (mode=0, difficulty=0)")
    print(f"Runs Count:              {num_runs}")
    print("-" * 62)
    print("POINTS (SCORE):")
    print(f"  • Average Points:      {metrics['avg_points']:.2f}")
    print(f"  • Std Deviation:       {metrics['std_points']:.2f}")
    print(f"  • Min / Max Points:    {metrics['min_points']:.1f} / {metrics['max_points']:.1f}")
    print("-" * 62)
    print("RELATIVE STABILITY:")
    rel_stab_pct = metrics['relative_stability'] * 100.0
    print(f"  • Relative Stability:  {metrics['relative_stability']:.4f}  (Std / Mean = {rel_stab_pct:.1f}%)")
    print("-" * 62)
    print("PLATFORM (PADDLE) HITS:")
    print(f"  • Average Hits:        {metrics['avg_platform_hits']:.2f}")
    print(f"  • Std Deviation Hits:  {metrics['std_platform_hits']:.2f}")
    print(f"  • Min / Max Hits:      {metrics['min_hits']} / {metrics['max_hits']}")
    print("=" * 62 + "\n")


def main():
    args = parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    print(f"Standard game mode (mode={args.mode}, difficulty={args.difficulty})")
    print(f"Running {args.runs} evaluation runs per model...")
    print(f"Evaluating stages: {', '.join(args.stages)}")
    print(f"Game mode: Standard (mode={args.mode}, difficulty={args.difficulty})")
    print(f"Runs per stage: {args.runs}\n")

    render_mode = "human" if args.render_mode == "human" else None
    env = make_breakout_env(render_mode=render_mode)
    env = make_breakout_env(render_mode=None)
    n_actions = env.action_space.n
    model = BreakoutBasicNetwork(in_channels=4, n_actions=n_actions).to(device)

    stage_data_list = []

    try:
        # Multi-stage comparison mode
        if args.all_stages:
            print(f"\nScanning '{args.models_dir}' for stage checkpoints ({', '.join(STAGES)})...")
            stage_results = []
            for st in STAGES:
                filename = f"dqn_{st}.pth"
                path = os.path.join(args.models_dir, filename)
                if os.path.exists(path):
                    print(f"\nEvaluating stage: {st} ({path})")
                    load_model_weights(model, path, device)
                    run_res = run_evaluation_episodes(model, env, device, args.runs, args.max_steps, render_mode, args.fps)
                    met = compute_metrics(run_res["points"], run_res["platform_hits"])
                    stage_results.append({"stage": st, "metrics": met, "results": run_res})
                    print_summary(met, f"Stage {st}", args.runs)
        for st in args.stages:
            st_clean = st.strip().upper()
            filename = f"dqn_{st_clean}.pth"
            path = os.path.join(args.models_dir, filename)

            if not os.path.exists(path):
                # Try lowercase
                path_lower = os.path.join(args.models_dir, f"dqn_{st.strip().lower()}.pth")
                if os.path.exists(path_lower):
                    path = path_lower
                else:
                    print(f"Stage {st} ({filename}): Not found (not trained yet)")
                    print(f"[SKIP] Stage checkpoint '{filename}' not found in {args.models_dir}. Skipping.")
                    continue

            if stage_results:
                print("\n" + "=" * 78)
                print(f"{'Stage':<8} | {'Avg Points':<12} | {'Std Points':<10} | {'Rel Stability':<14} | {'Avg Hits':<10} | {'Std Hits':<10}")
                print("-" * 78)
                for item in stage_results:
                    st = item["stage"]
                    m = item["metrics"]
                    print(
                        f"{st:<8} | "
                        f"{m['avg_points']:<12.2f} | "
                        f"{m['std_points']:<10.2f} | "
                        f"{m['relative_stability']:<14.4f} | "
                        f"{m['avg_platform_hits']:<10.2f} | "
                        f"{m['std_platform_hits']:<10.2f}"
                    )
                print("=" * 78)
            steps_num = stage_to_steps(st_clean)
            print(f"--> Evaluating Stage {st_clean} ({steps_num:,} steps) from {os.path.basename(path)}...")

                if not args.no_plot:
                    stages_plot_path = os.path.join(args.plots_dir, "stages_comparison.png")
                    plot_all_stages_metrics(stage_results, stages_plot_path)
            else:
                print(f"No checkpoint models found in {args.models_dir} to evaluate.")
            load_model_weights(model, path, device)
            metrics = evaluate_stage_runs(model, env, device, args.runs, args.max_steps, st_clean)

            print(
                f"    [Stage {st_clean}] Avg Points: {metrics['avg_points']:.2f} (±{metrics['std_points']:.2f}) | "
                f"Rel Stability: {metrics['relative_stability']:.4f} | "
                f"Avg Platform Hits: {metrics['avg_platform_hits']:.2f} (±{metrics['std_platform_hits']:.2f})"
            )

            stage_data_list.append({
                "stage": st_clean,
                "steps": steps_num,
                "runs": args.runs,
                "metrics": metrics,
            })

        if not stage_data_list:
            print(f"[ERROR] None of the requested stage checkpoints {args.stages} were found in {args.models_dir}.")
            return

        # Single model evaluation mode
        model_path = args.model_path
        if model_path is None and args.stage:
            model_path = os.path.join(args.models_dir, f"dqn_{args.stage}.pth")
        elif model_path is None:
            # Default to latest or most mature checkpoint available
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
        # Sort by step count on X-axis
        stage_data_list.sort(key=lambda d: d["steps"])

        if model_path is None or not os.path.exists(model_path):
            model_label = "Untrained (Random Initialization)"
            print(f"\n[INFO] No checkpoint specified or found. Evaluating untrained baseline model.")
        else:
            model_label = os.path.basename(model_path)
            print(f"\nLoading weights from: {model_path}")
            load_model_weights(model, model_path, device)
        # Display terminal comparison table
        print_comparison_table(stage_data_list)

        # Run 20 evaluation episodes
        results = run_evaluation_episodes(model, env, device, args.runs, args.max_steps, render_mode, args.fps)
        metrics = compute_metrics(results["points"], results["platform_hits"])
        # Generate plots with X-axis = steps and Y-axis = metric
        plot_metrics_vs_steps(stage_data_list, args.plots_dir)

        # Print detailed console summary
        print_summary(metrics, model_label, args.runs)
        # Save CSV summary
        csv_path = os.path.join(args.plots_dir, "stages_metrics_summary.csv")
        save_summary_csv(stage_data_list, csv_path)

        # Plot metrics
        if not args.no_plot:
            safe_name = model_label.replace(" ", "_").replace("(", "").replace(")", "").replace(".pth", "")
            plot_file = os.path.join(args.plots_dir, f"evaluation_{safe_name}.png")
            plot_single_model_metrics(results, metrics, model_label, plot_file)

    finally:
        env.close()


if __name__ == "__main__":
    main()
