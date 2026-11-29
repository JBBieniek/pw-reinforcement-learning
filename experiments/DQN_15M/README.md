# DQN 15 Million Steps Experiment (Atari Breakout)

This experiment trains a Deep Q-Network (DQN) agent on Atari Breakout (`ALE/Breakout-v5`) for **15,000,000 steps** with automatic checkpointing at designated training milestones.

## Overview

- **Environment**: `ALE/Breakout-v5` (grayscale 84x84, 4-frame stack, standard Atari preprocessing)
- **Total Steps**: 15,000,000 steps
- **Checkpoint Stages**: Checkpoints are saved inside `models/` at:
  - `models/dqn_1M.pth` (1,000,000 steps)
  - `models/dqn_2M.pth` (2,000,000 steps)
  - `models/dqn_4M.pth` (4,000,000 steps)
  - `models/dqn_7M.pth` (7,000,000 steps)
  - `models/dqn_10M.pth` (10,000,000 steps)
  - `models/dqn_15M.pth` (15,000,000 steps)
  - `models/dqn_final.pth` (final weights upon completion)
  - `models/dqn_latest.pth` (periodic snapshot for resuming)

---

## Directory Structure

```
experiments/DQN_15M/
├── models/                     # Checkpoints folder (1M, 2M, 4M, 7M, 10M, 15M)
│   └── .gitkeep
├── neural_network.py           # Breakout CNN architecture & Atari environment wrapper
├── train.py                    # DQN training script with milestone checkpointing
├── test.py                     # Evaluation script (single stage or all-stages comparison)
├── run_agent.py                # Visual playback script to watch trained agent play
├── run_random_agent.py         # Baseline random agent playback
└── README.md                   # Experiment documentation
```

---

## Usage

### 1. Training

Run training with default settings (15M steps, checkpoints at 1M, 2M, 4M, 7M, 10M, 15M):

```bash
python experiments/DQN_15M/train.py
```

#### Custom Hyperparameters
```bash
python experiments/DQN_15M/train.py \
  --steps 15000000 \
  --checkpoint-stages 1000000 2000000 4000000 7000000 10000000 15000000 \
  --batch-size 32 \
  --lr 1e-4 \
  --buffer-capacity 100000 \
  --min-replay-size 10000 \
  --epsilon-decay-steps 1000000 \
  --models-dir experiments/DQN_15M/models
```

#### Stopping and Resuming Training

You can stop training at any point safely:
1. **To Stop**: Press `Ctrl + C` in the terminal.
   - The training loop catches the interrupt and immediately saves the exact state (network weights, target network, optimizer state, step count, and exploration rate $\epsilon$) to both `models/dqn_interrupted.pth` and `models/dqn_latest.pth`.
   - Even if the machine suddenly shuts down or crashes, a snapshot is automatically saved every 50,000 steps to `models/dqn_latest.pth`.
2. **To Continue**: Simply run:
   ```bash
   python experiments/DQN_15M/train.py --resume
   ```
   Without any arguments, `--resume` will automatically detect your latest saved checkpoint and resume training from the exact step and $\epsilon$ value where you left off.
3. **Resume from a specific stage**:
   ```bash
   python experiments/DQN_15M/train.py --resume experiments/DQN_15M/models/dqn_4M.pth
   ```

---

### 2. Evaluation & Performance Metrics

The test script measures performance across 20 runs of standard game mode (`mode=0`, `difficulty=0`):
- **Average Points**: Mean score achieved by the agent across the runs.
- **Relative Stability**: Standard deviation divided by mean of points achieved ($\sigma / \mu$, coefficient of variation). Lower values indicate more consistent gameplay.
- **Platform (Paddle) Hits**: Average and standard deviation of ball bounces off the paddle, tracked accurately via Atari RAM collision dynamics.
- **Visual Plots**: Generates a 4-panel visual report saved into `plots/`.

#### Run 20 Evaluation Runs on Default / Latest Model
```bash
python experiments/DQN_15M/test.py
# or using the convenience entry point:
python experiments/DQN_15M/evaluate_metrics.py
```

#### Evaluate a Specific Milestone Checkpoint
```bash
python experiments/DQN_15M/test.py --stage 1M
python experiments/DQN_15M/test.py --stage 7M
python experiments/DQN_15M/test.py --stage 15M
```

Or pass an explicit path:
```bash
python experiments/DQN_15M/test.py --model-path experiments/DQN_15M/models/dqn_10M.pth --runs 20
```

#### Compare All Checkpoint Stages Side-by-Side
```bash
python experiments/DQN_15M/test.py --all-stages --runs 20
```
This evaluates all stages (`1M`, `2M`, `4M`, `7M`, `10M`, `15M`), outputs a comparative markdown/terminal table, and generates a comparative progression plot `plots/stages_comparison.png`.

---

### 3. Visual Playback (Render Mode)

Watch the agent play Breakout with live rendering:

```bash
# Automatically picks the latest stage available in models/
python experiments/DQN_15M/run_agent.py

# Or watch a specific stage:
python experiments/DQN_15M/run_agent.py --stage 4M
```

To compare against the random baseline:
```bash
python experiments/DQN_15M/run_random_agent.py
```

