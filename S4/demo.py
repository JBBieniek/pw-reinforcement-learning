"""Play one Breakout game with Snapshot 1–4. Press Q or Escape to stop."""
import argparse
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from experiments.ConceptCheck.evaluate import Serve
from experiments.ConceptCheck.masks import visual_masks
from experiments.ConceptCheck.model import Network, configure
from experiments.ConceptCheck.motion import motion_observation
from experiments.ConceptCheck.rewards import make_env


class ImagePolicy(nn.Module):
    """S1 sees four frames. S2 adds masks and uses the deeper S3/S4 image branch."""

    def __init__(self, snapshot):
        super().__init__()
        if snapshot == 2:
            base = Network()
            self.conv, self.fc = base.conv, base.fc
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(4, 32, 8, stride=4), nn.LeakyReLU(.01),
                nn.Conv2d(32, 64, 4, stride=2), nn.LeakyReLU(.01),
                nn.Conv2d(64, 64, 3), nn.LeakyReLU(.01), nn.Flatten(),
            )
            self.fc = nn.Sequential(nn.Linear(3136, 512), nn.LeakyReLU(.01), nn.Linear(512, 4))

    def forward(self, images):
        return self.fc(self.conv(images.float() / 255))


def observation(snapshot, env, state, features):
    if snapshot == 1:
        return (np.asarray(state),)
    if snapshot == 2:
        return (visual_masks(env, state),)
    return motion_observation(env, state, **features)


class Display(gym.Wrapper):
    """Show all four native frames of each decision, without extra emulator steps."""

    def __init__(self, env, title):
        super().__init__(env)
        import cv2
        self.cv, self.title = cv2, title
        self.deadline = time.perf_counter()

    def step(self, action):
        result = self.env.step(action)
        cv = self.cv
        frame = cv.cvtColor(result[0], cv.COLOR_RGB2BGR)
        cv.imshow(self.title, cv.resize(frame, (480, 630), interpolation=cv.INTER_NEAREST))
        now = time.perf_counter()
        self.deadline = max(now, self.deadline + 1/60)
        key = cv.waitKey(max(1, round(1000 * (self.deadline - now)))) & 255
        if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(self.title, cv.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt
        return result

    def close(self):
        self.cv.destroyAllWindows()
        super().close()


@torch.inference_mode()
def play(args):
    configure("cpu")
    version = args.snapshot
    filename = "full.pt" if version == 4 else f"s{version}.pt"
    path = args.model or Path(__file__).resolve().parent / "weights" / filename
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {})
    features = dict(
        brick_map=cfg.get("brick_map", version == 4),
        extra_physics=cfg.get("extra_physics", version == 4),
    )
    dueling = bool(cfg.get("dueling", "value.weight" in saved.get("policy_net", {})))
    model = ImagePolicy(version) if (version <= 2 and not args.model) else Network(**features, dueling=dueling)
    model.load_state_dict(saved["policy_net"])
    model.eval()
    env = make_env("raw", mode=args.mode, difficulty=args.difficulty, frame_skip=4, sticky=.25, gamma=.995)
    score, steps = 0, 0
    try:
        env.action_space.seed(args.seed)
        state, info = env.reset(seed=args.seed)
        if not args.no_window:
            signals = env.get_wrapper_attr("signals")
            signals.env = Display(signals.env, f"Breakout | S{version} | mode {args.mode} | difficulty {args.difficulty}")
        serve = Serve()
        for _ in range(27000):
            if serve.pending:
                action = 1  # FIRE at the start of a life, as in evaluation.
            else:
                inputs = observation(version, env, state, features)
                tensors = [torch.from_numpy(x).unsqueeze(0) for x in inputs]
                action = int(model(*tensors).argmax(1).item())
            lives = info["lives"]
            state, reward, terminated, truncated, info = env.step(action)
            lost_life = info["lives"] < lives
            if version == 4:
                serve.update(env, lost_life)  # S4 retries FIRE if the ball is still absent.
            else:
                serve.pending = lost_life
            steps += 1
            score += reward
            if terminated or truncated:
                break
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        env.close()
    print(f"Score: {score:g} | Decisions: {steps} | Seed: {args.seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--model", type=Path, help="Override the selected weights with a policy export")
    parser.add_argument("--mode", type=int, choices=(0, 4, 12, 32, 36, 44), default=0)
    parser.add_argument("--difficulty", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=1847319063)
    parser.add_argument("--no-window", action="store_true", help="Run at full speed without opening a window")
    play(parser.parse_args())
