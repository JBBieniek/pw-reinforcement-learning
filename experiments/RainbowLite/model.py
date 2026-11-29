"""Dueling CNN for Rainbow-Lite on 4x84x84 grayscale Atari frames."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn


def configure(device):
    """Configure deterministic PyTorch settings for CPU or CUDA."""
    torch.set_num_threads(2 if torch.device(device).type == "cuda" else 1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class DuelingNetwork(nn.Module):
    """Dueling Q-network splitting value V(s) and advantage A(s, a) heads."""

    def __init__(self, n_actions=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 64, 3),
            nn.LeakyReLU(0.01),
            nn.Flatten(),
        )
        self.value = nn.Sequential(
            nn.Linear(3136, 512),
            nn.LeakyReLU(0.01),
            nn.Linear(512, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(3136, 512),
            nn.LeakyReLU(0.01),
            nn.Linear(512, n_actions),
        )

    def forward(self, images):
        features = self.conv(images.float() / 255.0)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))
