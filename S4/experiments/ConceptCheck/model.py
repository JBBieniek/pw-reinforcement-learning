"""Four-layer visual network with a separate ball-motion input."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn

if __package__:
    from .motion import BRICK_DIM, MOTION_DIM, PHYSICS_DIM
else:
    from motion import BRICK_DIM, MOTION_DIM, PHYSICS_DIM


def configure(device):
    torch.set_num_threads(2 if torch.device(device).type == "cuda" else 1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def auxiliary_branch(dim):
    # Preserve the baseline training RNG and start with zero contribution to Q.
    with torch.random.fork_rng(devices=[]):
        branch = nn.Sequential(nn.Linear(dim, 64), nn.LeakyReLU(0.01),
                               nn.Linear(64, 512, bias=False))
        nn.init.zeros_(branch[-1].weight)
    return branch


class Network(nn.Module):
    def __init__(self, *, brick_map=False, extra_physics=False, dueling=False):
        super().__init__()
        self.dueling = bool(dueling)
        self.conv = nn.Sequential(
            nn.Conv2d(6, 48, 8, stride=4), nn.LeakyReLU(0.01),
            nn.Conv2d(48, 96, 4, stride=2), nn.LeakyReLU(0.01),
            nn.Conv2d(96, 96, 3), nn.LeakyReLU(0.01),
            nn.Conv2d(96, 96, 3, padding=1), nn.LeakyReLU(0.01),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(96 * 7 * 7, 512), nn.LeakyReLU(0.01), nn.Linear(512, 4))
        self.motion = nn.Sequential(
            nn.Linear(MOTION_DIM, 64), nn.LeakyReLU(0.01),
            nn.Linear(64, 64), nn.LeakyReLU(0.01),
            nn.Linear(64, 512, bias=False),
        )
        nn.init.zeros_(self.motion[-1].weight)
        self.physics = auxiliary_branch(PHYSICS_DIM) if extra_physics else None
        self.bricks = auxiliary_branch(BRICK_DIM) if brick_map else None
        if self.dueling:
            with torch.random.fork_rng(devices=[]):
                self.value = nn.Linear(512, 1)
        else:
            self.value = None
        self.feature_dim = MOTION_DIM + PHYSICS_DIM * extra_physics + BRICK_DIM * brick_map

    def forward(self, images, motion=None):
        if motion is None:
            images, motion = images
        if motion.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {motion.shape[-1]}")
        hidden = self.fc[0](self.conv(images.float() / 255.0)) + self.motion(motion[:, :MOTION_DIM])
        if self.physics is not None:
            hidden = hidden + self.physics(motion[:, MOTION_DIM:MOTION_DIM + PHYSICS_DIM])
        if self.bricks is not None:
            hidden = hidden + self.bricks(motion[:, -BRICK_DIM:])
        activated = self.fc[1](hidden)
        out = self.fc[2](activated)
        if self.value is not None:
            val = self.value(activated)
            return val + (out - out.mean(dim=1, keepdim=True))
        return out
