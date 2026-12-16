"""Preserve the visible objects associated with each snapshot's image stack."""

from dataclasses import dataclass
import numpy as np

from experiments.ConceptCheck.masks import observed_objects

if __package__:
    from .snapshots import EnvSnapshot, SnapshotEnvWrapper
else:
    from snapshots import EnvSnapshot, SnapshotEnvWrapper


@dataclass
class MaskedSnapshot(EnvSnapshot):
    mask_objects: tuple
    rgb: np.ndarray


class MaskedSnapshotEnv(SnapshotEnvWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_objects = self.snapshot_frame = None

    def capture_snapshot(self):
        snapshot = super().capture_snapshot()
        return MaskedSnapshot(**vars(snapshot), mask_objects=observed_objects(self),
                              rgb=self._latest_native_frame.copy())

    def restore_snapshot(self, snapshot, source="snapshot"):
        state, info = super().restore_snapshot(snapshot, source)
        self.mask_objects = snapshot.mask_objects
        # ALE may still expose the previous game's framebuffer until the next step.
        self._latest_native_frame = self.snapshot_frame = snapshot.rgb.copy()
        return state, info

    def reset(self, **kwargs):
        self.mask_objects = self.snapshot_frame = None
        return super().reset(**kwargs)

    def step(self, action):
        self.mask_objects = self.snapshot_frame = None
        return super().step(action)
