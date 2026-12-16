"""Uniform replay with lossless compression of shared frames, masks, and motion inputs."""

import math
import operator
import random
import zlib

import numpy as np


class FrameReplayBuffer:
    """Store the latest transitions in a fixed-size ring and sample uniformly."""

    def __init__(self, capacity):
        if isinstance(capacity, (bool, np.bool_)):
            raise ValueError("replay capacity must be a positive integer")
        try:
            capacity = operator.index(capacity)
        except TypeError as error:
            raise ValueError("replay capacity must be a positive integer") from error
        if capacity <= 0:
            raise ValueError("replay capacity must be a positive integer")
        self.capacity = capacity
        self._records = [None] * capacity
        self._next = 0
        self._size = 0
        self._image_shape = None
        self._motion_shape = None
        self._previous_next_images = None
        self._previous_next = None

    @property
    def maxlen(self):
        return self.capacity

    def __len__(self):
        return self._size

    def _validate_observation(self, observation):
        images, motion = observation
        if (not isinstance(images, np.ndarray) or images.dtype != np.uint8
                or images.ndim != 3 or images.shape[0] != 6 or not images.size):
            raise ValueError("replay images must contain four uint8 frames and two masks")
        if (not isinstance(motion, np.ndarray) or motion.dtype != np.float32
                or motion.ndim != 1 or not motion.size or not np.isfinite(motion).all()):
            raise ValueError("replay motion features must be a finite float32 vector")
        if self._image_shape is not None and images.shape != self._image_shape:
            raise ValueError("image shape differs from this replay buffer")
        if self._motion_shape is not None and motion.shape != self._motion_shape:
            raise ValueError("motion shape differs from this replay buffer")
        return images, motion

    @staticmethod
    def _share(payload, candidates):
        return next((candidate for candidate in candidates if candidate == payload), payload)

    @classmethod
    def _encode_frames(cls, frames, candidates=()):
        compressed = []
        for image in frames:
            payload = zlib.compress(image.tobytes(), level=1)
            compressed.append(cls._share(payload, (*candidates, *compressed)))
        return tuple(compressed)

    @classmethod
    def _encode_masks(cls, masks, candidates=()):
        if np.any((masks != 0) & (masks != 255)):
            raise ValueError("replay masks must contain only 0 and 255")
        payload = zlib.compress(np.packbits(masks).tobytes(), level=1)
        return cls._share(payload, candidates)

    def append(self, transition):
        state, action, reward, next_state, terminal, wall_extinction = transition
        images, motion = self._validate_observation(state)
        next_images, next_motion = self._validate_observation(next_state)
        if images.shape != next_images.shape or motion.shape != next_motion.shape:
            raise ValueError("state and next state must use the same observation shapes")
        if isinstance(action, (bool, np.bool_)):
            raise ValueError("invalid replay action")
        action = operator.index(action)
        reward, wall_extinction = float(reward), float(wall_extinction)
        if action < 0 or not math.isfinite(reward):
            raise ValueError("invalid replay action or reward")
        if not isinstance(terminal, (bool, np.bool_)) or not 0 <= wall_extinction <= 1:
            raise ValueError("invalid terminal flag or wall extinction")

        previous = self._previous_next
        motion_bytes = motion.tobytes()
        if previous is not None:
            motion_bytes = self._share(motion_bytes, (previous[2],))
        if previous is not None and np.array_equal(images, self._previous_next_images):
            frames, masks, _ = previous
            stored = previous if motion_bytes is previous[2] else (frames, masks, motion_bytes)
        else:
            frames = self._encode_frames(images[:4])
            masks = self._encode_masks(images[4:])
            stored = (frames, masks, motion_bytes)

        # A regular step shifts the stack, while a snapshot boundary may change all planes.
        if np.array_equal(next_images[:3], images[1:4]):
            new_frame = self._encode_frames(next_images[3:4], frames)[0]
            next_frames = (*frames[1:], new_frame)
        else:
            next_frames = self._encode_frames(next_images[:4], frames)
        next_masks = self._encode_masks(next_images[4:], (masks,))
        next_motion_bytes = self._share(next_motion.tobytes(), (motion_bytes,))
        stored_next = (next_frames, next_masks, next_motion_bytes)

        self._records[self._next] = (stored, action, reward, stored_next, bool(terminal), wall_extinction)
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._image_shape = images.shape
        self._motion_shape = motion.shape
        self._previous_next_images = next_images.copy()
        self._previous_next = stored_next

    def _decode(self, observation, cache):
        frames, masks, motion = observation
        images = np.empty(self._image_shape, dtype=np.uint8)
        for index, frame in enumerate(frames):
            raster = cache.get(frame)
            if raster is None:
                raster = np.frombuffer(zlib.decompress(frame), dtype=np.uint8).reshape(images.shape[1:])
                cache[frame] = raster
            images[index] = raster
        packed = np.frombuffer(zlib.decompress(masks), dtype=np.uint8)
        mask_values = np.unpackbits(packed, count=images[4:].size).reshape(images[4:].shape)
        np.multiply(mask_values, 255, out=images[4:])
        features = np.frombuffer(motion, dtype=np.float32).reshape(self._motion_shape).copy()
        return images, features

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError("replay index out of range")
        slot = (self._next - self._size + index) % self.capacity
        state, action, reward, next_state, terminal, wall_extinction = self._records[slot]
        cache = {}
        return (self._decode(state, cache), action, reward, self._decode(next_state, cache),
                terminal, wall_extinction)

    def sample(self, batch_size):
        """Return independent transitions chosen uniformly without replacement."""
        return [self[index] for index in random.sample(range(self._size), batch_size)]

    @property
    def stored_frame_bytes(self):
        """Report unique compressed payload bytes, excluding Python container overhead."""
        payloads = {}
        for record in self._records:
            if record is None:
                continue
            for frames, masks, motion in (record[0], record[3]):
                for payload in (*frames, masks, motion):
                    payloads[id(payload)] = payload
        return sum(map(len, payloads.values()))
