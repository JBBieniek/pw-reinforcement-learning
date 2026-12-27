"""Compressed frame replay buffer with optional N-step accumulation and SumTree PER."""

from collections import deque
import math
import operator
import random
import zlib

import numpy as np


class NStepAccumulator:
    """Accumulate 1-step transitions into discounted n-step transitions with clean boundary flush."""

    def __init__(self, n_step=1, gamma=0.995):
        if isinstance(n_step, (bool, np.bool_)) or int(n_step) <= 0:
            raise ValueError("n_step must be a positive integer")
        if not math.isfinite(gamma) or not 0.0 <= float(gamma) <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self._queue = deque()

    def __len__(self):
        return len(self._queue)

    def reset(self):
        self._queue.clear()

    def _pop_oldest(self):
        total_reward = 0.0
        discount = 1.0
        final_next = None
        final_terminal = False
        for _, _, rew, nxt, term, _ in self._queue:
            total_reward += discount * float(rew)
            discount *= self.gamma
            final_next = nxt
            final_terminal = bool(term)
            if term:
                break
        state, action, _, _, _, wall_ext = self._queue.popleft()
        return (state, action, total_reward, final_next, final_terminal, wall_ext, discount)

    def add(self, state, action, reward, next_state, terminal, wall_extinction, *, episode_done=False):
        """Push one decision and return completed n-step transitions."""
        self._queue.append(
            (state, int(action), float(reward), next_state, bool(terminal), float(wall_extinction))
        )
        emitted = []
        if terminal or episode_done:
            while self._queue:
                emitted.append(self._pop_oldest())
        elif len(self._queue) >= self.n_step:
            emitted.append(self._pop_oldest())
        return emitted


class FrameReplayBuffer:
    """Losslessly compressed ring buffer supporting both uniform and SumTree PER sampling."""

    def __init__(self, capacity, *, per_alpha=0.0, per_eps=1e-6):
        if isinstance(capacity, (bool, np.bool_)):
            raise ValueError("replay capacity must be a positive integer")
        try:
            capacity = operator.index(capacity)
        except TypeError as error:
            raise ValueError("replay capacity must be a positive integer") from error
        if capacity <= 0:
            raise ValueError("replay capacity must be a positive integer")
        if not math.isfinite(per_alpha) or not 0.0 <= float(per_alpha) <= 1.0:
            raise ValueError("per_alpha must lie in [0, 1]")
        if not math.isfinite(per_eps) or float(per_eps) <= 0.0:
            raise ValueError("per_eps must be positive")

        self.capacity = capacity
        self.per_alpha = float(per_alpha)
        self.per_eps = float(per_eps)
        self.max_priority = 1.0
        self._tree = np.zeros(2 * capacity - 1, dtype=np.float64) if self.per_alpha > 0.0 else None

        self._records = [None] * capacity
        self._next = 0
        self._size = 0
        self._image_shape = None
        self._motion_shape = None
        self._recent_encoded = deque(maxlen=16)

    @property
    def maxlen(self):
        return self.capacity

    @property
    def prioritized(self):
        return self._tree is not None

    def __len__(self):
        return self._size

    def _validate_observation(self, observation):
        images, motion = observation
        if (
            not isinstance(images, np.ndarray)
            or images.dtype != np.uint8
            or images.ndim != 3
            or images.shape[0] != 6
            or not images.size
        ):
            raise ValueError("replay images must contain four uint8 frames and two masks")
        if (
            not isinstance(motion, np.ndarray)
            or motion.dtype != np.float32
            or motion.ndim != 1
            or not motion.size
            or not np.isfinite(motion).all()
        ):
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

    def _encode_observation(self, images, motion, extra_frame_candidates=(), extra_mask_candidates=(), extra_motion_candidates=()):
        motion_bytes = self._share(motion.tobytes(), extra_motion_candidates)
        for prev_img, prev_stored in reversed(self._recent_encoded):
            if np.array_equal(images, prev_img):
                p_frames, p_masks, p_motion = prev_stored
                if motion_bytes == p_motion:
                    return prev_stored
                return (p_frames, p_masks, self._share(motion_bytes, (p_motion,)))
            if np.array_equal(images[:3], prev_img[1:4]):
                p_frames, p_masks, p_motion = prev_stored
                new_frame = self._encode_frames(images[3:4], (*p_frames, *extra_frame_candidates))[0]
                frames = (*p_frames[1:], new_frame)
                masks = self._encode_masks(images[4:], (p_masks, *extra_mask_candidates))
                motion_bytes = self._share(motion_bytes, (p_motion, *extra_motion_candidates))
                stored = (frames, masks, motion_bytes)
                self._recent_encoded.append((images.copy(), stored))
                return stored

        frames = self._encode_frames(images[:4], extra_frame_candidates)
        masks = self._encode_masks(images[4:], extra_mask_candidates)
        stored = (frames, masks, motion_bytes)
        self._recent_encoded.append((images.copy(), stored))
        return stored

    def _tree_update(self, tree_idx, priority):
        change = float(priority) - self._tree[tree_idx]
        self._tree[tree_idx] = float(priority)
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self._tree[tree_idx] += change

    def _tree_get(self, target):
        idx = 0
        tree = self._tree
        n_tree = len(tree)
        while True:
            left = 2 * idx + 1
            if left >= n_tree:
                break
            right = left + 1
            if target <= tree[left] or tree[right] <= 0.0:
                idx = left
            else:
                target -= tree[left]
                idx = right
        slot = idx - (self.capacity - 1)
        return idx, float(tree[idx]), slot

    def append(self, transition):
        if len(transition) == 6:
            state, action, reward, next_state, terminal, wall_extinction = transition
            discount = None
        elif len(transition) == 7:
            state, action, reward, next_state, terminal, wall_extinction, discount = transition
            discount = float(discount)
            if not math.isfinite(discount) or discount < 0.0:
                raise ValueError("invalid replay discount")
        else:
            raise ValueError("transition must be a 6-tuple or 7-tuple")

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

        stored = self._encode_observation(images, motion)
        stored_next = self._encode_observation(
            next_images,
            next_motion,
            extra_frame_candidates=stored[0],
            extra_mask_candidates=(stored[1],),
            extra_motion_candidates=(stored[2],),
        )

        slot = self._next
        self._records[slot] = (stored, action, reward, stored_next, bool(terminal), wall_extinction, discount)
        if self._tree is not None:
            self._tree_update(slot + self.capacity - 1, self.max_priority ** self.per_alpha)

        self._next = (slot + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._image_shape = images.shape
        self._motion_shape = motion.shape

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

    def _decode_slot(self, slot):
        state, action, reward, next_state, terminal, wall_extinction, discount = self._records[slot]
        cache = {}
        decoded = (
            self._decode(state, cache),
            action,
            reward,
            self._decode(next_state, cache),
            terminal,
            wall_extinction,
        )
        return decoded if discount is None else (*decoded, discount)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError("replay index out of range")
        slot = (self._next - self._size + index) % self.capacity
        return self._decode_slot(slot)

    def sample(self, batch_size):
        """Return independent transitions chosen uniformly without replacement."""
        return [self[index] for index in random.sample(range(self._size), batch_size)]

    def sample_batch(self, batch_size, beta=0.4):
        """Sample transitions and return `(tree_indices, transitions, is_weights_np)`."""
        if not self.prioritized:
            batch = self.sample(batch_size)
            return None, batch, np.ones(batch_size, dtype=np.float32)

        total = float(self._tree[0])
        if total <= 0.0 or self._size < batch_size:
            raise ValueError("Replay buffer has insufficient transitions or zero total priority")

        segment = total / batch_size
        indices = []
        priorities = []
        batch = []
        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            target = random.uniform(low, high)
            tree_idx, priority, slot = self._tree_get(target)
            while self._records[slot] is None:
                target = random.uniform(0.0, total)
                tree_idx, priority, slot = self._tree_get(target)
            indices.append(tree_idx)
            priorities.append(max(priority, self.per_eps))
            batch.append(self._decode_slot(slot))

        probs = np.asarray(priorities, dtype=np.float64) / total
        weights = (self._size * probs) ** (-float(beta))
        weights = (weights / weights.max()).astype(np.float32)
        return indices, batch, weights

    def update_priorities(self, indices, td_errors):
        """Update SumTree leaf priorities from absolute TD errors."""
        if not self.prioritized or indices is None:
            return
        for tree_idx, err in zip(indices, td_errors):
            val = abs(float(err)) + self.per_eps
            self._tree_update(tree_idx, val ** self.per_alpha)
            if val > self.max_priority:
                self.max_priority = val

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
