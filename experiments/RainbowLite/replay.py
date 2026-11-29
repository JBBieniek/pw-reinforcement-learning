"""Prioritized Experience Replay (SumTree) and N-step return buffer for Rainbow-Lite."""

from collections import deque
import random
import numpy as np


class SumTree:
    """Binary segment tree for O(log N) prioritized sampling and updates."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)
        self.data = [None] * self.capacity
        self.write_pos = 0
        self.size = 0

    @property
    def total(self):
        return float(self.tree[0])

    def add(self, priority, item):
        tree_idx = self.write_pos + self.capacity - 1
        self.data[self.write_pos] = item
        self.update(tree_idx, priority)
        self.write_pos = (self.write_pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def update(self, tree_idx, priority):
        change = float(priority) - self.tree[tree_idx]
        self.tree[tree_idx] = float(priority)
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get(self, target):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if target <= self.tree[left] or self.tree[right] <= 0.0:
                idx = left
            else:
                target -= self.tree[left]
                idx = right
        data_idx = idx - (self.capacity - 1)
        return idx, float(self.tree[idx]), self.data[data_idx]


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay with importance-sampling weights."""

    def __init__(self, capacity, alpha=0.5, eps=1e-6):
        self.tree = SumTree(capacity)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.max_priority = 1.0

    def __len__(self):
        return self.tree.size

    def add(self, transition):
        self.tree.add(self.max_priority ** self.alpha, transition)

    def sample(self, batch_size, beta=0.4):
        total = self.tree.total
        if total <= 0.0 or len(self) < batch_size:
            raise ValueError("Replay buffer has insufficient transitions or zero total priority")

        segment = total / batch_size
        indices = []
        priorities = []
        batch = []

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            target = random.uniform(low, high)
            idx, priority, item = self.tree.get(target)
            # Guard against rare uninitialized leaf if float rounding lands on an empty slot
            while item is None:
                target = random.uniform(0.0, total)
                idx, priority, item = self.tree.get(target)
            indices.append(idx)
            priorities.append(max(priority, self.eps))
            batch.append(item)

        probs = np.asarray(priorities, dtype=np.float64) / total
        weights = (len(self) * probs) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)
        return indices, batch, weights

    def update_priorities(self, indices, td_errors):
        for idx, error in zip(indices, td_errors):
            priority = (abs(float(error)) + self.eps) ** self.alpha
            self.tree.update(idx, priority)
            if abs(float(error)) + self.eps > self.max_priority:
                self.max_priority = abs(float(error)) + self.eps


class NStepBuffer:
    """Accumulates up to n transitions into discounted n-step transitions."""

    def __init__(self, n_step=3, gamma=0.99):
        if n_step <= 0:
            raise ValueError("n_step must be positive")
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.buffer = deque()

    def _pop_oldest(self):
        discounted_reward = 0.0
        discount = 1.0
        final_next_state = None
        final_terminal = False

        for _, _, reward, next_state, terminal in self.buffer:
            discounted_reward += discount * float(reward)
            discount *= self.gamma
            final_next_state = next_state
            final_terminal = bool(terminal)
            if terminal:
                break

        state, action, _, _, _ = self.buffer.popleft()
        return (state, action, discounted_reward, final_next_state, final_terminal, discount)

    def add(self, state, action, reward, next_state, terminal, episode_done=False):
        """Push one step; return a list of completed n-step transitions."""
        self.buffer.append((state, action, float(reward), next_state, bool(terminal)))
        completed = []
        if terminal or episode_done:
            while self.buffer:
                completed.append(self._pop_oldest())
        elif len(self.buffer) >= self.n_step:
            completed.append(self._pop_oldest())
        return completed

    def reset(self):
        self.buffer.clear()
