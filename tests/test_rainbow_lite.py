"""Unit tests for Rainbow-Lite (Dueling, N-step, PER, rewards, and training)."""

import unittest
import numpy as np
import torch
from torch import nn

from experiments.RainbowLite.model import DuelingNetwork
from experiments.RainbowLite.replay import NStepBuffer, PrioritizedReplayBuffer
from experiments.RainbowLite.rewards import extra_reward
from experiments.RainbowLite.train import compute_targets, train_step


class RainbowLiteTests(unittest.TestCase):
    def test_dueling_network_shape_and_advantage_centering(self):
        net = DuelingNetwork(n_actions=4)
        obs = torch.zeros((2, 4, 84, 84), dtype=torch.uint8)
        with torch.no_grad():
            features = net.conv(obs.float() / 255.0)
            v = net.value(features)
            q = net(obs)
        self.assertEqual(q.shape, (2, 4))
        torch.testing.assert_close(q.mean(dim=1, keepdim=True), v)

    def test_nstep_buffer_discounting_and_terminal_flush(self):
        buf = NStepBuffer(n_step=3, gamma=0.5)
        s = [np.full((4, 84, 84), i, dtype=np.uint8) for i in range(6)]

        self.assertEqual(buf.add(s[0], 0, 1.0, s[1], False), [])
        self.assertEqual(buf.add(s[1], 1, 2.0, s[2], False), [])

        # 3rd step completes 3-step transition for s[0]: 1 + 0.5*2 + 0.25*4 = 3.0
        out = buf.add(s[2], 2, 4.0, s[3], False)
        self.assertEqual(len(out), 1)
        st, act, rew, nxt, term, disc = out[0]
        self.assertEqual(act, 0)
        self.assertAlmostEqual(rew, 3.0)
        self.assertFalse(term)
        self.assertAlmostEqual(disc, 0.125)
        self.assertEqual(int(nxt[0, 0, 0]), 3)

        # Terminal at next step flushes remaining transitions (s[1], s[2], s[3])
        flushed = buf.add(s[3], 3, 8.0, s[4], True)
        self.assertEqual(len(flushed), 3)
        # s[1] -> s[2] -> s[3] -> s[4] (3 steps, terminal=True)
        self.assertAlmostEqual(flushed[0][2], 2.0 + 0.5 * 4.0 + 0.25 * 8.0)
        self.assertTrue(flushed[0][4])
        # s[2] -> s[3] -> s[4] (2 steps, terminal=True)
        self.assertAlmostEqual(flushed[1][2], 4.0 + 0.5 * 8.0)
        self.assertAlmostEqual(flushed[1][5], 0.25)
        self.assertTrue(flushed[1][4])
        # s[3] -> s[4] (1 step, terminal=True)
        self.assertAlmostEqual(flushed[2][2], 8.0)
        self.assertAlmostEqual(flushed[2][5], 0.5)
        self.assertTrue(flushed[2][4])

    def test_per_sampling_weights_and_priority_update(self):
        per = PrioritizedReplayBuffer(capacity=16, alpha=0.5, eps=1e-6)
        s = np.zeros((4, 84, 84), dtype=np.uint8)
        for i in range(10):
            per.add((s, i % 4, float(i), s, False, 0.99**3))
        self.assertEqual(len(per), 10)

        indices, batch, weights = per.sample(4, beta=0.4)
        self.assertEqual(len(indices), 4)
        self.assertEqual(len(batch), 4)
        self.assertEqual(weights.shape, (4,))
        self.assertTrue(np.all(weights > 0.0))
        self.assertAlmostEqual(float(weights.max()), 1.0, places=5)

        per.update_priorities(indices, np.array([10.0, 0.1, 2.0, 0.5]))

    def test_compute_targets_double_dqn_and_train_step(self):
        policy = DuelingNetwork()
        target = DuelingNetwork()
        target.load_state_dict(policy.state_dict())
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)

        per = PrioritizedReplayBuffer(capacity=16, alpha=0.5)
        s = np.zeros((4, 84, 84), dtype=np.uint8)
        for i in range(8):
            per.add((s, i % 4, 1.0, s, i == 7, 0.99**3))

        cfg = {"batch_size": 4}
        loss, grad_norm, q_std, states = train_step(policy, target, optimizer, per, cfg, beta=0.4, device="cpu")
        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(grad_norm, 0.0)
        self.assertEqual(states.shape, (4, 4, 84, 84))

        p_lin, t_lin = nn.Linear(1, 2), nn.Linear(1, 2)
        with torch.no_grad():
            p_lin.weight.zero_()
            t_lin.weight.zero_()
            p_lin.bias.copy_(torch.tensor([9.0, 2.0]))
            t_lin.bias.copy_(torch.tensor([1.0, 4.0]))
        st = torch.zeros(2, 1)
        rew = torch.tensor([[2.0], [3.0]])
        term = torch.tensor([[False], [True]])
        disc = torch.tensor([[0.5], [0.5]])
        ddqn = compute_targets(p_lin, t_lin, st, rew, term, disc)
        torch.testing.assert_close(ddqn, torch.tensor([[2.5], [3.0]]))

    def test_combined_reward_variant(self):
        val = extra_reward("combined", native_bonus=1.0, phi=0.5, next_phi=1.0, terminal=False, gamma=0.99)
        self.assertAlmostEqual(val, 0.05 * 1.0 + 0.03 * (0.99 * 1.0 - 0.5))
        term_val = extra_reward("combined", native_bonus=0.0, phi=0.5, next_phi=1.0, terminal=True, gamma=0.99)
        self.assertAlmostEqual(term_val, -0.03 * 0.5)


if __name__ == "__main__":
    unittest.main()
