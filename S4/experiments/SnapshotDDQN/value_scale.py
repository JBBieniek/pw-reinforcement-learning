"""Value scale shift across wall extinction for Double DQN.

Combines two toggleable mechanisms when `value_scale` is active:
1. Strictly monotonic invertible Bellman rescaling `h(x)` / `h_inv(y)` (Pohlen et al., 2018)
   so large full-wall / tunnel Q-values do not drown out small sparse-wall Q-value differences,
   while preserving `argmax_a Q(s, a)` identically for unmodified evaluation/play scripts.
2. Wall-extinction reward & TD-loss balancing so scarce high-extinction bricks and late-wall
   survival decisions maintain strong gradient signal as the wall disappears.
"""

import torch


def scale_value(x, eps=0.01):
    """Apply invertible signed-sqrt compression `h(x) = sign(x)*(sqrt(|x| + 1) - 1) + eps * x`."""
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1.0) - 1.0) + float(eps) * x


def unscale_value(y, eps=0.01):
    """Exact analytical inverse `h^{-1}(y)` of `scale_value` for `eps >= 0`."""
    eps = float(eps)
    abs_y = torch.abs(y)
    if eps == 0.0:
        return torch.sign(y) * ((abs_y + 1.0) ** 2 - 1.0)
    root = (torch.sqrt(1.0 + 4.0 * eps * (abs_y + 1.0 + eps)) - 1.0) / (2.0 * eps)
    return torch.sign(y) * (root * root - 1.0)


def shape_extinction_reward(
    raw_reward,
    aux_reward,
    wall_extinction,
    *,
    enabled=True,
    extinction_reward_scale=1.0,
):
    """Scale raw brick reward by `(1 + alpha * wall_extinction)` without altering potential shaping.

    Zero-point bounces remain zero (`0 * factor == 0`), avoiding bounce-farming, while sparse
    end-of-wall bricks scale up smoothly as `wall_extinction -> 1.0`.
    """
    raw = float(raw_reward)
    aux = float(aux_reward)
    if not enabled or extinction_reward_scale == 0.0:
        return raw + aux
    ext = max(0.0, min(1.0, float(wall_extinction)))
    return raw * (1.0 + float(extinction_reward_scale) * ext) + aux


def extinction_loss_weights(wall_extinctions, *, enabled=True, extinction_loss_scale=1.0):
    """Compute mean-normalized elementwise loss weights `1 + beta * wall_extinction`."""
    if not enabled or extinction_loss_scale == 0.0:
        return torch.ones_like(wall_extinctions, dtype=torch.float32)
    ext = torch.clamp(wall_extinctions.float(), 0.0, 1.0)
    weights = 1.0 + float(extinction_loss_scale) * ext
    mean_weight = weights.mean()
    if float(mean_weight) > 0.0:
        weights = weights / mean_weight
    return weights


@torch.no_grad()
def compute_targets(
    policy,
    target,
    next_states,
    rewards,
    terminal,
    gamma,
    algorithm="double-dqn",
    *,
    value_scale=True,
    value_scale_eps=0.01,
):
    """Compute DQN / Double-DQN Bellman targets in standard or rescaled value space."""
    next_q_scaled = target(next_states)
    if algorithm == "double-dqn":
        best_actions = policy(next_states).argmax(1, keepdim=True)
        chosen_next = next_q_scaled.gather(1, best_actions)
    elif algorithm == "dqn":
        chosen_next = next_q_scaled.max(1, keepdim=True).values
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    not_terminal = (~terminal).float()
    if not value_scale:
        return rewards + float(gamma) * not_terminal * chosen_next

    next_q_true = unscale_value(chosen_next, eps=value_scale_eps)
    target_true = rewards + float(gamma) * not_terminal * next_q_true
    return scale_value(target_true, eps=value_scale_eps)
