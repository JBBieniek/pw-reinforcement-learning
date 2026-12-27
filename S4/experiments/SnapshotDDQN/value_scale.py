"""Value scale shift, n-step discounting, and Munchausen Bellman targets for Double DQN.

Combines toggleable RL and value-normalization mechanisms:
1. Strictly monotonic invertible Bellman rescaling `h(x)` / `h_inv(y)` (Pohlen et al., 2018)
   so large full-wall / tunnel Q-values do not drown out small sparse-wall Q-value differences,
   while preserving `argmax_a Q(s, a)` identically for unmodified evaluation/play scripts.
2. Wall-extinction reward & TD-loss balancing so scarce high-extinction bricks and late-wall
   survival decisions maintain strong gradient signal as the wall disappears.
3. N-step discounting (`discounts = gamma**k`) and Munchausen RL soft log-policy Bellman targets
   (Vieillard et al., 2020) computed consistently in true unscaled Q-value units.
"""

import torch
from torch.nn import functional as F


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


def _stable_scaled_log_policy(q_true, tau):
    """Return `(pi, tau * log_pi)` with safe logit clamping so `pi * log_pi` is always finite."""
    tau = float(tau)
    if tau <= 0.0:
        raise ValueError("munchausen_tau must be positive")
    shifted = (q_true - q_true.max(dim=1, keepdim=True).values) / tau
    shifted = torch.clamp(shifted, min=-50.0, max=0.0)
    log_pi = F.log_softmax(shifted, dim=1)
    pi = torch.exp(log_pi)
    return pi, tau * log_pi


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
    discounts=None,
    munchausen=False,
    states=None,
    actions=None,
    munchausen_alpha=0.90,
    munchausen_tau=0.03,
    munchausen_clip=-1.0,
):
    """Compute 1-step or n-step DQN / Double-DQN / Munchausen-DDQN Bellman targets."""
    discount_t = discounts if discounts is not None else float(gamma)
    not_terminal = (~terminal).float()
    next_q_raw = target(next_states)

    if not munchausen:
        if algorithm == "double-dqn":
            best_actions = policy(next_states).argmax(1, keepdim=True)
            chosen_next = next_q_raw.gather(1, best_actions)
        elif algorithm == "dqn":
            chosen_next = next_q_raw.max(1, keepdim=True).values
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        if not value_scale:
            return rewards + discount_t * not_terminal * chosen_next

        next_q_true = unscale_value(chosen_next, eps=value_scale_eps)
        target_true = rewards + discount_t * not_terminal * next_q_true
        return scale_value(target_true, eps=value_scale_eps)

    if states is None or actions is None:
        raise ValueError("Munchausen targets require current `states` and `actions`")

    to_true = (lambda q: unscale_value(q, eps=value_scale_eps)) if value_scale else (lambda q: q)
    curr_q_tar = to_true(target(states))
    next_q_tar = to_true(next_q_raw)

    _, curr_tau_log_pi = _stable_scaled_log_policy(curr_q_tar, munchausen_tau)
    taken_log_pi = curr_tau_log_pi.gather(1, actions)
    munchausen_bonus = float(munchausen_alpha) * torch.clamp(
        taken_log_pi, min=float(munchausen_clip), max=0.0
    )

    if algorithm == "double-dqn":
        next_q_pol = to_true(policy(next_states))
        next_pi, next_tau_log_pi = _stable_scaled_log_policy(next_q_pol, munchausen_tau)
    elif algorithm == "dqn":
        next_pi, next_tau_log_pi = _stable_scaled_log_policy(next_q_tar, munchausen_tau)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    soft_next_v = (next_pi * (next_q_tar - next_tau_log_pi)).sum(dim=1, keepdim=True)
    target_true = rewards + munchausen_bonus + discount_t * not_terminal * soft_next_v
    return scale_value(target_true, eps=value_scale_eps) if value_scale else target_true
