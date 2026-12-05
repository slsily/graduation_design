"""Auditable candidates for Eq. (6)-(8), used only in offline validation."""

import math

import torch
from torch.distributions import Normal, kl_divergence


def geometric_margin(edge_distance, separation, d_min):
    return torch.minimum(edge_distance, separation - d_min)


def extended_log_barrier(margin, *, beta, delta, tau, distance_unit):
    """AAAI Eq. (5) mapped to the paper log via z=-(margin+delta)/distance_unit."""
    if not all(math.isfinite(x) and x > 0 for x in (beta, delta, tau, distance_unit)):
        raise ValueError("Barrier parameters must be positive and finite")
    x = margin + delta
    cutoff = distance_unit / tau ** 2
    safe_x = torch.where(x >= cutoff, x, torch.full_like(x, cutoff))
    # Evaluate log only on positive inputs, including the inactive branch.
    interior = -beta * torch.log(safe_x)
    exterior = -beta * (math.log(cutoff) + (x - cutoff) / cutoff)
    return torch.where(x >= cutoff, interior, exterior)


def mc_next_state_returns(costs, done, terminated, gamma_c):
    """Reference for complete trajectories of c_{t+1}, with no bootstrap."""
    if not 0 <= gamma_c <= 1:
        raise ValueError("gamma_c must lie in [0, 1]")
    if costs.ndim != 1 or done.shape != costs.shape or terminated.shape != costs.shape:
        raise ValueError("Costs and masks must be matching one-dimensional arrays")
    if len(costs) == 0 or not bool(done[-1]) or not torch.equal(done, terminated):
        raise ValueError("Monte Carlo reference requires complete, truly terminated trajectories")
    if not torch.isfinite(costs).all():
        raise ValueError("Costs must be finite")
    returns = torch.empty_like(costs)
    future = costs.new_zeros(())
    for i in range(len(costs) - 1, -1, -1):
        future = costs[i] + (~done[i]) * (gamma_c * future)
        returns[i] = future
    return returns


def gaussian_snapshot(actor, states):
    """Capture rollout reference parameters before the first PPO update."""
    with torch.no_grad():
        mean = actor.net(actor.state_norm(states))
        return mean.detach().clone(), actor.action_std_log.detach().clone()


def forward_kl(actor, states, reference):
    old_mean, old_log_std = reference
    current = Normal(actor.net(actor.state_norm(states)), actor.action_std_log.exp())
    old = Normal(old_mean, old_log_std.exp())
    return kl_divergence(current, old).sum(dim=-1).mean()
