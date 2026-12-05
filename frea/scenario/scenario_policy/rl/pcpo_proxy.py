"""Constraint objective for the dimensionless feasibility-margin proxy."""

import math
from pathlib import Path
from uuid import uuid4

import torch
from torch.distributions import Normal, kl_divergence


def proxy_parameters(config):
    params = {}
    for key, minimum in (
        ('d_min_m', 0.), ('v_ref', 0.), ('d_ref_m', 0.), ('beta', 0.), ('delta', 0.),
        ('tau', 0.), ('barrier_scale', 0.), ('gamma_c', 0.),
        ('cost_weight', 0.), ('kl_weight', 0.),
    ):
        value = float(config['pcpo_proxy_' + key])
        allow_zero = key in ('d_min_m', 'cost_weight', 'kl_weight')
        if not math.isfinite(value) or value < minimum or (value == minimum and not allow_zero):
            raise ValueError(f'invalid pcpo_proxy_{key}: {value}')
        params[key] = value
    if params['gamma_c'] > 1:
        raise ValueError('pcpo_proxy_gamma_c must be in (0, 1]')
    return params


def feasibility_margin(vh, distance, *, d_min_m, v_ref, d_ref_m):
    if vh.ndim != 1 or vh.shape != distance.shape:
        raise ValueError('PCPO proxy requires matching Vh and box-distance vectors')
    invalid = {
        'nonfinite_vh': ~torch.isfinite(vh),
        'nonfinite_distance': ~torch.isfinite(distance),
        'negative_distance': torch.isfinite(distance) & (distance < 0),
    }
    problems = []
    for key, mask in invalid.items():
        if bool(mask.any()):
            indices = mask.nonzero().flatten()
            values = vh if key == 'nonfinite_vh' else distance
            sample_indices = indices[:8]
            problems.append(f'{key}: count={indices.numel()}, '
                            f'rows={sample_indices.tolist()}, values={values[sample_indices].tolist()}')
    if problems:
        raise ValueError('PCPO proxy received invalid inputs; ' + '; '.join(problems))
    return torch.minimum(-vh / v_ref, (distance - d_min_m) / d_ref_m)


def save_invalid_rollout(batch, vh, next_vh, policy, config, episode, output_dir):
    """Persist the failed pre-update inputs and frozen HJR for exact CPU replay."""
    folder = Path(output_dir) / 'pcpo_proxy_failures' / f'episode_{episode}_{uuid4().hex}'
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / 'rollout.torch'
    torch.save({
        'batch': {key: torch.as_tensor(value).detach().cpu().clone() for key, value in batch.items()},
        'vh': vh.detach().cpu(), 'next_vh': next_vh.detach().cpu(),
        'config': dict(config), 'episode': episode,
        'actor': {key: value.detach().cpu().clone() for key, value in policy.policy.state_dict().items()},
        'hjr': {key: value.detach().cpu().clone()
                for key, value in policy.feability_policy.Vh_net.state_dict().items()},
        'hjr_episode': policy.feability_policy.continue_episode,
        'hjr_min_distance': policy.feability_policy.min_dis_threshold,
        'torch_version': torch.__version__,
    }, path)
    return path


def extended_log_barrier(margin, *, beta, delta, tau, distance_unit):
    """AAAI Eq. (5) mapped to a signed margin, with a C1 affine extension."""
    if not all(math.isfinite(x) and x > 0 for x in (beta, delta, tau, distance_unit)):
        raise ValueError('Barrier parameters must be positive and finite')
    x = margin + delta
    cutoff = distance_unit / tau ** 2
    safe_x = torch.where(x >= cutoff, x, torch.full_like(x, cutoff))
    interior = -beta * torch.log(safe_x)
    exterior = -beta * (math.log(cutoff) + (x - cutoff) / cutoff)
    return torch.where(x >= cutoff, interior, exterior)


def segment_cost_returns(costs, done, terminated, gamma_c):
    """MC for the observed finite segments; c[t] is the cost at s[t+1].

    Keep the last observed transition at a timeout or capacity cutoff.
    Discount from each segment start so a sampled row estimates the gradient
    of the discounted segment sum. Average by the number of sampled rows.
    """
    if not 0 < gamma_c <= 1:
        raise ValueError('cost discount must be in (0, 1]')
    if costs.ndim != 1 or costs.shape != done.shape or costs.shape != terminated.shape:
        raise ValueError('PCPO costs and masks must be matching vectors')
    if done.dtype != torch.bool or terminated.dtype != torch.bool or costs.numel() == 0:
        raise ValueError('PCPO requires a nonempty rollout and boolean end masks')
    if not bool(torch.isfinite(costs).all() & (~terminated | done).all()):
        raise ValueError('PCPO costs must be finite and termination must imply a segment end')
    costs_cpu = costs.detach().tolist()
    ends = done.tolist()
    terminal_count = int(terminated.sum())
    cutoff_count = int(not ends[-1])
    timeout_count = sum(ends) - terminal_count
    ends[-1] = True

    returns = [0.] * len(costs_cpu)
    future = 0.
    for i in range(len(costs_cpu) - 1, -1, -1):
        if ends[i]:
            future = 0.
        future = costs_cpu[i] + gamma_c * future
        returns[i] = future
    discount = 1.
    for i, end in enumerate(ends):
        returns[i] *= discount
        discount = 1. if end else gamma_c * discount
    return costs.new_tensor(returns), (terminal_count, timeout_count, cutoff_count)


@torch.no_grad()
def gaussian_snapshot(actor, states):
    mean = actor.net(actor.state_norm(states))
    return mean.detach().clone(), actor.action_std_log.detach().clone()


def forward_kl(actor, states, reference):
    old_mean, old_log_std = reference
    current = Normal(actor.net(actor.state_norm(states)), actor.action_std_log.exp())
    old = Normal(old_mean, old_log_std.exp())
    return kl_divergence(current, old).sum(dim=-1).mean()


def cost_surrogate(ratio, returns):
    """Local on-policy cost gradient with frozen rollout cost-to-go."""
    return ((ratio - 1.) * returns.detach()).mean()
