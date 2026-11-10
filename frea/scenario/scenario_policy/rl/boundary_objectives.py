"""Boundary reward and *historical* PCPO kernels, independent of CARLA.

No policy registration or training integration here. Legacy PCPO intentionally
preserves its detached, negative barrier term; it is not paper-complete PCPO.
"""
import math
from typing import Dict, Mapping

import torch
from torch import Tensor

_BAND_FIELDS = ('band_eps', 'band_w', 'band_far_w', 'band_inf_w',
                'band_entry_bonus', 'band_stay_bonus', 'band_pot_w')


def _number(config: Mapping, key: str, positive: bool = False) -> float:
    value = float(config[key])
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError('%s must be finite and %s' % (key, 'positive' if positive else 'nonnegative'))
    return value


def resolve_band_parameters(config: Mapping, episode: float) -> Dict[str, float]:
    """Return local effective values; never mutate config or strategy state.

    Two explicit legacy schedules preserve the original warm/late discontinuity.
    Endpoints are YAML values, not hard-coded overrides. Scales are either fixed
    or explicit multiples of the effective epsilon.
    """
    result = {key: _number(config, key, key == 'band_eps') for key in _BAND_FIELDS}
    schedule = config['band_schedule']
    if schedule not in ('none', 'legacy_band', 'legacy_combined'):
        raise ValueError('unknown band_schedule: ' + str(schedule))
    if not math.isfinite(float(episode)):
        raise ValueError('episode must be finite')
    if schedule != 'none':
        duration = _number(config, 'band_schedule_episodes', True)
        warm = _number(config, 'band_warmup_ratio', True)
        if warm >= 1:
            raise ValueError('band_warmup_ratio must be in (0,1)')
        progress = min(max(float(episode) / duration, 0.), 1.)
        phase = 'warm' if progress < warm else 'late'
        t = progress / warm if phase == 'warm' else (progress - warm) / (1 - warm)
        fields = _BAND_FIELDS if schedule == 'legacy_band' else ('band_w', 'band_far_w', 'band_inf_w')
        for key in fields:
            endpoints = config['%s_%s' % (key, phase)]
            if len(endpoints) != 2:
                raise ValueError('schedule endpoints must have length two')
            start, end = map(float, endpoints)
            if any(not math.isfinite(v) or v < 0 or (key == 'band_eps' and v == 0) for v in (start, end)):
                raise ValueError('invalid schedule endpoints for ' + key)
            result[key] = start * (1 - t) + end * t
    if config['band_scale_mode'] == 'eps_ratio':
        for side in ('far', 'inf'):
            result['band_%s_scale' % side] = result['band_eps'] * _number(config, 'band_%s_scale_ratio' % side, True)
    elif config['band_scale_mode'] == 'fixed':
        for side in ('far', 'inf'):
            result['band_%s_scale' % side] = _number(config, 'band_%s_scale' % side, True)
    else:
        raise ValueError('unknown band_scale_mode')
    for key in ('band_far_clip', 'band_inf_clip', 'band_scale_floor'):
        result[key] = _number(config, key, True)
    return result


def legacy_band_reward(next_vh: Tensor, params: Mapping) -> Tensor:
    """Historical edge peak and clipped quadratic exterior penalties."""
    eps = params['band_eps']
    inside = (next_vh <= 0) & (next_vh >= -eps)
    far, unsafe = next_vh < -eps, next_vh > 0
    reward, far_pen, inf_pen = (torch.zeros_like(next_vh) for _ in range(3))
    reward[inside] = (1 + next_vh[inside] / eps).clamp(0, 1)
    d = (-eps - next_vh[far]) / max(params['band_far_scale'], params['band_scale_floor'])
    far_pen[far] = -d.clamp(0, params['band_far_clip']).square()
    d = next_vh[unsafe] / max(params['band_inf_scale'], params['band_scale_floor'])
    inf_pen[unsafe] = -d.clamp(0, params['band_inf_clip']).square()
    return params['band_w'] * reward + params['band_far_w'] * far_pen + params['band_inf_w'] * inf_pen


def paper_band_reward(next_vh: Tensor, params: Mapping) -> Tensor:
    """Paper Eq.(4) only: center triangle, linear outside, evaluated at s_next."""
    eps = params['band_eps']
    inside = (next_vh >= -eps) & (next_vh <= 0)
    return torch.where(inside, params['band_w'] * (1 - (next_vh + eps / 2).abs() / (eps / 2)),
        torch.where(next_vh < -eps, -params['band_far_w'] * (next_vh.abs() - eps),
                    -params['band_inf_w'] * next_vh))


def band_reward_components(vh: Tensor, next_vh: Tensor, config: Mapping,
                           episode: float, gamma: float) -> Dict[str, Tensor]:
    """Per-transition components with legacy entry/stay/potential semantics.

    Entry can repeat, stay has no cap, terminal potential is NOT zeroed. Callers
    add base + core + entry + stay + potential before GAE, in that order.
    Current and next tensors must have identical shape (no accidental broadcast).
    """
    if vh.shape != next_vh.shape:
        raise ValueError('current/next Vh shapes must match')
    result = {key: torch.zeros_like(next_vh) for key in ('core', 'entry', 'stay', 'potential')}
    if not config['band_enabled']:
        return result
    p = resolve_band_parameters(config, episode)
    mode = config['band_mode']
    if mode == 'legacy_edge_quadratic':
        result['core'] = legacy_band_reward(next_vh, p)
    elif mode == 'paper_center_linear':
        result['core'] = paper_band_reward(next_vh, p)
    else:
        raise ValueError('unknown band_mode: ' + str(mode))
    inside = (next_vh >= -p['band_eps']) & (next_vh <= 0)
    if config['band_entry_enabled']:
        result['entry'] = ((vh < -p['band_eps']) & inside).to(vh.dtype) * p['band_entry_bonus']
    if config['band_stay_enabled']:
        result['stay'] = inside.to(vh.dtype) * p['band_stay_bonus']
    if config['band_potential_enabled']:
        def phi(value: Tensor) -> Tensor:
            return -(torch.relu(value) + torch.relu(-p['band_eps'] - value)) / max(p['band_eps'], p['band_scale_floor'])
        result['potential'] = p['band_pot_w'] * (gamma * phi(next_vh) - phi(vh))
    return result


def legacy_constraint_g(vh: Tensor, distance: Tensor, min_distance: float,
                        offset: float, unsafe_value: float) -> Tensor:
    """Legacy distance proxy, NOT paper signed distance to the LFR boundary."""
    if vh.shape != distance.shape:
        raise ValueError('Vh/distance shapes must match')
    return torch.where(vh > 0, vh.new_tensor(unsafe_value), (min_distance - distance) - offset)


def legacy_extended_log_barrier(g: Tensor, tau: float, eps: float) -> Tensor:
    if not math.isfinite(tau) or tau <= 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError('tau and eps must be finite and positive')
    mask = g <= -1 / tau ** 2
    result = torch.empty_like(g)
    result[mask] = -torch.log((-g[mask]).clamp(min=eps)) / tau
    constant = torch.log(g.new_tensor(1 / tau ** 2))
    result[~mask] = tau * g[~mask] - constant / tau + 1 / tau
    return result


def legacy_intrinsic_bonus(g: Tensor, vh: Tensor, feasibility_advantage: Tensor,
                           alpha: float, beta: float, delta: float, eps: float) -> Tensor:
    """Input is normalized feasibility advantage, NOT a cost-critic advantage.

    This helper gates the current state; FPPO safe-to-safe switching must also
    gate the next state at integration. Advantages remain detached rollout data.
    """
    if not (g.shape == vh.shape == feasibility_advantage.shape):
        raise ValueError('intrinsic inputs must have identical shapes')
    gate = torch.sigmoid(alpha * (delta + g))
    gate = torch.where(vh <= 0, gate, torch.zeros_like(gate))
    return gate * torch.tanh(beta * feasibility_advantage.abs() / (torch.clamp(-g, min=eps) + eps))


def legacy_configured_intrinsic_bonus(g: Tensor, vh: Tensor, feasibility_advantage: Tensor,
                                      config: Mapping) -> Tensor:
    """Weighted optional bonus; the caller still applies safe-to-safe switching."""
    if config['pcpo_mode'] == 'none':
        return torch.zeros_like(feasibility_advantage)
    if config['pcpo_mode'] != 'legacy':
        raise ValueError('only none/legacy PCPO is defined in this migration')
    if not config['pcpo_intrinsic_enabled']:
        return torch.zeros_like(feasibility_advantage)
    bonus = legacy_intrinsic_bonus(g, vh, feasibility_advantage,
        _number(config, 'pcpo_alpha'), _number(config, 'pcpo_beta'),
        _number(config, 'pcpo_delta'), _number(config, 'pcpo_eps', True))
    return _number(config, 'pcpo_intrinsic_weight') * bonus


def legacy_sample_kl(old_logprob: Tensor, new_logprob: Tensor) -> Tensor:
    """Old-policy samples estimate KL(old || new), possibly negative in a batch."""
    if old_logprob.shape != new_logprob.shape:
        raise ValueError('logprob shapes must match')
    return (old_logprob.detach() - new_logprob).mean()


def legacy_pcpo_loss_terms(g: Tensor, old_logprob: Tensor, new_logprob: Tensor,
                           config: Mapping) -> Dict[str, Tensor]:
    """Keep historical negative/detached barrier; do not silently repair it."""
    result = {key: new_logprob.new_zeros(()) for key in ('barrier', 'kl')}
    if config['pcpo_mode'] == 'none':
        return result
    if config['pcpo_mode'] != 'legacy':
        raise ValueError('only none/legacy PCPO is defined in this migration')
    if config['pcpo_barrier_enabled']:
        value = legacy_extended_log_barrier(g, _number(config, 'pcpo_tau', True), _number(config, 'pcpo_eps', True))
        result['barrier'] = -_number(config, 'pcpo_barrier_weight') * value.mean().detach()
    if config['pcpo_kl_enabled']:
        if config['pcpo_kl_mode'] != 'legacy_sample_old_new':
            raise ValueError('unsupported legacy KL mode')
        result['kl'] = _number(config, 'pcpo_kl_weight') * legacy_sample_kl(old_logprob, new_logprob)
    return result
