"""Paper Band core and PCPO proxy policies on the existing FPPOAdv backbone.

Current Baseline environment + migrated policy; not historical experiment
reproduction or complete paper PCPO. Original FPPOAdv remains registered intact.
"""
from copy import deepcopy
from typing import Mapping

import torch
from torch import nn

from frea.scenario.scenario_policy.rl.fppo_adv import FPPOAdv
from frea.scenario.scenario_policy.rl.boundary_objectives import (
    band_reward_components, resolve_band_parameters,
)
from frea.scenario.scenario_policy.rl import pcpo_proxy
from frea.util.torch_util import CUDA


class FPPOBoundary(FPPOAdv):
    """Shared train loop; action, GAE, networks and checkpoint I/O are inherited."""
    name = 'fppo_boundary'

    def __init__(self, config: Mapping, logger):
        if config['policy_type'] != self.name:
            raise ValueError('policy_type must match registered policy name ' + self.name)
        self.boundary_config = deepcopy(dict(config))
        if config['pcpo_mode'] not in ('none', 'proxy'):
            raise ValueError('unknown pcpo_mode')
        self.proxy_params = (pcpo_proxy.proxy_parameters(config)
                             if config['pcpo_mode'] == 'proxy' else None)
        if config['band_enabled']:
            if (config['band_mode'] != 'paper_center_linear'
                    or config['band_schedule'] != 'none'
                    or any(config[key] for key in ('band_entry_enabled', 'band_stay_enabled',
                                                   'band_potential_enabled'))):
                raise ValueError('only fixed Paper Band core is supported')
            resolve_band_parameters(config, 0)
        super().__init__(config, logger)

    def train(self, buffer, writer, e_i: int) -> None:
        config = self.boundary_config
        with torch.no_grad():
            self.lr_decay(e_i)
            batch = buffer.get()
            tensor = lambda key: CUDA(torch.FloatTensor(batch[key]))
            states, next_states = tensor('obs'), tensor('next_obs')
            actions, log_probs = tensor('actions'), tensor('log_probs')
            rewards = tensor('rewards')
            undones = CUDA(torch.FloatTensor(1 - batch['dones']))
            unterminated = CUDA(torch.FloatTensor(1 - batch['terminated']))
            vh, next_vh = self.get_feasibility_Vs(tensor('ego_CBV_obs'), tensor('ego_CBV_next_obs'))
            vh, next_vh = vh.reshape(-1), next_vh.reshape(-1)
            distance, next_distance = tensor('ego_CBV_dis').reshape(-1), tensor('ego_CBV_next_dis').reshape(-1)
            if self.proxy_params is not None:
                params = self.proxy_params
                try:
                    pcpo_proxy.feasibility_margin(
                        vh, distance, d_min_m=params['d_min_m'],
                        v_ref=params['v_ref'], d_ref_m=params['d_ref_m'])
                    margin = pcpo_proxy.feasibility_margin(
                        next_vh, next_distance, d_min_m=params['d_min_m'],
                        v_ref=params['v_ref'], d_ref_m=params['d_ref_m'])
                except ValueError as error:
                    output_dir = getattr(self.logger, 'output_dir', None)
                    if output_dir is None:
                        output_dir = str(config['ROOT_DIR']) + '/log'
                    try:
                        snapshot = pcpo_proxy.save_invalid_rollout(
                            batch, vh, next_vh, self, config, e_i, output_dir)
                    except Exception as snapshot_error:
                        raise ValueError(f'{error}; episode={e_i}; '
                                         f'failed to save diagnostic: {snapshot_error}') from error
                    raise ValueError(f'{error}; episode={e_i}; diagnostic={snapshot}') from error
            writer.add_scalar('unsafe ratio', (next_vh > 0).float().mean().item(), e_i)

            parts = band_reward_components(vh, next_vh, config, e_i, self.gamma)
            if config['band_enabled']:
                # Preserve the historical addition order before reward GAE/critic target.
                rewards = rewards + parts['core'] + parts['entry'] + parts['stay']
                if config['band_potential_enabled']:
                    rewards = rewards + parts['potential']
                for key, value in parts.items():
                    writer.add_scalar('band/' + key, value.mean().item(), e_i)
                for key, value in resolve_band_parameters(config, e_i).items():
                    writer.add_scalar('band/effective_' + key, value, e_i)
            values, next_values = self.value(states), self.value(next_states)
            reward_adv = self.get_advantages_GAE(rewards, undones, values, next_values, unterminated)
            reward_target = reward_adv + values
            feas_adv = self.get_feasibility_advantage_GAE(vh, next_vh, distance, next_distance, undones)
            # Keep the original sample std (unbiased=True), not the v2 convention.
            reward_adv = (reward_adv - reward_adv.mean()) / (reward_adv.std(dim=0) + 1e-5)
            feas_adv = (feas_adv - feas_adv.mean()) / (feas_adv.std(dim=0) + 1e-5)
            advantages = self.get_surrogate_advantages(feas_adv, reward_adv, vh, next_vh)
            if self.proxy_params is not None:
                costs = pcpo_proxy.extended_log_barrier(
                    margin, beta=params['beta'], delta=params['delta'], tau=params['tau'],
                    distance_unit=params['barrier_scale'])
                returns, ends = pcpo_proxy.segment_cost_returns(
                    costs, undones.reshape(-1) == 0, unterminated.reshape(-1) == 0,
                    params['gamma_c'])
                old_mean, old_log_std = pcpo_proxy.gaussian_snapshot(self.policy, states)
                writer.add_scalar('pcpo_proxy/margin_mean', margin.mean().item(), e_i)
                writer.add_scalar('pcpo_proxy/barrier_mean', costs.mean().item(), e_i)
                writer.add_scalar('pcpo_proxy/weighted_return_mean', returns.mean().item(), e_i)
                for key, count in zip(('terminated', 'env_truncated', 'buffer_cutoff'), ends):
                    writer.add_scalar('pcpo_proxy/' + key, count, e_i)

        update_times = int(len(states) * self.train_repeat_times / self.batch_size)
        assert update_times >= 1
        for _ in range(update_times):
            indices = torch.randint(len(states), size=(self.batch_size,), requires_grad=False)
            state, action = states[indices], actions[indices]
            value_loss = self.value_criterion(self.value(state), reward_target[indices])
            writer.add_scalar('value loss', value_loss, e_i)
            self.value_optim.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)
            self.value_optim.step()

            new_logprob, entropy = self.policy.get_logprob_entropy(state, action)
            ratio = (new_logprob - log_probs[indices].detach()).exp()
            surrogate = torch.min(advantages[indices] * ratio,
                advantages[indices] * ratio.clamp(1 - self.clip_epsilon, 1 + self.clip_epsilon)).mean()
            actor_loss = -(surrogate + entropy.mean() * self.lambda_entropy)
            if self.proxy_params is not None:
                cost_loss = params['cost_weight'] * pcpo_proxy.cost_surrogate(ratio, returns[indices])
                forward_kl = pcpo_proxy.forward_kl(self.policy, state, (old_mean[indices], old_log_std))
                kl_loss = params['kl_weight'] * forward_kl
                actor_loss = actor_loss + cost_loss + kl_loss
                if not bool(torch.isfinite(actor_loss)):
                    raise FloatingPointError('nonfinite PCPO proxy actor loss')
                writer.add_scalar('pcpo_proxy/cost_loss', cost_loss.item(), e_i)
                writer.add_scalar('pcpo_proxy/forward_kl', forward_kl.item(), e_i)
                writer.add_scalar('pcpo_proxy/kl_loss', kl_loss.item(), e_i)
            writer.add_scalar('actor entropy', entropy.mean(), e_i)
            writer.add_scalar('actor loss', actor_loss, e_i)
            self.policy_optim.zero_grad()
            actor_loss.backward()
            if self.proxy_params is not None:
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5, error_if_nonfinite=True)
            else:
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.policy_optim.step()
        buffer.reset_buffer()


class FPPOAdvBandPaperCore(FPPOBoundary):
    """Paper Eqs.(4)-(5) core only; no claim of complete paper PCPO."""
    name = 'fppo_adv_band_paper_core'


class FPPOAdvPCPOProxy(FPPOBoundary):
    """Paper-inspired PCPO using the normalized feasibility proxy."""
    name = 'fppo_adv_pcpo_proxy'
    paper_band = False

    def __init__(self, config, logger):
        if config['pcpo_mode'] != 'proxy' or config['pcpo_intrinsic_enabled']:
            raise ValueError('proxy strategy requires proxy mode with intrinsic reward disabled')
        if config['band_enabled'] != self.paper_band:
            raise ValueError('proxy strategy has inconsistent Band enablement')
        if self.paper_band and (
            config['band_mode'] != 'paper_center_linear' or config['band_schedule'] != 'none'
            or any(config[key] for key in ('band_entry_enabled', 'band_stay_enabled',
                                           'band_potential_enabled'))
        ):
            raise ValueError('combined proxy strategy requires Paper Band core')
        super().__init__(config, logger)


class FPPOAdvPCPOBandProxy(FPPOAdvPCPOProxy):
    name = 'fppo_adv_pcpo_band_proxy'
    paper_band = True
