"""Migrated legacy policies and paper Band core on the existing FPPOAdv backbone.

Current Baseline environment + migrated policy; not historical experiment
reproduction or complete paper PCPO. Original FPPOAdv remains registered intact.
"""
from copy import deepcopy
from typing import Mapping

import torch
from torch import nn

from frea.scenario.scenario_policy.rl.fppo_adv import FPPOAdv
from frea.scenario.scenario_policy.rl.boundary_objectives import (
    band_reward_components, resolve_band_parameters, legacy_constraint_g,
    legacy_configured_intrinsic_bonus, legacy_pcpo_loss_terms,
)
from frea.util.torch_util import CUDA


class FPPOBoundary(FPPOAdv):
    """Shared train loop; action, GAE, networks and checkpoint I/O are inherited."""
    name = 'fppo_boundary'

    def __init__(self, config: Mapping, logger):
        if config['policy_type'] != self.name:
            raise ValueError('policy_type must match registered policy name ' + self.name)
        self.boundary_config = deepcopy(dict(config))
        if config['pcpo_mode'] not in ('none', 'legacy'):
            raise ValueError('only none/legacy PCPO is supported')
        if config['band_enabled']:
            if config['band_mode'] not in ('legacy_edge_quadratic', 'paper_center_linear'):
                raise ValueError('unknown band_mode')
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
            g = torch.zeros_like(vh)
            if config['pcpo_mode'] == 'legacy':
                g = legacy_constraint_g(vh, distance, self.feasibility_min_dis_threshold,
                    config['pcpo_constraint_offset'], config['pcpo_unsafe_value'])
                reward_adv = reward_adv + legacy_configured_intrinsic_bonus(g, vh, feas_adv, config)
                writer.add_scalar('constraint_g', g.mean().item(), e_i)
            advantages = self.get_surrogate_advantages(feas_adv, reward_adv, vh, next_vh)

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
            if config['pcpo_mode'] == 'legacy':
                terms = legacy_pcpo_loss_terms(g, log_probs[indices], new_logprob, config)
                actor_loss = actor_loss + terms['barrier']
                actor_loss = actor_loss + terms['kl']
                writer.add_scalar('pcpo/barrier_loss', terms['barrier'].item(), e_i)
                writer.add_scalar('pcpo/kl_loss', terms['kl'].item(), e_i)
            writer.add_scalar('actor entropy', entropy.mean(), e_i)
            writer.add_scalar('actor loss', actor_loss, e_i)
            self.policy_optim.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.policy_optim.step()
        buffer.reset_buffer()


class FPPOAdvBandLegacy(FPPOBoundary):
    name = 'fppo_adv_band_legacy'


class FPPOAdvPCPOLegacy(FPPOBoundary):
    name = 'fppo_adv_pcpo_legacy'


class FPPOAdvPCPOBandLegacy(FPPOBoundary):
    name = 'fppo_adv_pcpo_band_legacy'


class FPPOAdvBandPaperCore(FPPOBoundary):
    """Paper Eqs.(4)-(5) core only; no claim of complete paper PCPO."""
    name = 'fppo_adv_band_paper_core'
