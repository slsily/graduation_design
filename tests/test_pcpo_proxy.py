"""Fixed-rollout coverage for the production PCPO proxy path."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from frea.scenario import SCENARIO_POLICY_LIST
from frea.scenario.scenario_policy.rl import pcpo_proxy
from s1_support import FIX, ROOT, HJRStub, Writer, fixture, make_policy
from test_boundary_s3 import build, capture, equal_tree
from tools.pcpo_validation import math_reference


def make_proxy(combined, **overrides):
    name = 'fppo_adv_pcpo_band_proxy' if combined else 'fppo_adv_pcpo_proxy'
    config = yaml.safe_load((ROOT / f'frea/scenario/config/{name}_train.yaml').read_text())
    config.update(ROOT_DIR=str(ROOT), seed=0, num_scenario=2, mode='train_scenario',
                  eval_obj='cbv', pretrain_ego='expert', agent_policy='expert',
                  CBV_selection='rule-based', dims=[8, 8], batch_size=8, train_repeat_times=1)
    config.update(overrides)
    policy = SCENARIO_POLICY_LIST[name](config, Writer())
    reference = make_policy()
    policy.policy.load_state_dict(reference.policy.state_dict())
    policy.value.load_state_dict(reference.value.state_dict())
    policy.map_train_episode = 2000
    policy.set_feasibility_policy(HJRStub())
    return policy


class PCPOProxyMath(unittest.TestCase):
    def test_invalid_input_message_distinguishes_each_failure(self):
        for vh, distance, label in (
            ([float('nan'), 0.], [1., 1.], 'nonfinite_vh'),
            ([0., 0.], [1., float('inf')], 'nonfinite_distance'),
            ([0., 0.], [-.01, 1.], 'negative_distance'),
        ):
            with self.assertRaisesRegex(ValueError, label + ': count=1'):
                pcpo_proxy.feasibility_margin(
                    torch.tensor(vh), torch.tensor(distance), d_min_m=.1, v_ref=.5, d_ref_m=1.)

    def test_proxy_constraint_sign_and_missing_data(self):
        vh = torch.tensor([-.5, 0., .25, -.5, -.5, -.5])
        distance = torch.tensor([3., 3., 3., .05, .1, .3])
        params = dict(d_min_m=.1, v_ref=.5, d_ref_m=1.)
        result = pcpo_proxy.feasibility_margin(vh, distance, **params)
        torch.testing.assert_close(result, torch.tensor([1., 0., -.5, -.05, 0., .2]))
        for invalid in (float('nan'), float('inf'), -.1):
            with self.assertRaises(ValueError):
                pcpo_proxy.feasibility_margin(vh, distance.new_full(distance.shape, invalid), **params)

    def test_cost_returns_keep_terminals_timeouts_and_capacity_prefix(self):
        costs = torch.tensor([1., 2., 4., 8., 16., 32.])
        done = torch.tensor([False, True, False, True, False, False])
        terminated = torch.tensor([False, True, False, False, False, False])
        returns, counts = pcpo_proxy.segment_cost_returns(costs, done, terminated, .5)
        torch.testing.assert_close(returns, torch.tensor([2., 1., 8., 4., 32., 16.]))
        self.assertEqual(counts, (1, 1, 1))
        self.assertFalse(done[-1])
        with self.assertRaises(ValueError):
            pcpo_proxy.segment_cost_returns(costs, done, ~terminated, 1.)
        complete = torch.tensor([False, True, False, True, False, True])
        expected = math_reference.mc_next_state_returns(costs, complete, complete, 1.)
        actual, _ = pcpo_proxy.segment_cost_returns(costs, complete, complete, 1.)
        torch.testing.assert_close(actual, expected)

    def test_production_barrier_and_kl_match_reference(self):
        g = torch.tensor([-100., -.1, -.0075, 0., .5, 1.], dtype=torch.float64, requires_grad=True)
        params = dict(beta=5., delta=.01, tau=20., distance_unit=1.)
        actual = pcpo_proxy.extended_log_barrier(g, **params)
        expected = math_reference.extended_log_barrier(g, **params)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), g)[0],
                                   torch.autograd.grad(expected.sum(), g)[0])
        actor = make_policy().policy
        states = torch.as_tensor(fixture()['obs'])
        old = pcpo_proxy.gaussian_snapshot(actor, states)
        self.assertAlmostEqual(pcpo_proxy.forward_kl(actor, states, old).item(), 0.)
        with torch.no_grad():
            actor.net[-1].bias.add_(.25)
            actor.action_std_log.add_(.2)
        actual_kl = pcpo_proxy.forward_kl(actor, states, old)
        expected_kl = math_reference.forward_kl(actor, states, old)
        torch.testing.assert_close(actual_kl, expected_kl)
        self.assertGreater(torch.autograd.grad(actual_kl, actor.action_std_log)[0].abs().max(), 0.)
        self.assertFalse(old[0].requires_grad or old[1].requires_grad)


class PCPOProxyIntegration(unittest.TestCase):
    def setUp(self):
        cpu = patch.object(torch.cuda, 'is_available', return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)

    def test_bad_rollout_saved_before_network_update_and_still_rejected(self):
        for key, value in (('ego_CBV_dis', -.01), ('ego_CBV_next_dis', float('inf'))):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as output:
                policy = make_proxy(True)
                policy.logger.output_dir = output
                policy.feability_policy.Vh_net = torch.nn.Identity()
                policy.feability_policy.continue_episode = 2_000_000
                batch = fixture()
                with torch.no_grad():
                    batch['log_probs'] = policy.policy.get_logprob_entropy(
                        torch.as_tensor(batch['obs']), torch.as_tensor(batch['actions']))[0].numpy()
                batch[key][0] = value
                before_actor = {k: v.clone() for k, v in policy.policy.state_dict().items()}
                before_critic = {k: v.clone() for k, v in policy.value.state_dict().items()}

                class Buffer:
                    def get(self):
                        return batch
                    def reset_buffer(self):
                        raise AssertionError('Failed rollout must stay available')

                with self.assertRaisesRegex(ValueError, 'episode=1416; diagnostic='):
                    policy.train(Buffer(), Writer(), 1416)
                files = list(Path(output).rglob('rollout.torch'))
                self.assertEqual(len(files), 1)
                saved = torch.load(files[0], map_location='cpu')
                self.assertEqual(saved['episode'], 1416)
                self.assertEqual(saved['hjr_episode'], 2_000_000)
                self.assertEqual(saved['config']['policy_type'], policy.name)
                self.assertEqual(saved['batch'][key][0].item(), float(batch[key][0]))
                for k, v in policy.policy.state_dict().items():
                    torch.testing.assert_close(v, before_actor[k], atol=0, rtol=0)
                for k, v in policy.value.state_dict().items():
                    torch.testing.assert_close(v, before_critic[k], atol=0, rtol=0)
                self.assertFalse(policy.policy_optim.state)
                self.assertFalse(policy.value_optim.state)

    def test_proxy_configs_and_checkpoint_names_are_distinct(self):
        names = ('fppo_adv_pcpo_proxy', 'fppo_adv_pcpo_band_proxy')
        for combined, name in enumerate(names):
            for stage in ('train', 'eval'):
                cfg = yaml.safe_load((ROOT / f'frea/scenario/config/{name}_{stage}.yaml').read_text())
                self.assertEqual(cfg['policy_type'], name)
                self.assertEqual(cfg['band_enabled'], bool(combined))
                self.assertTrue(cfg['model_path'].endswith('/' + name))
                self.assertFalse(cfg['pcpo_intrinsic_enabled'])
                self.assertEqual(pcpo_proxy.proxy_parameters(cfg)['d_min_m'], .1)
        with self.assertRaises(ValueError):
            make_proxy(False, pcpo_proxy_v_ref=0.)
        with self.assertRaises(ValueError):
            make_proxy(True, band_entry_enabled=True)

    def test_zero_pcpo_weights_exactly_preserve_existing_paths(self):
        for combined in (False, True):
            reference, _ = build('paper', disabled=not combined)
            disabled = make_proxy(combined, pcpo_proxy_cost_weight=0., pcpo_proxy_kl_weight=0.)
            equal_tree(self, capture(disabled), capture(reference))

    def test_fixed_rollout_cost_gradient_adds_to_actual_actor_update(self):
        disabled = make_proxy(False, pcpo_proxy_cost_weight=0., pcpo_proxy_kl_weight=0.)
        active = make_proxy(False, pcpo_proxy_cost_weight=.001, pcpo_proxy_kl_weight=0.)
        f = fixture()
        indices = torch.tensor(json.loads((FIX / 'rollout.json').read_text())['indices'])
        obs, actions = torch.as_tensor(f['obs']), torch.as_tensor(f['actions'])
        _, next_vh = active.get_feasibility_Vs(torch.as_tensor(f['ego_CBV_obs']),
                                              torch.as_tensor(f['ego_CBV_next_obs']))
        margin = torch.minimum(-2. * next_vh.flatten(), torch.as_tensor(f['ego_CBV_next_dis']) - .1)
        costs = math_reference.extended_log_barrier(margin, beta=1., delta=.01, tau=20., distance_unit=1.)
        manual_returns = torch.stack([
            costs[i:next((end + 1 for end in range(i, len(costs)) if f['dones'][end]), len(costs))].sum()
            for i in range(len(costs))
        ])
        sampled_logprobs = active.policy.get_logprob_entropy(obs[indices], actions[indices])[0]
        # At the collection policy ratio=1, so the gradient is E[G grad log pi].
        manual_loss = .001 * (sampled_logprobs * manual_returns[indices]).mean()
        grad = torch.autograd.grad(manual_loss, [p for p in active.policy.parameters() if p.requires_grad])
        manual_gradient = torch.cat([v.flatten() for v in grad])
        self.assertGreater(manual_gradient.norm().item(), 1.e-6)

        trace_ref, trace = capture(disabled), capture(active)
        actual_delta = trace['preclip'][1] - trace_ref['preclip'][1]
        torch.testing.assert_close(actual_delta, manual_gradient, rtol=1.e-4, atol=2.e-6)
        torch.testing.assert_close(trace['critic_target'], trace_ref['critic_target'])
        self.assertGreater((trace['parameters'][1] - trace_ref['parameters'][1]).abs().max(), 0.)

    def test_combined_band_only_changes_reward_gae_input_once(self):
        alone = capture(make_proxy(False))
        combined = capture(make_proxy(True))
        expected, _ = build('paper')
        paper = capture(expected)
        torch.testing.assert_close(combined['shaped_rewards'], paper['shaped_rewards'])
        torch.testing.assert_close(combined['critic_target'], paper['critic_target'])
        self.assertGreater((alone['shaped_rewards'] - combined['shaped_rewards']).abs().max(), 0.)
