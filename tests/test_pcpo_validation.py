"""Offline checks for the proposed paper PCPO components."""

import math
from unittest import TestCase

import numpy as np
import torch

from frea.gym_carla.net import ActorPPO
from tools.pcpo_validation.geometry import project
from tools.pcpo_validation.math_reference import (
    extended_log_barrier, forward_kl, gaussian_snapshot, geometric_margin, mc_next_state_returns,
)


PARAMETERS = dict(beta=5., delta=.01, tau=20., distance_unit=1.)


def numerical_derivative(function, x, step=1e-6):
    return (function(x + step) - function(x - step)) / (2 * step)


class GeometryChecks(TestCase):
    def test_plane_sign_continuity_residual_and_frozen_coordinates(self):
        observation = np.arange(18, dtype=np.float32).reshape(3, 6)

        def predict(batch):
            np.testing.assert_array_equal(batch[:, 0], np.broadcast_to(observation[0], batch[:, 0].shape))
            np.testing.assert_array_equal(batch[:, 1, 2:],
                                          np.broadcast_to(observation[1, 2:], batch[:, 1, 2:].shape))
            np.testing.assert_array_equal(batch[:, 2], np.broadcast_to(observation[2], batch[:, 2].shape))
            return batch[:, 1, 0]

        for x in (-.375, -.005, 0., .005, .375):
            observation[1, 0] = x
            result = project(observation, predict, 1., .125)
            self.assertEqual(result.status, "ok")
            self.assertAlmostEqual(result.distance, -x, places=6)
            self.assertAlmostEqual(result.residual, 0., places=6)

    def test_nearest_of_two_contours_and_no_contour(self):
        obs = np.zeros((3, 6), dtype=np.float32)
        obs[1, 0] = .4
        both = project(obs, lambda s: np.abs(s[:, 1, 0]) - 1, 2., .25)
        self.assertEqual(len(both.contours), 2)
        self.assertEqual(both.status, "ok")
        self.assertAlmostEqual(both.distance, .6, places=6)
        self.assertEqual(project(obs, lambda s: np.ones(len(s)), 1., .25).status, "no_contour")
        self.assertEqual(project(obs, lambda s: np.full(len(s), np.nan), 1., .25).status,
                         "nonfinite_grid")

    def test_paper_margin_minimum_signed_in_both_limiting_cases(self):
        edge = torch.tensor([.3, .1, -.2, .4, .0], dtype=torch.float64)
        distance = torch.tensor([.25, .4, .5, .05, .1], dtype=torch.float64)
        expected = torch.tensor([.15, .1, -.2, -.05, 0.], dtype=torch.float64)
        torch.testing.assert_close(geometric_margin(edge, distance, .1), expected)


class BarrierChecks(TestCase):
    def test_numeric_mapping_domain_and_gradients(self):
        beta, delta, tau, scale = (PARAMETERS[k] for k in ("beta", "delta", "tau", "distance_unit"))
        join = scale / tau ** 2 - delta
        grid = [-100., -1., -.5, -.1, join - 1e-3, join + 1e-3, 0., .1, .5, 1.]
        g = torch.tensor(grid, dtype=torch.float64, requires_grad=True)
        value = extended_log_barrier(g, **PARAMETERS)
        grad, = torch.autograd.grad(value.sum(), g)
        z = -(g.detach() + delta) / scale
        # Reference [19] uses negative feasible constraint values.
        oracle = [(-math.log(-x) / tau if x <= -1 / tau ** 2 else
                   tau * x - math.log(1 / tau ** 2) / tau + 1 / tau)
                  * beta * tau - beta * math.log(scale) for x in z.tolist()]
        torch.testing.assert_close(value.detach(), g.new_tensor(oracle))
        self.assertTrue(value.isfinite().all() and grad.isfinite().all())
        self.assertTrue((value.diff() < 0).all() and (grad < 0).all())
        analytic_log = -beta * (g.detach()[g.detach() >= 0] + delta).log()
        torch.testing.assert_close(value[g.detach() >= 0].detach(), analytic_log)
        fd = [numerical_derivative(
            lambda x: extended_log_barrier(g.new_tensor(x), **PARAMETERS).item(),
            x, step=1e-6 * max(1., abs(x))) for x in grid]
        torch.testing.assert_close(grad, g.new_tensor(fd), atol=3e-5, rtol=1e-7)
        print("Barrier (g, value, d/dg):", list(zip(grid, value.tolist(), grad.tolist())))
        print("Barrier max absolute finite difference error:", (grad - g.new_tensor(fd)).abs().max().item())

    def test_value_and_slope_match_at_join(self):
        join = PARAMETERS["distance_unit"] / PARAMETERS["tau"] ** 2 - PARAMETERS["delta"]
        h = 1e-9
        g = torch.tensor([join - h, join, join + h], dtype=torch.float64, requires_grad=True)
        values = extended_log_barrier(g, **PARAMETERS)
        gradients, = torch.autograd.grad(values.sum(), g)
        self.assertLess((values[1:] - values[:-1]).abs().max().item(), 3e-6)
        torch.testing.assert_close(gradients, torch.full_like(g, -2000.), atol=.001, rtol=0)


class PolicyGradientChecks(TestCase):
    def test_next_state_mc_resets_at_boundary_and_rejects_incomplete_rollout(self):
        costs = torch.tensor([1., 2., 4.])
        done = torch.tensor([False, True, True])
        torch.testing.assert_close(mc_next_state_returns(costs, done, done, .5),
                                   torch.tensor([2., 2., 4.]))
        for ends, terminated in ((~done, ~done), (done, torch.tensor([False, False, True]))):
            with self.assertRaisesRegex(ValueError, "complete"):
                mc_next_state_returns(costs, ends, terminated, .5)

    def test_two_step_gradient_matches_expected_cost_and_reduces_risk(self):
        # At t=0, action controls the second successor's margin; the t=1 action is neutral.
        g = torch.tensor([.2, -.01], dtype=torch.float64)
        costs = extended_log_barrier(g, **PARAMETERS)
        gamma_c = .9  # Test value, not a recommended training parameter.
        ends = torch.tensor([False, True])
        returns = torch.stack([
            mc_next_state_returns(torch.stack([costs.new_zeros(()), cost]), ends, ends, gamma_c)[0]
            for cost in costs
        ])
        theta = torch.tensor(.3, dtype=torch.float64, requires_grad=True)
        old = torch.stack([1 - theta.detach().sigmoid(), theta.detach().sigmoid()])
        new = torch.stack([1 - theta.sigmoid(), theta.sigmoid()])
        ratio = new / old
        surrogate = (old * ratio * returns).sum()

        def expected(logit):
            probability = 1 / (1 + math.exp(-logit))
            return gamma_c * float((1 - probability) * costs[0] + probability * costs[1])

        zero_grad, = torch.autograd.grad((surrogate * 0 + costs.mean()), theta, retain_graph=True)
        grad, = torch.autograd.grad(surrogate, theta)
        finite_difference = numerical_derivative(expected, theta.item())
        self.assertGreater(grad.item(), 0)
        self.assertEqual(zero_grad.item(), 0)
        self.assertAlmostEqual(grad.item(), finite_difference, places=7)
        updated = theta.item() - .1 * grad.item()
        self.assertLess(expected(updated), expected(theta.item()))
        self.assertLess(torch.sigmoid(torch.tensor(updated)).item(), theta.sigmoid().item())
        print("Two-step margins, costs, returns:", g.tolist(), costs.tolist(), returns.tolist())
        print("Two-step derivative AD, FD, disabled:", grad.item(), finite_difference, zero_grad.item())
        print("Two-step expected cost before and after:", expected(theta.item()), expected(updated))


class KLDivergenceChecks(TestCase):
    def test_actor_snapshot_direction_and_parameter_gradients(self):
        torch.manual_seed(17)
        actor = ActorPPO([8], 4, 2).double()
        states = torch.tensor([[.2, -.1, .3, .4], [.6, 0., -.1, .2]], dtype=torch.float64)
        reference = gaussian_snapshot(actor, states)
        self.assertEqual(forward_kl(actor, states, reference).item(), 0.)
        actions, logprobs = actor.get_action(states)
        old_mean, old_logstd = reference
        torch.testing.assert_close(torch.distributions.Normal(old_mean, old_logstd.exp())
                                   .log_prob(actions).sum(-1), logprobs)
        old_copies = tuple(p.clone() for p in reference)
        bias = actor.net[-1].bias
        logstd = actor.action_std_log
        with torch.no_grad():
            bias.add_(.25)
            logstd.add_(.45)
        value = forward_kl(actor, states, reference)
        new_mean, new_std = actor.net(actor.state_norm(states)), logstd.exp()
        old_std = old_logstd.exp()
        mean_delta = (new_mean - old_mean).square()
        closed_form = (old_logstd - logstd + (new_std.square() + mean_delta) /
                       (2 * old_std.square()) - .5).sum(-1).mean()
        reverse = (logstd - old_logstd + (old_std.square() + mean_delta) /
                   (2 * new_std.square()) - .5).sum(-1).mean()
        self.assertGreater(value.item(), 0.)
        self.assertNotAlmostEqual(value.item(), reverse.item())
        torch.testing.assert_close(value, closed_form)
        # Invertible and identical tanh maps have the same Jacobian in the log ratio.
        latent_new = torch.distributions.Normal(new_mean, new_std)
        latent_old = torch.distributions.Normal(old_mean, old_std)
        transform = torch.distributions.transforms.TanhTransform()
        bounded_new = torch.distributions.TransformedDistribution(latent_new, [transform])
        bounded_old = torch.distributions.TransformedDistribution(latent_old, [transform])
        torch.testing.assert_close(
            bounded_new.log_prob(actions.tanh()) - bounded_old.log_prob(actions.tanh()),
            latent_new.log_prob(actions) - latent_old.log_prob(actions))
        grads = torch.autograd.grad(value, (bias, logstd))

        for parameter, idx, analytical in ((bias, (0,), grads[0][0]), (logstd, (0, 0), grads[1][0, 0])):
            def loss_at(number):
                with torch.no_grad():
                    parameter[idx] = number
                    return forward_kl(actor, states, reference).item()

            original = parameter[idx].item()
            estimate = numerical_derivative(loss_at, original)
            loss_at(original)
            self.assertNotAlmostEqual(analytical.item(), 0.)
            self.assertAlmostEqual(analytical.item(), estimate, places=7)
            print("KL gradient AD and FD:", analytical.item(), estimate)

        optimizer = torch.optim.SGD(actor.parameters(), lr=.01)
        for _ in range(2):
            optimizer.zero_grad()
            forward_kl(actor, states, reference).backward()
            optimizer.step()
        for initial, cached in zip(old_copies, reference):
            self.assertFalse(cached.requires_grad)
            self.assertTrue(torch.equal(initial, cached))
        print("KL same, new||old, old||new:", 0., value.item(), reverse.item())
