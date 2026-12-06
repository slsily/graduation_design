import hashlib
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from s1_support import FIX, OLD, PROVENANCE, make_policy, paper_band_oracle, run_reference

class BoundaryMathOracles(unittest.TestCase):
    def test_paper_band_hand_values(self):
        torch.testing.assert_close(paper_band_oracle([-1,-.5,-.25,0,.25]),
                                   torch.tensor([-.25,0,1,0,-.5]))

    def test_legacy_band_and_combined_hand_values(self):
        # YAML weights .8/.2/1.2; epsilon=scales=.5, before train schedule.
        for kind in ('band','combined'):
            with self.subTest(kind=kind):
                p=make_policy(kind)
                actual=p._compute_boundary_band_shaping(torch.tensor([-2.,-1.,-.5,-.25,0.,.25,2.]))[0]
                torch.testing.assert_close(actual,torch.tensor([-1.8,-.2,0.,.4,.8,-.3,-4.8]))
                self.assertNotEqual(actual[4].item(),paper_band_oracle([0.])[0].item())

    def test_constraint_uses_distance_and_unsafe_constant(self):
        for kind in ('pcpo','combined'):
            p=make_policy(kind)
            g=p._compute_constraint_g(torch.tensor([-.1,0.,.2]),torch.tensor([.2,.05,8.]))
            torch.testing.assert_close(g,torch.tensor([-.11,.04,-.1]))

    def test_extended_barrier_value_and_derivative(self):
        for kind in ('pcpo','combined'):
            p=make_policy(kind); threshold=-1/400
            g=torch.tensor([-.1,threshold,.02],dtype=torch.float64,requires_grad=True)
            b=p._extended_log_barrier(g)
            expected=torch.tensor([-math.log(.1)/20,-math.log(1/400)/20,
                                   20*.02-math.log(1/400)/20+1/20],dtype=torch.float64)
            torch.testing.assert_close(b,expected,atol=1e-7,rtol=1e-6)
            torch.testing.assert_close(torch.autograd.grad(b.sum(),g)[0],torch.tensor([.5,20.,20.],dtype=torch.float64))

    def test_intrinsic_absolute_advantage_and_safe_gate(self):
        p=make_policy('pcpo'); g=torch.tensor([-.2,-.2,-.2])
        bonus=p._compute_constraint_intrinsic_reward(g,torch.tensor([-.1,-.1,.1]),torch.tensor([.3,-.3,.3]))
        expected=1/(1+math.exp(-.3*(.01-.2)))*math.tanh(.3/(.2+1e-8))
        torch.testing.assert_close(bonus,torch.tensor([expected,expected,0.]))
        result=p.get_surrogate_advantages(torch.tensor([.3,.3,.3,.3]),torch.ones(4),
            torch.tensor([-.1,-.1,.1,.1]),torch.tensor([-.1,.1,-.1,.1]),torch.full((4,),-.2))
        torch.testing.assert_close(result,torch.tensor([1+.1*expected,.3,.3,.3]))

    def test_detached_barrier_changes_loss_not_actor_gradient(self):
        p=make_policy('pcpo'); barrier=p._extended_log_barrier(torch.tensor([-.1,.02])).mean().detach()
        theta=torch.tensor(.2,requires_grad=True)
        loss=theta.square()
        self.assertNotEqual(loss.item(),(loss-.1*barrier).item())
        torch.testing.assert_close(torch.autograd.grad(loss,theta,retain_graph=True)[0],
                                   torch.autograd.grad(loss-.1*barrier,theta)[0])

    def test_real_legacy_train_barrier_is_gradient_disconnected(self):
        # Perturb barrier only; eta also scales intrinsic, so do not change eta.
        from s1_support import classes
        for kind in ('pcpo', 'combined'):
            normal=run_reference(kind)
            original_factory=make_policy
            def factory(requested, current=False):
                p=original_factory(requested,current)
                original=p._extended_log_barrier
                p._extended_log_barrier=lambda g: 7*original(g)
                return p
            with patch('s1_support.make_policy',side_effect=factory):
                changed=run_reference(kind)
            self.assertNotAlmostEqual(normal['scalars']['actor loss'],changed['scalars']['actor loss'])
            torch.testing.assert_close(torch.tensor(normal['actor_clipped_gradient']),
                                       torch.tensor(changed['actor_clipped_gradient']))
            torch.testing.assert_close(torch.tensor(normal['actor_parameters']),
                                       torch.tensor(changed['actor_parameters']))

    def test_real_legacy_train_intrinsic_changes_actor_gradient(self):
        for kind in ('pcpo', 'combined'):
            normal=run_reference(kind)
            def factory(requested, current=False):
                p=make_policy(requested,current)
                p._compute_constraint_intrinsic_reward=lambda g,v,a: torch.zeros_like(a)
                return p
            with patch('s1_support.make_policy',side_effect=factory):
                changed=run_reference(kind)
            self.assertFalse(torch.allclose(torch.tensor(normal['actor_clipped_gradient']),
                                           torch.tensor(changed['actor_clipped_gradient'])))

    def test_sample_kl_direction_and_live_gradient(self):
        # Exact quadrature of a quadratic log-density ratio for N(0,1).
        actions=torch.tensor([-1.,1.],dtype=torch.float64)
        mean=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
        old=torch.distributions.Normal(0.,1.); new=torch.distributions.Normal(mean,2.)
        sample=(old.log_prob(actions)-new.log_prob(actions)).mean()
        expected=math.log(2)+(1+.3**2)/8-.5
        self.assertAlmostEqual(sample.item(),expected,places=6)
        reverse=-math.log(2)+(4+.3**2)/2-.5
        self.assertNotAlmostEqual(sample.item(),reverse,places=4)
        self.assertAlmostEqual(torch.autograd.grad(sample,mean)[0].item(),.3/4,places=6)

    def test_actual_train_schedule_boundaries(self):
        for episode in (0,799,800,2000):
            a=run_reference('band',episode=episode)['effective_band']
            b=run_reference('combined',episode=episode)['effective_band']
            if episode<800:
                self.assertAlmostEqual(a['band_eps'],1.)
                self.assertAlmostEqual(a['band_w'],1.2+.3*episode/800)
                self.assertAlmostEqual(b['band_far_w'],.6)
            else:
                t=(episode-800)/1200
                self.assertAlmostEqual(a['band_eps'],1-.2*t)
                self.assertAlmostEqual(a['band_w'],1.2)
                self.assertAlmostEqual(b['band_far_w'],.6-.2*t)
            self.assertAlmostEqual(a['band_far_scale'],.5*a['band_eps'])
            self.assertAlmostEqual(b['band_eps'],.5)

class ReferenceSafety(unittest.TestCase):
    def test_snapshot_hashes(self):
        for entry in PROVENANCE['sources'].values():
            self.assertEqual(hashlib.sha256((FIX/entry['snapshot']).read_bytes()).hexdigest(),entry['sha256'])

    def test_old_tree_write_guard(self):
        # Audit hook raises before filesystem mutation; this path must never exist.
        target=OLD/'S1_FORBIDDEN_WRITE_PROBE'
        self.assertFalse(target.exists())
        with self.assertRaises(PermissionError):
            target.write_text('forbidden')
        self.assertFalse(target.exists())

if __name__=='__main__': unittest.main()
