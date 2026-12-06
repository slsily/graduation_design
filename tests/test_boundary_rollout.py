import json
import unittest
import torch
from s1_support import FIX, fixture, make_policy, norm, gae_oracle, paper_band_oracle, run_reference, assert_nested

class HistoricalRolloutReferences(unittest.TestCase):
    def test_three_historical_train_bodies_match_frozen_outputs(self):
        golden=json.loads((FIX/'golden.json').read_text())
        for kind in ('band','pcpo','combined'):
            with self.subTest(kind=kind):
                assert_nested(self,run_reference(kind),golden[kind])

    def test_repeated_reference_is_deterministic(self):
        for kind in ('band','pcpo','combined'):
            assert_nested(self,run_reference(kind),run_reference(kind))

class BandActorPath(unittest.TestCase):
    def pipeline(self, band, rewards=None, dones=None):
        p=make_policy(current=True); f=fixture()
        t=lambda key:torch.tensor(f[key])
        vh=t('ego_CBV_obs')[:,0,0]; nxt=t('ego_CBV_next_obs')[:,0,0]
        done=t('dones') if dones is None else dones
        r=t('rewards') if rewards is None else rewards
        values=torch.linspace(-.2,.3,8); nv=torch.linspace(-.1,.4,8)
        raw=p.get_advantages_GAE(r+band,1-done,values,nv,1-t('terminated'))
        feas=p.get_feasibility_advantage_GAE(vh,nxt,t('ego_CBV_dis'),t('ego_CBV_next_dis'),1-done)
        selected=p.get_surrogate_advantages(norm(feas),norm(raw),vh,nxt)
        # Independent per-sample log ratios expose which samples directly affect actor loss.
        log_ratio=torch.zeros(8,requires_grad=True); ratio=log_ratio.exp()
        loss=-torch.minimum(ratio*selected,ratio.clamp(.8,1.2)*selected).mean()
        gradient=torch.autograd.grad(loss,log_ratio)[0]
        return raw,selected,gradient,raw+values

    def test_band_through_gae_switch_and_actor_all_four_transitions(self):
        f=fixture(); nxt=torch.tensor(f['ego_CBV_next_obs'])[:,0,0]
        for mode in ('paper','legacy'):
            with self.subTest(mode=mode):
                band=paper_band_oracle(nxt.tolist()) if mode=='paper' else make_policy('band')._compute_boundary_band_shaping(nxt)[0]
                plain=self.pipeline(torch.zeros(8)); shaped=self.pipeline(band)
                # SS at 0,4; SU at 1,5; UU at 2,6; US at 3,7.
                self.assertFalse(torch.allclose(shaped[1][[0,4]],plain[1][[0,4]]))
                self.assertFalse(torch.allclose(shaped[2][[0,4]],plain[2][[0,4]]))
                for indices in ([1,5],[2,6],[3,7]):
                    torch.testing.assert_close(shaped[1][indices],plain[1][indices])
                    torch.testing.assert_close(shaped[2][indices],plain[2][indices])
                self.assertFalse(torch.allclose(shaped[3],plain[3]))
                expected=gae_oracle((torch.tensor(f['rewards'])+band).tolist(),
                    torch.linspace(-.2,.3,8).tolist(),torch.linspace(-.1,.4,8).tolist(),
                    f['dones'].tolist(),f['terminated'].tolist())
                torch.testing.assert_close(shaped[0],expected)

    def test_unsafe_step_reward_propagates_to_previous_safe_step(self):
        # Alter only a SU reward. It is masked at its own actor sample, but GAE carries it to SS.
        zero=torch.zeros(8); perturb=zero.clone(); perturb[1]=1
        plain=self.pipeline(zero); changed=self.pipeline(perturb)
        self.assertAlmostEqual((changed[0]-plain[0])[0].item(),.98*.98,places=5)
        torch.testing.assert_close(changed[2][1],plain[2][1])
        self.assertNotAlmostEqual(changed[2][0].item(),plain[2][0].item(),places=5)
        # No GAE crossing the true trajectory boundary at 3.
        torch.testing.assert_close(changed[0][4:],plain[0][4:])

    def test_normalization_can_couple_trajectories_without_gae_crossing(self):
        plain=self.pipeline(torch.zeros(8)); band=torch.zeros(8); band[1]=2
        changed=self.pipeline(band)
        torch.testing.assert_close(changed[0][4:],plain[0][4:])
        self.assertNotAlmostEqual(changed[1][4].item(),plain[1][4].item(),places=5)

    def test_actual_actor_parameter_gradient_and_clipping(self):
        p=make_policy(current=True); f=fixture(); states=torch.tensor(f['obs']); actions=torch.tensor(f['actions'])
        base=self.pipeline(torch.zeros(8))[1]
        band=paper_band_oracle(torch.tensor(f['ego_CBV_next_obs'])[:,0,0].tolist())
        shaped=self.pipeline(band)[1]
        old=p.policy.get_logprob_entropy(states,actions)[0].detach()
        def gradients(adv):
            logp,_=p.policy.get_logprob_entropy(states,actions); ratio=(logp-old).exp()
            loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            return torch.cat([g.flatten() for g in torch.autograd.grad(loss,[x for x in p.policy.parameters() if x.requires_grad])])
        self.assertFalse(torch.allclose(gradients(base),gradients(shaped)))
        # Positive advantage with upper-clipped rho contributes zero local gradient.
        z=torch.tensor([0.,.4],requires_grad=True); rho=z.exp(); adv=torch.ones(2)
        loss=-torch.minimum(rho*adv,rho.clamp(.8,1.2)*adv).sum()
        torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.tensor([-1.,0.]))

if __name__=='__main__': unittest.main()
