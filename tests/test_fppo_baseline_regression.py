import ast
import json
import unittest
import torch
from s1_support import ROOT, FIX, make_policy, fixture, gae_oracle, run_reference, assert_nested, source

class BaselineRegression(unittest.TestCase):
    def test_reward_gae_termination_and_truncation(self):
        p=make_policy(current=True)
        r=torch.tensor([1.,2.,3.]); v=torch.tensor([.1,.2,.3]); nv=torch.tensor([.2,.3,.4])
        done=torch.tensor([0.,1.,1.]); term=torch.tensor([0.,1.,0.])
        expected=gae_oracle(r.tolist(),v.tolist(),nv.tolist(),done.tolist(),term.tolist())
        torch.testing.assert_close(p.get_advantages_GAE(r,1-done,v,nv,1-term),expected)
        self.assertAlmostEqual(expected[-1].item(),3+.98*.4-.3,places=6)

    def test_feasibility_gae_distance_crossing(self):
        p=make_policy(current=True)
        v=torch.tensor([-.3,.2,-.4]); nxt=torch.tensor([-.2,-.1,.3])
        d=torch.tensor([.05,.2,.2]); nd=torch.tensor([.2,.1,.2]); undone=torch.tensor([1.,0.,0.])
        expected=torch.tensor([-.3-18+.98*.98*(.2+.1),.3,-.7])
        torch.testing.assert_close(p.get_feasibility_advantage_GAE(v,nxt,d,nd,undone),expected)

    def test_switch_all_four_cases_including_zero(self):
        p=make_policy(current=True)
        out=p.get_surrogate_advantages(torch.tensor([10.,20.,30.,40.]),torch.tensor([1.,2.,3.,4.]),
            torch.tensor([0.,-.1,.1,.1]),torch.tensor([0.,.1,-.1,.1]))
        torch.testing.assert_close(out,torch.tensor([1.,20.,30.,40.]))

    def test_deterministic_action_matches_frozen_baseline(self):
        a=make_policy(current=True); b=make_policy(); obs=fixture()['obs']
        infos=[{'CBVs_obs':{11:obs[0].reshape(4,6)}},{'CBVs_obs':{22:obs[1].reshape(4,6)}}]
        actual=a.get_action(None,infos,True); expected=b.get_action(None,infos,True)
        for i,key in [(0,11),(1,22)]:
            torch.testing.assert_close(torch.tensor(actual[0][i][key]),torch.tensor(expected[0][i][key]))
        self.assertEqual(a.get_action(None,[{'CBVs_obs':{}}],True),([{}],[{}]))

    def test_existing_registry_keys_remain_available(self):
        # Inspect registration without importing CARLA-dependent package initialization.
        tree=ast.parse((ROOT/'frea/scenario/__init__.py').read_text(encoding='utf-8-sig'))
        registration=next(n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='SCENARIO_POLICY_LIST' for t in n.targets))
        keys={ast.literal_eval(k) for k in registration.keys}
        self.assertTrue({'standard','scenic','ppo','fppo_adv','fppo_rs'}.issubset(keys))

    def test_current_train_matches_frozen_golden(self):
        expected=json.loads((FIX/'golden.json').read_text())['base']
        assert_nested(self,run_reference('base',current=True),expected)

    def test_current_train_matches_frozen_body(self):
        assert_nested(self,run_reference('base',current=True),run_reference('base'))

if __name__=='__main__': unittest.main()
