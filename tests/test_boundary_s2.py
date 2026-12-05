"""S2 tests load the actual new module without importing the CARLA registry."""
import importlib.util
import unittest

import torch
import yaml
from s1_support import ROOT, paper_band_oracle

path = ROOT/'frea/scenario/scenario_policy/rl/boundary_objectives.py'
spec = importlib.util.spec_from_file_location('s2_boundary_objectives', path)
objectives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(objectives)


def config(kind, mode='train'):
    return yaml.safe_load((ROOT/('frea/scenario/config/fppo_adv_'+kind+'_'+mode+'.yaml')).read_text())


class S2Configuration(unittest.TestCase):
    def test_train_eval_pairs_and_distinct_model_paths(self):
        paths=set()
        for kind in ('band_paper_core','pcpo_proxy','pcpo_band_proxy'):
            train, evaluation=config(kind),config(kind,'eval')
            self.assertEqual(train['policy_type'],'fppo_adv_'+kind)
            self.assertEqual(train['model_path'],evaluation['model_path'])
            paths.add(train['model_path'])
            for key in train:
                if key.startswith(('band_', 'pcpo_')):
                    self.assertEqual(train[key],evaluation[key],key)
            self.assertEqual(train['scenario_state_shape'],[4,6])
            self.assertEqual(train['gamma'],.98)
            self.assertEqual(train['reward_shaping'],False)
        self.assertEqual(len(paths),3)
        self.assertNotIn('frea/scenario/scenario_data/model_ckpt/fppo_adv',paths)

class S2BandKernels(unittest.TestCase):

    def test_paper_reward_matches_independent_oracle(self):
        cfg=config('band_paper_core'); params=objectives.resolve_band_parameters(cfg,1)
        x=torch.tensor([-1.,-.5001,-.5,-.25,-.0001,0.,.0001,.25])
        torch.testing.assert_close(objectives.paper_band_reward(x,params),paper_band_oracle(x.tolist()))
        self.assertEqual(objectives.paper_band_reward(torch.tensor([0.]),params).item(),0)

    def test_paper_profile_has_only_core_and_shape_mismatch_rejected(self):
        cfg=config('band_paper_core'); x=torch.tensor([-.8,-.25,.2])
        parts=objectives.band_reward_components(x,x,cfg,2000,.98)
        self.assertTrue(all(parts[k].count_nonzero()==0 for k in ('entry','stay','potential')))
        with self.assertRaises(ValueError):
            objectives.band_reward_components(x,x[:,None],cfg,1,.98)
if __name__=='__main__': unittest.main()
