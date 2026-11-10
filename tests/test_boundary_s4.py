import copy
import runpy
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
import yaml
from s1_support import ROOT,HJRStub,Writer

class S4CLI(unittest.TestCase):
    def invoke(self,arguments):
        captured=[]
        class Runner:
            def __init__(self,*configs): captured.append(configs)
            def run(self): pass
            def close(self): pass
        module=types.ModuleType('frea.carla_runner'); module.CarlaRunner=Runner
        video=types.ModuleType('moviepy.video.io.ffmpeg_writer'); video.FFMPEG_VideoWriter=object
        with patch.dict(sys.modules,{'frea.carla_runner':module,'moviepy.video.io.ffmpeg_writer':video}),patch.object(sys,'argv',['scripts/run.py']+arguments):
            runpy.run_path(str(ROOT/'scripts/run.py'),run_name='__main__')
        return captured
    def test_default_config_paths_are_not_iterated_as_characters(self):
        configs=self.invoke([])
        self.assertEqual(len(configs),1)
        self.assertEqual(configs[0][0]['policy_type'],'expert')
        self.assertEqual(configs[0][1]['policy_type'],'standard')
    def test_multiple_configs_and_explicit_single_feasibility_path(self):
        configs=self.invoke(['--agent_cfg','expert.yaml','--scenario_cfg','fppo_adv_train.yaml',
          'fppo_adv_band_legacy_train.yaml','--feasibility_cfg','HJR.yaml','--mode','train_scenario'])
        self.assertEqual(len(configs),2)
        self.assertEqual(configs[1][1]['policy_type'],'fppo_adv_band_legacy')
        self.assertEqual(configs[1][2]['type'],'HJR')
    def test_all_registered_configs_parse_through_actual_cli(self):
        names=['fppo_adv','fppo_adv_band_legacy','fppo_adv_pcpo_legacy','fppo_adv_pcpo_band_legacy','fppo_adv_band_paper_core']
        for mode in ['train_scenario','eval']:
            suffix='train' if mode=='train_scenario' else 'eval'
            configs=self.invoke(['--agent_cfg','expert.yaml','--scenario_cfg']+[name+'_'+suffix+'.yaml' for name in names]+['--mode',mode])
            self.assertEqual([c[1]['policy_type'] for c in configs],names)

class S4RealBuffer(unittest.TestCase):
    def test_real_buffer_transition_contract_and_policy_update(self):
        # Numba needs a writable cache even before RolloutBuffer is imported.
        import os
        os.environ['NUMBA_CACHE_DIR']=str(ROOT/'.cache/numba')
        from frea.gym_carla.rollout_buffer import RolloutBuffer
        from test_boundary_s3 import build
        with patch.object(torch.cuda,'is_available',return_value=False):
            for kind in ('band','pcpo','combined','paper'):
                p,config=build(kind)
                agent=yaml.safe_load((ROOT/'frea/agent/config/expert.yaml').read_text())
                feasibility=yaml.safe_load((ROOT/'frea/feasibility/config/HJR.yaml').read_text())
                buffer=RolloutBuffer(1,'train_scenario',agent,config,feasibility,12,Writer())
                obs=np.zeros((4,6),dtype=np.float32); hjr=np.zeros((3,6),dtype=np.float32); hjr[0,0]=-.25
                action=np.array([.1,-.1],dtype=np.float32)
                logp=p.policy.get_logprob_entropy(torch.tensor(obs.reshape(1,24)),torch.tensor(action[None]))[0].item()
                for i in range(13):
                    info={'CBVs_obs':{10:obs},'ego_CBV_obs':{10:hjr},'ego_CBV_dis':{10:1.}}
                    nxt=dict(info,CBVs_reward={10:.2},CBVs_truncated={10:False},CBVs_terminated={10:i==12})
                    buffer.store([np.zeros((1,3)),([{10:action}],[{10:logp}]),None,None,None,None], [[info],[nxt]])
                self.assertTrue(buffer.scenario_full)
                batch=buffer.get(); self.assertEqual(batch['obs'].shape,(12,24))
                self.assertEqual(batch['ego_CBV_obs'].shape,(12,3,6))
                # Existing buffer truncates a trajectory when full, retaining only its prefix.
                self.assertEqual(batch['dones'].sum(),0)
                p.batch_size=12
                p.train(buffer,Writer(),2)
                self.assertEqual(buffer.scenario_pos,0)
                self.assertTrue(all(torch.isfinite(v).all() for v in p.policy.parameters()))

if __name__=='__main__': unittest.main()
