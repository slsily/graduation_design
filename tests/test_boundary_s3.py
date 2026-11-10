"""S3 actual package/registry integration; CPU only, no CARLA connection."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from s1_support import ROOT, FIX, Writer, HJRStub, fixture, make_policy, run_reference, assert_nested
from frea.scenario import SCENARIO_POLICY_LIST
from frea.scenario.scenario_policy.rl.fppo_adv import FPPOAdv
from frea.scenario.scenario_policy.rl.ppo import PPO

NAMES={'band':'band_legacy','pcpo':'pcpo_legacy','combined':'pcpo_band_legacy','paper':'band_paper_core'}


def build(kind, disabled=False, mode='train', model_path=None):
    suffix=NAMES[kind]
    config=yaml.safe_load((ROOT/('frea/scenario/config/fppo_adv_'+suffix+'_'+mode+'.yaml')).read_text())
    config.update(ROOT_DIR=str(ROOT),seed=0,num_scenario=2,mode='train_scenario' if mode=='train' else 'eval',
        eval_obj='cbv',pretrain_ego='expert',agent_policy='expert',CBV_selection='rule-based',
        dims=[8,8],batch_size=8,train_repeat_times=1)
    if disabled: config.update(band_enabled=False,pcpo_mode='none')
    if model_path: config['model_path']=str(model_path)
    policy=SCENARIO_POLICY_LIST[config['policy_type']](config,Writer())
    reference=make_policy()
    policy.policy.load_state_dict(reference.policy.state_dict())
    policy.value.load_state_dict(reference.value.state_dict())
    policy.map_train_episode=2000
    policy.set_feasibility_policy(HJRStub())
    return policy,config


def capture(policy,episode=1,repeats=1):
    f=fixture(); trace={'logprob':[],'loss':{},'preclip':[],'postclip':[],'parameters':[],'optimizer':[]}
    policy.train_repeat_times=repeats
    with torch.no_grad():
        f['log_probs']=policy.policy.get_logprob_entropy(torch.tensor(f['obs']),torch.tensor(f['actions']))[0].numpy()
    # Exact actor ratio history evaluated against the fixed collection policy.
    logprob=policy.policy.get_logprob_entropy
    def probability(*args):
        value=logprob(*args)
        trace['logprob'].append(value[0].detach().clone())
        trace.setdefault('ratio',[]).append((value[0]-torch.tensor(f['log_probs'])[indices]).exp().detach())
        return value
    policy.policy.get_logprob_entropy=probability
    for name in ('get_advantages_GAE','get_feasibility_advantage_GAE','get_surrogate_advantages'):
        original=getattr(policy,name)
        def wrap(*args,_name=name,_original=original):
            result=_original(*args)
            trace[_name]=result.detach().clone()
            if _name=='get_advantages_GAE':
                trace['shaped_rewards']=args[0].detach().clone()
                trace['critic_target']=(result+args[2]).detach().clone()
            return result
        setattr(policy,name,wrap)
    clip=torch.nn.utils.clip_grad_norm_
    def clipping(parameters,*args,**kwargs):
        parameters=list(parameters)
        trace['preclip'].append(torch.cat([p.grad.flatten() for p in parameters if p.requires_grad]).clone())
        value=clip(parameters,*args,**kwargs)
        trace['postclip'].append(torch.cat([p.grad.flatten() for p in parameters if p.requires_grad]).clone())
        return value
    for optimizer,module in ((policy.value_optim,policy.value),(policy.policy_optim,policy.policy)):
        step=optimizer.step
        def update(*args,_step=step,_module=module,_optim=optimizer,**kwargs):
            result=_step(*args,**kwargs)
            trace['parameters'].append(torch.cat([p.detach().flatten() for p in _module.parameters() if p.requires_grad]).clone())
            trace['optimizer'].append(copy.deepcopy(_optim.state_dict()))
            return result
        optimizer.step=update
    class Buffer:
        reset=False
        def get(self): return f
        def reset_buffer(self): self.reset=True
    class Log(Writer):
        def add_scalar(self,key,value,step):
            if key in ('actor loss','value loss','actor entropy','unsafe ratio'):
                trace['loss'].setdefault(key,[]).append(float(value))
    buffer=Buffer(); indices=torch.tensor(json.loads((FIX/'rollout.json').read_text())['indices'])
    with patch.object(torch,'randint',return_value=indices),patch.object(torch.nn.utils,'clip_grad_norm_',side_effect=clipping):
        policy.train(buffer,Log(),episode)
    trace['reset']=buffer.reset
    return trace


def equal_tree(test,actual,expected):
    if isinstance(expected,torch.Tensor):
        test.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    elif isinstance(expected,dict):
        test.assertEqual(set(actual),set(expected))
        for k in expected: equal_tree(test,actual[k],expected[k])
    elif isinstance(expected,list):
        test.assertEqual(len(actual),len(expected))
        for a,b in zip(actual,expected): equal_tree(test,a,b)
    elif isinstance(expected,float): np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
    else: test.assertEqual(actual,expected)


class S3Integration(unittest.TestCase):
    def setUp(self):
        # Existing CUDA helper ignores explicit MODEL_DEVICE; isolate tests without changing it.
        device=patch.object(torch.cuda,'is_available',return_value=False)
        device.start(); self.addCleanup(device.stop)

    def test_real_registry_config_names_and_inherited_methods(self):
        self.assertIs(SCENARIO_POLICY_LIST['fppo_adv'],FPPOAdv)
        for kind in NAMES:
            p,cfg=build(kind)
            self.assertEqual(p.name,cfg['policy_type'])
            self.assertIs(type(p).get_action,PPO.get_action)
            self.assertIs(type(p).get_feasibility_advantage_GAE,FPPOAdv.get_feasibility_advantage_GAE)
            self.assertIs(type(p).save_model,PPO.save_model)
            self.assertIs(type(p).load_model,PPO.load_model)
            self.assertIn(p.name,p.model_path)
            p.set_mode('eval'); self.assertFalse(p.policy.training)
            p.set_mode('train'); self.assertTrue(p.policy.training)

    def test_full_legacy_update_matches_historical_golden(self):
        for kind in ('band','pcpo','combined'):
            p,_=build(kind)
            with patch('s1_support.make_policy',return_value=p):
                actual=run_reference(kind)
            expected=json.loads((FIX/'golden.json').read_text())[kind]
            # Effective config lives in a local dictionary; old self-field/log layouts are not APIs.
            keys=[k for k in expected if k not in ('effective_band','scalars')]
            assert_nested(self,{k:actual[k] for k in keys},{k:expected[k] for k in keys})
            for key in ('actor loss','value loss','actor entropy','unsafe ratio'):
                np.testing.assert_allclose(actual['scalars'][key],expected['scalars'][key],atol=1e-6,rtol=1e-5)

    def test_all_intermediates_gradients_parameters_and_adam_state_match(self):
        for episode in (1,799,800,1400):
            for kind in ('band','pcpo','combined'):
                with self.subTest(kind=kind,episode=episode):
                    p,cfg=build(kind); saved=copy.deepcopy(cfg); internal=copy.deepcopy(p.boundary_config)
                    equal_tree(self,capture(p,episode,repeats=2),capture(make_policy(kind),episode,repeats=2))
                    self.assertEqual(cfg,saved); self.assertEqual(p.boundary_config,internal)

    def test_disabled_mechanisms_match_actual_baseline(self):
        p,_=build('combined',disabled=True)
        baseline=make_policy(current=True)
        equal_tree(self,capture(p,repeats=2),capture(baseline,repeats=2))

    def test_paper_core_reward_and_actor_update_use_equation_four(self):
        p,_=build('paper'); actual=capture(p)
        from s1_support import paper_band_oracle
        f=fixture(); next_vh=torch.tensor(f['ego_CBV_next_obs'])[:,0,0]
        torch.testing.assert_close(actual['shaped_rewards'],torch.tensor(f['rewards'])+paper_band_oracle(next_vh.tolist()))
        baseline=capture(make_policy(current=True))
        self.assertFalse(torch.allclose(actual['parameters'][1],baseline['parameters'][1]))
        self.assertTrue(all(torch.isfinite(t).all() for t in actual['preclip']))

    def test_checkpoint_roundtrip_actions_parameters_and_optimizers(self):
        for kind in NAMES:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory(prefix='frea-s3-') as directory:
                p,_=build(kind,model_path=directory); capture(p)
                p.save_model(12,'Town02',None)
                # Restore using untouched new instance; no wrappers from capture on this instance.
                restored,_=build(kind,mode='eval',model_path=directory)
                restored.load_model('Town02',episode=12)
                self.assertEqual(restored.continue_episode,12)
                equal_tree(self,restored.policy.state_dict(),p.policy.state_dict())
                equal_tree(self,restored.value.state_dict(),p.value.state_dict())
                equal_tree(self,restored.policy_optim.state_dict(),p.policy_optim.state_dict())
                equal_tree(self,restored.value_optim.state_dict(),p.value_optim.state_dict())
                x=torch.tensor(fixture()['obs'])
                torch.testing.assert_close(restored.policy(x),p.policy(x))
                files=list(Path(directory).rglob('*.torch'))
                self.assertEqual(len(files),1); self.assertIn(p.name,files[0].name)

    def test_feasibility_model_receives_no_gradient_or_update(self):
        class TrainableHJR(torch.nn.Module):
            M=18.
            min_dis_threshold=.1
            def __init__(self):
                super().__init__()
                self.scale=torch.nn.Parameter(torch.tensor(1.))
            def get_feasibility_Vs(self,state):
                return state[:,0,0]*self.scale
        for kind in NAMES:
            p,_=build(kind); hjr=TrainableHJR(); p.set_feasibility_policy(hjr)
            capture(p)
            self.assertIsNone(hjr.scale.grad)
            self.assertEqual(hjr.scale.item(),1.)

    def test_mismatched_config_policy_name_is_rejected(self):
        p,cfg=build('band'); cfg['policy_type']='fppo_adv'
        with self.assertRaises(ValueError): type(p)(cfg,Writer())

    def test_actual_import_baseline_action_matches_frozen(self):
        p,cfg=build('combined',disabled=True); cfg['policy_type']='fppo_adv'
        baseline=FPPOAdv(cfg,Writer()); baseline.policy.load_state_dict(p.policy.state_dict())
        x=torch.tensor(fixture()['obs'])
        torch.testing.assert_close(baseline.policy(x),make_policy().policy(x))

if __name__=='__main__': unittest.main()
