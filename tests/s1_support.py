"""S1 test-only harness. Loads class bodies without package/CARLA side effects."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'tests/fixtures/boundary'
PROVENANCE = json.loads((FIX / 'provenance.json').read_text())
OLD = Path(PROVENANCE['old_root']).resolve()
sys.dont_write_bytecode = True
torch.set_num_threads(1)


def _under_old(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return False
    try:
        Path(os.fsdecode(value)).resolve().relative_to(OLD)
        return True
    except ValueError:
        return False


def protect_old(event, args):
    """Process-local audit guard: deny write opens and filesystem mutations in O."""
    if event == 'open':
        path, mode, flags = args
        writing = (mode and any(c in mode for c in 'wax+')) or (
            flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and _under_old(path):
            raise PermissionError('S1 forbids old-project writes')
    if event in {'os.remove', 'os.rmdir', 'os.mkdir', 'os.rename', 'os.link',
                 'os.symlink', 'os.chmod', 'os.utime', 'os.truncate'}:
        if any(_under_old(p) for p in args[:2]):
            raise PermissionError('S1 forbids old-project mutations')


sys.addaudithook(protect_old)


def source(key, current=False):
    entry = PROVENANCE['sources'][key]
    current_paths = {
        'net': 'frea/gym_carla/net.py',
        'base_policy': 'frea/scenario/scenario_policy/base_policy.py',
        'baseline_ppo': 'frea/scenario/scenario_policy/rl/ppo.py',
        'baseline_fppo': 'frea/scenario/scenario_policy/rl/fppo_adv.py',
    }
    # Preserve historical provenance; resolve live sources from this checkout.
    path = ROOT / current_paths[key] if current else FIX / entry['snapshot']
    data = path.read_bytes()
    if not current and hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise AssertionError('reference snapshot changed: ' + key)
    return data.decode('utf-8-sig')


def definitions(text, namespace):
    tree = ast.parse(text)
    # Execute exact original function/class AST nodes; skip imports/top-level side effects.
    nodes = [x for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<S1 isolated source>', 'exec'), namespace)


def classes(current=False):
    ns = dict(torch=torch, nn=nn, np=np, math=math, Tensor=torch.Tensor,
              Normal=torch.distributions.Normal, deepcopy=copy.deepcopy, os=os,
              CUDA=lambda x: x, CPU=lambda x: x.detach().cpu().numpy())
    definitions(source('net', current), ns)
    definitions(source('base_policy', current), ns)
    definitions(source('baseline_ppo', current), ns)
    definitions(source('baseline_fppo', current), ns)
    baseline = ns['FPPOAdv']
    ns = dict(ns)  # Keep baseline methods' globals bound to baseline PPO.
    definitions(source('legacy_ppo'), ns)
    for key in ('band', 'pcpo', 'combined'):
        definitions(source(key), ns)
    return dict(base=baseline, band=ns['FPPOAdvBand'], pcpo=ns['FPPOAdvPCPO'],
                combined=ns['FPPOAdvPCPOBand'])


class Writer:
    def __init__(self):
        self.scalars = {}
    def add_scalar(self, key, value, step):
        self.scalars[key] = float(value)
    def log(self, *args, **kwargs):
        pass


class HJRStub:
    """Fixed Vh lookup in supplied fixture; does not pretend to be a learned HJR."""
    M = 18.
    min_dis_threshold = .1
    def get_feasibility_Vs(self, state):
        return state[:, 0, 0]


def make_policy(kind='base', current=False):
    config = dict(gamma=.98, policy_lr=3e-4, value_lr=3e-4, seed=0,
        train_repeat_times=1, scenario_state_dim=24, scenario_action_dim=2,
        clip_epsilon=.2, batch_size=8, lambda_gae_adv=.98, lambda_entropy=.01,
        train_episode={'Town02':2000}, dims=[8,8], model_type='cbv', CBV_selection='rule-based',
        ROOT_DIR=str(ROOT), model_path='tests/unused-model-path', scenario_id=9,
        mode='train_scenario', agent_policy='expert', num_scenario=2)
    if kind != 'base':
        cfg = yaml.safe_load(source(kind+'_config'))
        config.update({k:v for k,v in cfg.items() if k.startswith(('band_', 'pcpo_'))})
    torch.manual_seed(1729)
    p = classes(current)[kind](config, Writer())
    # Explicit deterministic weights: independent of random initializer versions.
    with torch.no_grad():
        for module in (p.policy, p.value):
            for parameter in module.parameters():
                if parameter.requires_grad:
                    parameter.copy_((torch.arange(parameter.numel()).reshape(parameter.shape)%13-6)*.01)
    p.map_train_episode = 2000
    p.set_feasibility_policy(HJRStub())
    return p


def fixture():
    f = json.loads((FIX/'rollout.json').read_text())
    return {k:np.asarray(v,dtype=np.float32) for k,v in f.items()
            if isinstance(v,list) and k != 'indices'}


def norm(x):
    return (x-x.mean())/(x.std()+1e-5)


def gae_oracle(rewards, values, next_values, dones, terminated, gamma=.98, lam=.98):
    """Independent scalar math, not a call to production GAE."""
    result = [0.]*len(rewards)
    carry = 0.
    for i in reversed(range(len(rewards))):
        delta = rewards[i]+gamma*(1-terminated[i])*next_values[i]-values[i]
        carry = delta+gamma*lam*(1-dones[i])*carry
        result[i]=carry
    return torch.tensor(result,dtype=torch.float32)


def paper_band_oracle(values):
    # Independent scalar Eq.(4), weights (1,.5,2), epsilon=.5.
    return torch.tensor([1-abs(v+.25)/.25 if -.5<=v<=0 else
                         -.5*(abs(v)-.5) if v<-.5 else -2*v for v in values])


def run_reference(kind='base', current=False, episode=1):
    """Run exact frozen/current train body in memory. Never save/load a model."""
    p=make_policy(kind,current); batch=fixture(); trace={}
    with torch.no_grad():
        batch['log_probs']=p.policy.get_logprob_entropy(torch.tensor(batch['obs']),
            torch.tensor(batch['actions']))[0].numpy()
    for name in ('get_advantages_GAE','get_feasibility_advantage_GAE','get_surrogate_advantages'):
        original=getattr(p,name)
        def wrap(*args, _original=original, _name=name):
            value=_original(*args)
            trace[_name]=value.detach().tolist()
            if _name=='get_advantages_GAE':
                trace['shaped_rewards']=args[0].tolist()
                trace['critic_target']=(value+args[2]).tolist()
            return value
        setattr(p,name,wrap)
    for label,module,optimizer in [('actor',p.policy,p.policy_optim),('critic',p.value,p.value_optim)]:
        original=optimizer.step
        def step(*args,_original=original,_module=module,_label=label,**kwargs):
            trace[_label+'_clipped_gradient']=torch.cat([v.grad.flatten() for v in _module.parameters()
                if v.requires_grad]).tolist()
            result=_original(*args,**kwargs)
            trace[_label+'_parameters']=torch.cat([v.detach().flatten() for v in _module.parameters()
                if v.requires_grad]).tolist()
            return result
        optimizer.step=step
    class Buffer:
        reset=False
        def get(self): return batch
        def reset_buffer(self): self.reset=True
    buffer=Buffer(); writer=Writer()
    indices=json.loads((FIX/'rollout.json').read_text())['indices']
    with patch.object(torch,'randint',return_value=torch.tensor(indices)):
        p.train(buffer,writer,episode)
    trace['scalars']=writer.scalars
    trace['reset']=buffer.reset
    trace['effective_band']={k:float(v) for k,v in vars(p).items() if k.startswith('band_') and isinstance(v,(int,float))}
    return trace


def assert_nested(test, actual, expected):
    if isinstance(expected,dict):
        test.assertEqual(set(actual),set(expected))
        for key in expected: assert_nested(test,actual[key],expected[key])
    elif isinstance(expected,list):
        test.assertTrue(np.isfinite(actual).all())
        test.assertTrue(np.isfinite(expected).all())
        np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
    elif isinstance(expected,bool): test.assertEqual(actual,expected)
    else: np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)

