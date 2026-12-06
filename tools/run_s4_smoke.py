"""Bounded S4 smoke wrapper around the real CLI/Runner; writes only workspace artifacts."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'.cache/numba')
os.environ['PYTHONUNBUFFERED']='1'

import argparse
import hashlib
import json
import traceback
import numpy as np
import torch
from frea.carla_runner import CarlaRunner
import frea.carla_runner as runner_module
import runpy

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',choices=['fppo_adv','fppo_adv_band_paper_core'])
    parser.add_argument('mode',choices=['train','eval'])
    parser.add_argument('--agent',choices=['expert','plant'],default='expert')
    parser.add_argument('--town',choices=['Town02','Town05'],default='Town02')
    args=parser.parse_args()
    tag='' if (args.town,args.agent)==('Town02','expert') else '_'+args.town+'_'+args.agent
    result={'town':args.town,'agent':args.agent,'policy':args.policy,'mode':args.mode,'scope':'current Baseline environment + migration smoke', 'updates':[],'loads':[]}
    holder=[]
    class SmokeRunner(CarlaRunner):
        def __init__(self,*configs):
            super().__init__(*configs); holder.append(self)
            cache=ROOT/'.cache/carla-client'; cache.mkdir(parents=True,exist_ok=True)
            self.client.set_files_base_folder(str(cache))
            policy=self.scenario_policy
            original_load=policy.load_model
            def load(map_name,episode=None):
                original_load(map_name,episode)
                result['loads'].append({'town':map_name,'episode':policy.continue_episode,'model_path':policy.model_path,'name':policy.name})
                if self.mode=='eval' and policy.continue_episode==0:
                    raise FileNotFoundError('Smoke evaluation requires its trained checkpoint')
            policy.load_model=load
            original_train=policy.train
            def train(buffer,writer,episode):
                batch=buffer.get()
                if not all(np.isfinite(x).all() for x in batch.values()):
                    raise FloatingPointError('nonfinite real rollout')
                before=torch.cat([p.detach().flatten().cpu() for p in policy.policy.parameters()]).clone()
                original_train(buffer,writer,episode)
                after=torch.cat([p.detach().flatten().cpu() for p in policy.policy.parameters()])
                if not torch.isfinite(after).all(): raise FloatingPointError('nonfinite actor')
                record={'episode':episode,'rollout_size':len(batch['rewards']),'actor_delta_max':float((after-before).abs().max()),'finite':True}
                result['updates'].append(record); print('S4_UPDATE',record,flush=True)
            policy.train=train
    runner_module.CarlaRunner=SmokeRunner
    agent_cfg='expert.yaml' if args.agent=='expert' else str(ROOT/'log/s4_smoke/configs/plant_smoke.yaml')
    sys.argv=['scripts/run.py','--agent_cfg',agent_cfg,'--scenario_cfg',str(ROOT/('log/s4_smoke/configs/'+args.policy+tag+'_'+args.mode+'.yaml')),
      '--feasibility_cfg',str(ROOT/'log/s4_smoke/configs/HJR_smoke.yaml'),'--mode','train_scenario' if args.mode=='train' else 'eval',
      '--seed','0','--device','cuda:0','--threads','4','--num_scenario','1','--port','2010','--tm_port','8010',
      '--pretrain_ego',args.agent,'--output_dir','log/s4_smoke/runtime/'+args.policy+tag]
    try:
        context=runpy.run_path(str(ROOT/'scripts/run.py'),run_name='__main__')
        if context.get('err_list'):
            raise RuntimeError('CLI reported failure: '+str(context['err_list']))
        if args.mode=='train' and not any(x['actor_delta_max']>0 for x in result['updates']):
            raise RuntimeError('Smoke requires at least one nonzero actor update')
        result['ok']=True
        # Existing CLI stores swallowed exceptions in err_list; capture them explicitly via returned globals below.
    except Exception:
        result['ok']=False; result['error']=traceback.format_exc(); raise
    finally:
        for runner in holder:
            if runner.world is not None:
                try:
                    settings=runner.world.get_settings()
                    if settings.synchronous_mode:
                        settings.synchronous_mode=False; runner.world.apply_settings(settings)
                except Exception as error: result['cleanup_error']=repr(error)
        files=list((ROOT/'log/s4_smoke/models'/(args.policy+tag)).rglob('*.torch'))
        result['checkpoints']=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
        reports = ROOT/'log/s4_smoke/reports'
        reports.mkdir(parents=True, exist_ok=True)
        (reports/(args.policy+tag+'_'+args.mode+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
