"""Explicit reference capture, never called by tests; writes only with --write."""
import argparse
import hashlib
import json
import platform
import torch
from s1_support import FIX, run_reference

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',required=True)
    parser.parse_args()
    result={kind:run_reference(kind) for kind in ('base','band','pcpo','combined')}
    (FIX/'golden.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    metadata={'python':platform.python_version(),'torch':torch.__version__,'device':'cpu',
        'note':'Frozen-source characterization, not independent mathematical proof or CARLA reproduction',
        'sha256':{name:hashlib.sha256((FIX/name).read_bytes()).hexdigest()
                  for name in ('rollout.json','golden.json','provenance.json')}}
    (FIX/'capture_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
