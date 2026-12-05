"""Run four bounded, serial Town02/Expert checks with an owned CARLA server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ('fppo_adv_pcpo_proxy', 'fppo_adv_pcpo_band_proxy')
PORT, TM_PORT = 2026, 8026
HJR_DIR = ROOT / 'frea/feasibility/model_ckpt/min_dis_threshold_0.1_seed0/Scenario9_Town02'
HJR_CKPT = HJR_DIR / 'model.HJR.2000000.torch'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_child(output, policy_name, mode):
    os.environ['NUMBA_CACHE_DIR'] = str(ROOT / '.cache/numba')
    import joblib
    import numpy as np
    import torch
    import frea.carla_runner as runner_module
    from frea.scenario.scenario_policy.rl import pcpo_proxy

    status = dict(policy=policy_name, mode=mode, updates=[], loads=[])
    checkpoint_root = output / 'models' / policy_name
    cache = output / 'client-cache'
    cache.mkdir(exist_ok=True)
    active = []
    terms = []
    original_cost = pcpo_proxy.cost_surrogate

    def flat_parameters(actor):
        return torch.cat([p.detach().view(-1).cpu() for p in actor.parameters()])

    class ProxySmokeRunner(runner_module.CarlaRunner):
        def __init__(self, *configs):
            super().__init__(*configs)
            active.append(self)
            self.client.set_files_base_folder(str(cache))
            self.client.set_timeout(35.0)
            policy = self.scenario_policy
            original_load, original_train = policy.load_model, policy.train

            def load(map_name, episode=None):
                original_load(map_name, episode)
                status['loads'].append(policy.continue_episode)
                if mode == 'eval' and policy.continue_episode != 3:
                    raise FileNotFoundError('Evaluation must load episode 3 from this smoke run')

            def train(buffer, writer, episode):
                data = buffer.get()
                if not all(np.isfinite(x).all() for x in data.values()):
                    raise ValueError('Nonfinite CARLA rollout')
                before = flat_parameters(policy.policy)
                hjr_before = [p.detach().clone() for p in self.feasibility_policy.Vh_net.parameters()]
                start = len(terms)

                def trace_cost(ratio, returns):
                    cost = original_cost(ratio, returns)
                    gradient = torch.autograd.grad(policy.proxy_params['cost_weight'] * cost,
                        [p for p in policy.policy.parameters() if p.requires_grad], retain_graph=True)
                    norm = torch.linalg.vector_norm(torch.cat([v.flatten() for v in gradient]))
                    terms.append(dict(actor_cost_gradient_norm=float(norm),
                                      ratio_max_deviation=float((ratio.detach() - 1).abs().max())))
                    return cost

                class Writer:
                    def add_scalar(self, key, value, step):
                        if key.startswith('pcpo_proxy/'):
                            diagnostics.setdefault(key, []).append(float(value))
                        writer.add_scalar(key, value, step)

                diagnostics = {}
                pcpo_proxy.cost_surrogate = trace_cost
                try:
                    original_train(buffer, Writer(), episode)
                finally:
                    pcpo_proxy.cost_surrogate = original_cost
                after = flat_parameters(policy.policy)
                frozen = all(torch.equal(a, b) for a, b in
                             zip(hjr_before, self.feasibility_policy.Vh_net.parameters()))
                status['updates'].append(dict(episode=episode, n=len(data['rewards']), hjr_frozen=frozen,
                    hjr_episode=self.feasibility_policy.continue_episode, actor_delta=float((after - before).abs().max()),
                    losses=diagnostics, actor_cost_terms=terms[start:]))

            policy.load_model = load
            policy.train = train

    runner_module.CarlaRunner = ProxySmokeRunner
    mode_flag = 'train_scenario' if mode == 'train' else 'eval'
    results_dir = output / 'runtime' / policy_name
    sys.argv = ['scripts/run.py', '--agent_cfg', 'expert.yaml', '--scenario_cfg',
                str(output / 'configs' / f'{policy_name}_{mode}.yaml'),
                '--feasibility_cfg', 'HJR.yaml', '--mode', mode_flag, '--seed', '0',
                '--device', 'cuda:0', '--threads', '4', '--num_scenario', '1',
                '--port', str(PORT), '--tm_port', str(TM_PORT), '--pretrain_ego', 'expert',
                '--output_dir', str(results_dir.relative_to(ROOT))]
    try:
        context = runpy.run_path(str(ROOT / 'scripts/run.py'), run_name='__main__')
        if context.get('err_list'):
            raise RuntimeError(str(context['err_list']))
        files = sorted(checkpoint_root.rglob('model.*.torch'))
        status['checkpoints'] = {str(f.relative_to(ROOT)): sha256(f) for f in files}
        if not any(p.name == f'model.{policy_name}.cbv.0003.torch' for p in files):
            raise FileNotFoundError('Episode 3 checkpoint missing')
        if mode == 'train':
            if not any(u['actor_delta'] > 0 and u['hjr_frozen'] and u['hjr_episode'] == 2_000_000
                       and any(t['actor_cost_gradient_norm'] > 0 for t in u['actor_cost_terms'])
                       for u in status['updates']):
                raise RuntimeError('No finite Actor update with a live constraint and fixed HJR')
            if not all(u['actor_cost_terms'][0]['ratio_max_deviation'] < 0.001
                       for u in status['updates']):
                raise RuntimeError('Rollout probabilities disagree with collection policy')
        else:
            output_scores, = list(results_dir.rglob('results.pkl'))
            records, = list(results_dir.rglob('records.pkl'))
            baseline_file = (ROOT / 'log/s4_smoke/runtime/fppo_adv_band_paper_core/eval/'
                             'eval_cbv_pretrained_with_expert/expert_fppo_adv_band_paper_core_rule-based_seed0/'
                             'Scenario9_Town02/results.pkl')
            scores = joblib.load(output_scores)
            if baseline_file.exists() and not set(joblib.load(baseline_file)) <= set(scores):
                raise ValueError('Evaluation no longer emits an existing field')
            for key in ('CbvBand', 'CbvInfea'):
                if key not in scores or scores[key] is None or not np.isfinite(scores[key]):
                    raise ValueError(f'Evaluation did not produce a finite {key}')
            status['scores'] = {key: value.item() if isinstance(value, np.generic) else value
                                for key, value in scores.items()}
            status['records_sha256'] = sha256(records)
            status['scores_sha256'] = sha256(output_scores)
            status['scores_path'] = str(output_scores.relative_to(ROOT))
        status['ok'] = True
    finally:
        for runner in active:
            if runner.world is not None:
                try:
                    settings = runner.world.get_settings()
                    if settings.synchronous_mode:
                        settings.synchronous_mode = False
                        runner.world.apply_settings(settings)
                except RuntimeError as error:
                    status['cleanup_error'] = str(error)
        dump(output / f'{policy_name}_{mode}.json', status)


def run_parent(output, server_exe, resume=False):
    import yaml
    output.mkdir(parents=True, exist_ok=resume)
    configs = output / 'configs'
    configs.mkdir(exist_ok=resume)
    scenario = configs / 'Scenario9_Town02_smoke.json'
    if not scenario.exists():
        scenario.write_bytes((Path(__file__).parent / 'fixtures/Scenario9_Town02_smoke.json').read_bytes())
    checkpoint_before = sha256(HJR_CKPT)
    jobs = [(policy, mode) for policy in POLICIES for mode in ('train', 'eval')]
    summary = dict(hjr_path=str(HJR_CKPT.relative_to(ROOT)), hjr_sha256=checkpoint_before, jobs=[])
    for policy, mode in jobs:
        evidence = output / f'{policy}_{mode}.json'
        if resume and evidence.exists():
            previous = json.loads(evidence.read_text())
            if previous.get('ok'):
                if not all(sha256(ROOT / name) == digest
                           for name, digest in previous['checkpoints'].items()):
                    raise ValueError(f'Checkpoint changed after {policy} {mode}')
                summary['jobs'].append(previous)
                continue
        cfg = yaml.safe_load((ROOT / f'frea/scenario/config/{policy}_{mode}.yaml').read_text())
        cfg.update(scenario_type_dir=str(configs), scenario_type=scenario.name,
                   model_path=str((output / 'models' / policy).relative_to(ROOT)),
                   train_episode={'Town02': 3}, save_freq=1, buffer_capacity=32, batch_size=16,
                   train_repeat_times=1)
        (configs / f'{policy}_{mode}.yaml').write_text(yaml.safe_dump(cfg))
        server = None
        for port in (PORT, PORT + 1, PORT + 2, TM_PORT):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        print(f'{policy} {mode}: starting isolated CARLA', flush=True)
        try:
            server = subprocess.Popen([str(server_exe), '-RenderOffScreen', '-nosound',
                                       f'-carla-rpc-port={PORT}', '-quality-level=Low', '-unattended',
                                       '-UserDir=' + str(output / 'carla-user')],
                                      cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                      start_new_session=os.name != 'nt')
            until = time.monotonic() + 70
            while True:
                if time.monotonic() > until or server.poll() is not None:
                    raise RuntimeError('Owned CARLA did not finish initialization')
                try:
                    with socket.create_connection(('127.0.0.1', PORT), timeout=.5):
                        break
                except OSError:
                    time.sleep(.5)
            time.sleep(3)
            attempt = len(list(output.glob(f'{policy}_{mode}*.log'))) + 1
            with (output / f'{policy}_{mode}_attempt{attempt}.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-B', '-u', '-m', 'tools.pcpo_validation.run_proxy_smoke',
                                '--output', str(output), '--child', policy, mode], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            summary['jobs'].append(json.loads(evidence.read_text()))
            print(f'{policy} {mode}: passed', flush=True)
        finally:
            if server is not None:
                if os.name == 'nt' and server.poll() is None:
                    subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'],
                                   capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
                elif os.name != 'nt':
                    # The launcher can exit before its Unreal child; stop the owned group.
                    try:
                        os.killpg(server.pid, signal.SIGTERM)
                        time.sleep(2)
                        os.killpg(server.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=10)
            summary['hjr_bytes_unchanged'] = sha256(HJR_CKPT) == checkpoint_before
            dump(output / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--server', type=Path)
    parser.add_argument('--child', nargs=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.child:
        run_child(args.output.resolve(), *args.child)
    elif args.server and args.server.is_file():
        run_parent(args.output.resolve(), args.server.resolve(), args.resume)
    else:
        parser.error('--server must point to CarlaUE4.exe, CarlaUE4.sh or an executable launcher')
