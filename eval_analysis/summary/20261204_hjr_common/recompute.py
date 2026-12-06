"""Offline common-HJR analysis. All outputs stay beside this analysis script."""
from __future__ import annotations

import ast
import enum
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import types

import h5py
import joblib
import numpy as np
import torch
from torch import nn, Tensor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
POLICIES = {'FREA': 'fppo_adv', 'BAND': 'fppo_adv_band_paper_core', 'BAND+PCPO': 'fppo_adv_pcpo_band_proxy'}
METRICS = ['band', 'infeasible', 'far_feasible']
torch.set_num_threads(2)
torch.manual_seed(0)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    return value


def save(name: str, value) -> None:
    (OUT / name).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_value_model(path: Path):
    # Execute only the actual repo's numerical network definitions. Avoid CARLA imports.
    source = ROOT / 'frea/gym_carla/net.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    names = {'CriticBase', 'CriticPPO', 'build_mlp', 'layer_init_with_orthogonal'}
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(selected) == 4
    namespace = dict(torch=torch, nn=nn, Tensor=Tensor)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    # These are trusted local project checkpoints, including optimizer state.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = namespace['CriticPPO']([64, 64], 18, 3)
    model.load_state_dict(checkpoint['Vh_net'], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, checkpoint


class Scorer:
    continue_episode = 2000000

    def __init__(self, model):
        self.Vh_net = model

    def get_feasibility_Vs(self, state):
        return self.Vh_net(state.reshape(state.shape[0], -1))


def predict(obs: np.ndarray, model) -> np.ndarray:
    result = []
    with torch.inference_mode():
        for start in range(0, len(obs), 1024):
            part = torch.from_numpy(obs[start:start + 1024].reshape(-1, 18))
            result.append(model(part).numpy().copy())
    return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


def count_rates(vh: np.ndarray) -> dict:
    finite = np.isfinite(vh)
    v = vh[finite]
    counts = dict(band=int(np.count_nonzero((v >= -.5) & (v <= 0))),
                  infeasible=int(np.count_nonzero(v > 0)),
                  far_feasible=int(np.count_nonzero(v < -.5)))
    assert sum(counts.values()) == len(v)
    return dict(valid=int(len(v)), nonfinite=int((~finite).sum()), counts=counts,
                percentages={k: 100 * c / len(v) if len(v) else None for k, c in counts.items()})


def extract(records: dict):
    observations, keys = [], []
    for episode, sequence in records.items():
        for frame, step in enumerate(sequence):
            # All audited records lack explicit legacy selection-stage overrides.
            assert 'is_cbv_selected_stage' not in step and 'cbv_selected_step' not in step
            assert 'ego_vh' not in step
            for actor in sorted(set(map(int, step.get('CBVs_id', ())))):
                obs = step.get('ego_CBV_obs', {}).get(actor)
                if obs is None:
                    obs = step.get('ego_CBV_obs', {}).get(str(actor))
                if obs is None:
                    raise ValueError(f'Missing observation: {episode}, {frame}, {actor}')
                obs = np.asarray(obs, dtype=np.float32)
                if obs.shape != (3, 6) or not np.isfinite(obs).all():
                    raise ValueError(f'Invalid observation: {episode}, {frame}, {actor}')
                observations.append(obs)
                keys.append((int(episode), frame, actor))
    return np.stack(observations), np.array(keys, dtype=np.int64)


def manual_predict(obs, model):
    w = model.state_dict()
    x = torch.from_numpy(obs.reshape(-1, 18))
    with torch.inference_mode():
        x = (x - w['state_avg']) / w['state_std']
        for layer in [0, 2, 4]:
            x = nn.functional.linear(x, w[f'net.{layer}.weight'], w[f'net.{layer}.bias'])
            if layer != 4:
                x = torch.relu(x)
        return ((x * w['value_std']) + w['value_avg']).squeeze(1).numpy()


def main() -> None:
    (OUT / 'predictions').mkdir(exist_ok=True)
    # Unpickle just the recorded enum without importing the simulator stack.
    module_name = 'frea.scenario.scenario_definition.atomic_criteria'
    module = types.ModuleType(module_name)
    module.Status = enum.Enum('Status', {x: x for x in ['SUCCESS', 'FAILURE', 'RUNNING', 'INVALID']})
    sys.modules[module_name] = module
    scorer_file = ROOT / 'frea/util/cbv_metrics.py'
    spec = importlib.util.spec_from_file_location('common_hjr_core_scorer', scorer_file)
    scorer_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer_module)

    paths = []
    for policy in POLICIES.values():
        for seed in range(3):
            for town in ['Town02', 'Town05']:
                folder = ROOT / 'log/eval/eval_cbv_pretrained_with_expert' / f'expert_{policy}_rule-based_seed{seed}' / f'Scenario9_{town}'
                paths.extend([folder / 'records.pkl', folder / 'results.pkl'])
    source_files = [ROOT / p for p in ['frea/util/cbv_metrics.py', 'frea/gym_carla/net.py',
                    'frea/gym_carla/envs/utils.py', 'frea/feasibility/HJ_Reachability.py',
                    'frea/feasibility/train_feasibility.py', 'frea/feasibility/config/HJR.yaml',
                    'frea/feasibility/dataset.py']]
    models, model_manifest, data_manifest, ranges = {}, [], [], {}
    for town in ['Town02', 'Town05']:
        data_path = ROOT / f'frea/feasibility/data/Scenario9_{town}/merged_data.hdf5'
        paths.append(data_path)
        arrays, groups = [], []
        with h5py.File(data_path, 'r') as file:
            for name, group in file.items():
                array = group['obs'][:]
                assert array.shape[1:] == (3, 6) and np.isfinite(array).all()
                arrays.append(array)
                groups.append(dict(name=name, n=len(array), third_row_padding_pct=100 * np.mean(np.all(array[:, 2] == 0, axis=1))))
            attrs = dict(file.attrs)
        training = np.concatenate(arrays)
        ranges[town] = (training.min(axis=0), training.max(axis=0))
        data_manifest.append(dict(town=town, path=str(data_path.relative_to(ROOT)), sha256=digest(data_path),
                                  attrs=attrs, groups=groups, feature_min=ranges[town][0], feature_max=ranges[town][1],
                                  third_row_padding_pct=100 * np.mean(np.all(training[:, 2] == 0, axis=1)),
                                  provenance='Canonical local candidate dataset; no historical training log or embedded dataset hash proves these exact bytes trained the checkpoint.'))
        for seed in range(3):
            p = ROOT / f'frea/feasibility/model_ckpt/min_dis_threshold_0.1_seed{seed}/Scenario9_{town}/model.HJR.2000000.torch'
            model, checkpoint = load_value_model(p)
            models[town, seed] = model
            paths.append(p)
            weights = checkpoint['Vh_net']
            norm = {k: weights[k].numpy() for k in ['state_avg', 'state_std', 'value_avg', 'value_std']}
            assert all(torch.isfinite(v).all() for v in weights.values()) and np.all(norm['state_std'] > 0)
            model_manifest.append(dict(id=f'{town}-H{seed}', town=town, seed=seed, episode_from_filename=2000000,
                  path=str(p.relative_to(ROOT)), sha256=digest(p),
                  vh_tensor_sha256=hashlib.sha256(b''.join(v.numpy().tobytes() for _, v in sorted(weights.items()))).hexdigest(),
                  normalization=norm, min_dis_threshold_from_path=.1, M_from_current_config=18,
                  training_entry='frea/feasibility/train_feasibility.py', candidate_dataset=str(data_path.relative_to(ROOT)),
                  actual_historical_training_provenance='Unverified: no training log, embedded config or dataset fingerprint.'))

    all_paths = paths + source_files
    before = {str(p.relative_to(ROOT)): digest(p) for p in all_paths}
    rows = []
    for label, policy in POLICIES.items():
        for seed in range(3):
            for town in ['Town02', 'Town05']:
                folder = ROOT / 'log/eval/eval_cbv_pretrained_with_expert' / f'expert_{policy}_rule-based_seed{seed}' / f'Scenario9_{town}'
                records = joblib.load(folder / 'records.pkl')
                old = joblib.load(folder / 'results.pkl')
                obs, keys = extract(records)
                assert np.all(obs[:, 2] == 0)
                assert np.max(np.abs(obs[:, 0, [0, 1, 4]])) < 1e-3
                values = {s: predict(obs, models[town, s]) for s in range(3)}
                metrics = {s: count_rates(v) for s, v in values.items()}
                assert all(x['valid'] == len(obs) and x['nonfinite'] == 0 for x in metrics.values())
                direct = manual_predict(obs[:1000], models[town, 0])
                assert np.allclose(direct, values[0][:1000], atol=1e-5, rtol=1e-5)
                reference = scorer_module.get_cbv_rates(records, Scorer(models[town, 0]), .5)
                assert reference['cbv_valid_frames'] == len(obs) and reference['cbv_missing_vh_frames'] == 0
                for old_key, key in [('CbvBand', 'band'), ('CbvInfea', 'infeasible')]:
                    assert abs(reference[old_key] - metrics[0]['percentages'][key]) < 1e-8
                has_old = 'CbvBand' in old and 'CbvInfea' in old
                reconstructed = metrics[seed]['percentages']
                old_match = has_old and all(abs(old[k] - reconstructed[m]) < 1e-7 for k, m in [('CbvBand', 'band'), ('CbvInfea', 'infeasible')])
                if has_old:
                    assert old_match and old['cbv_valid_frames'] == len(obs)
                lo, hi = ranges[town]
                outside = (obs < lo - 1e-3) | (obs > hi + 1e-3)
                coverage = dict(n=len(obs), tolerance=1e-3, outside_any_pct=100 * np.mean(outside.any(axis=(1, 2))),
                   outside_per_feature_pct=100 * outside.mean(axis=0), observation_min=obs.min(axis=0), observation_max=obs.max(axis=0),
                   third_row_padding_pct=100.0, zero_or_negative_target_size=int(np.sum(np.any(obs[:, 1, 2:4] <= 0, axis=1))),
                   limitation='Marginal min/max check only; does not establish joint support, calibration or out-of-distribution reliability.')
                per_episode = []
                for episode in np.unique(keys[:, 0]):
                    use = keys[:, 0] == episode
                    per_episode.append(dict(episode=int(episode), **count_rates(values[0][use])))
                pred_name = f'predictions/{policy}_seed{seed}_{town}.npz'
                np.savez_compressed(OUT / pred_name, keys=keys, vh_hjr0=values[0], vh_hjr1=values[1], vh_hjr2=values[2])
                row = dict(algorithm=label, policy=policy, seed=seed, town=town, n_episodes=len(records),
                   source=str((folder / 'records.pkl').relative_to(ROOT)), old_scores=old,
                   original_model_candidate=f'{town}-H{seed}' if has_old else None,
                   original_model_evidence='Saved aggregate rates reproduced, not a historical checkpoint-hash proof.' if has_old else 'Not recoverable from saved scores: fields absent.',
                   original_same_seed_reproduced=old_match if has_old else None,
                   common_model=f'{town}-H0', common=metrics[0], sensitivity={str(s): metrics[s] for s in range(3)},
                   coverage=coverage, episodes=per_episode, predictions=pred_name,
                   near_boundary_count=int(np.count_nonzero((np.abs(values[0]) < 1e-5) | (np.abs(values[0] + .5) < 1e-5))))
                rows.append(row)
                print(label, seed, town, 'N', len(obs), 'common', metrics[0]['percentages'], 'range_out_pct', coverage['outside_any_pct'], flush=True)

    summaries = []
    for label in POLICIES:
        for town in ['Town02', 'Town05']:
            group = [r for r in rows if r['algorithm'] == label and r['town'] == town]
            entry = dict(algorithm=label, town=town, n_seeds=len(group), total_valid=sum(r['common']['valid'] for r in group))
            for key in METRICS:
                vals = [r['common']['percentages'][key] for r in group]
                mean, sd = statistics.mean(vals), statistics.stdev(vals)
                ci = 4.302652729911275 * sd / math.sqrt(3)
                entry[key] = dict(seed_mean_pct=mean, seed_sample_std_pp=sd,
                   descriptive_t95_interval_pct=[mean-ci, mean+ci],
                   weighted_pct=100 * sum(r['common']['counts'][key] for r in group) / entry['total_valid'])
            summaries.append(entry)

    differences = []
    for a, b in [('BAND', 'FREA'), ('BAND+PCPO', 'BAND'), ('BAND+PCPO', 'FREA')]:
        for town in ['Town02', 'Town05']:
            paired = []
            for seed in range(3):
                ra = next(r for r in rows if (r['algorithm'], r['town'], r['seed']) == (a, town, seed))
                rb = next(r for r in rows if (r['algorithm'], r['town'], r['seed']) == (b, town, seed))
                paired.append(ra['common']['percentages']['infeasible'] - rb['common']['percentages']['infeasible'])
            sd = statistics.stdev(paired)
            differences.append(dict(a=a, b=b, town=town, delta_infeasible_pp_by_seed=paired,
                  paired_mean_delta_pp=statistics.mean(paired), paired_sample_std_pp=sd,
                  paired_cohen_dz=statistics.mean(paired)/sd if sd else None,
                  n_negative=sum(v<0 for v in paired), n_positive=sum(v>0 for v in paired),
                  inference='Descriptive only: n=3 and historical run independence/provenance not established; no significance claim.'))

    changed = [p for p in all_paths if digest(p) != before[str(p.relative_to(ROOT))]]
    assert not changed
    result = dict(protocol=dict(primary='One map-specific HJR seed0 checkpoint for every algorithm and CBV seed.',
                    band=[-.5, 0], infeasible='Vh > 0', far_feasible='Vh < -0.5',
                    sample_unit='Episode, record index, controlled CBV; no interpolation, no minimum-length filter.',
                    preprocessing='Stored float32 ego_CBV_obs, Ego/CBV/zero padding; flatten row-major; checkpoint normalization; no extra clipping or rescaling.',
                    selection='HJR seed0 chosen for continuity with pre-existing offline evaluation, before examining algorithm rankings.',
                    scope='Common learned-proxy scoring only; not a certificate of actual collision avoidability.'),
                    models=model_manifest, candidate_training_data=data_manifest, runs=rows,
                    summaries=summaries, paired_differences=differences,
                    verification=dict(original_rate_groups_reproduced=sum(r['original_same_seed_reproduced'] is True for r in rows),
                         missing_original_groups=sum(r['original_same_seed_reproduced'] is None for r in rows),
                         reference_scorer_matches=18, source_and_model_hashes_unchanged=True, input_sha256=before))
    save('results.json', result)
    print('DONE: 18 groups; primary and sensitivity predictions saved; source hashes unchanged.', flush=True)


if __name__ == '__main__':
    main()
