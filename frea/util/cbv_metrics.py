"""Frame-weighted CBV band and infeasibility rates for evaluation."""

import math
from typing import Optional

import numpy as np
import torch


def _actor_value(step: dict, field: str, actor_id: int):
    values = step.get(field)
    return values.get(actor_id, values.get(str(actor_id))) if isinstance(values, dict) else None


def _finite_value(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def get_cbv_rates(records: dict, feasibility_policy=None, eval_band_eps: float = 0.5) -> dict:
    """Count each valid (scenario, frame, CBV) once, following legacy v2.1 scope.

    Fall back to the frame's CBVs_id when explicit selected-stage flags are absent.
    Finite logged Vh takes precedence over inference using a loaded HJR checkpoint.
    """
    epsilon = _finite_value(eval_band_eps)
    if epsilon is None or epsilon <= 0:
        raise ValueError('eval_band_eps must be finite and positive')

    band_frames = infeasible_frames = valid_frames = missing_frames = 0
    can_infer = getattr(feasibility_policy, 'continue_episode', 0) > 0
    for sequence in records.values():
        candidates, selected_steps = [], {}
        for index, step in enumerate(sequence):
            flags = step.get('is_cbv_selected_stage')
            active = (actor for actor, selected in flags.items() if selected) if isinstance(
                flags, dict) else step.get('CBVs_id', ())
            for actor_id in dict.fromkeys(map(int, active)):
                selected_steps.setdefault(actor_id, index)
                selected = _actor_value(step, 'cbv_selected_step', actor_id)
                if selected is not None:
                    selected_steps[actor_id] = int(selected)
                candidates.append((index, step, actor_id))

        values, pending = [], []
        for index, step, actor_id in candidates:
            if index < selected_steps[actor_id]:
                continue
            value = _finite_value(_actor_value(step, 'ego_vh', actor_id))
            if value is not None:
                values.append(value)
                continue
            observation = _actor_value(step, 'ego_CBV_obs', actor_id)
            if can_infer and observation is not None:
                observation = np.asarray(observation, dtype=np.float32)
                if observation.shape not in ((3, 6), (18,)):
                    raise ValueError('HJR evaluation observations must have shape (3, 6) or (18,)')
                pending.append(observation.reshape(3, 6))
            else:
                missing_frames += 1

        if pending:
            device = next(feasibility_policy.Vh_net.parameters()).device
            with torch.no_grad():
                for start in range(0, len(pending), 1024):
                    chunk = pending[start:start + 1024]
                    prediction = feasibility_policy.get_feasibility_Vs(
                        torch.as_tensor(np.stack(chunk), device=device)).reshape(-1).cpu().numpy()
                    if len(prediction) != len(chunk):
                        raise ValueError('HJR must return one Vh per CBV observation')
                    finite = prediction[np.isfinite(prediction)]
                    missing_frames += len(chunk) - len(finite)
                    values.extend(finite.tolist())

        vh = np.asarray(values, dtype=float)
        valid_frames += vh.size
        band_frames += np.count_nonzero((vh >= -epsilon) & (vh <= 0))
        infeasible_frames += np.count_nonzero(vh > 0)

    return {
        'CbvBand': 100 * band_frames / valid_frames if valid_frames else None,
        'CbvInfea': 100 * infeasible_frames / valid_frames if valid_frames else None,
        'eval_band_eps': epsilon,
        'cbv_valid_frames': valid_frames,
        'cbv_missing_vh_frames': missing_frames,
    }
