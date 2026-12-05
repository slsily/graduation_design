"""Replay author FPPOAdv evaluation records against the six frozen HJR models."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import h5py
import joblib
import matplotlib
import numpy as np
import torch
import yaml

from frea.feasibility.HJ_Reachability import HJR
from tools.pcpo_validation.geometry import project

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
RADIUS = 8.
COARSE, FINE = .25, .125
MAX_DISAGREEMENT, MAX_RESIDUAL = .10, .02
FEATURES = np.array([2, 3, 5, 6, 7, 8, 9, 10, 11])  # Vary only 6 and 7.


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def load_sample(path, sample_size, random_seed):
    rng = np.random.default_rng(random_seed)
    records = joblib.load(path)
    selected = []
    rejected = 0
    for scenario_id, frames in sorted(records.items()):
        candidates = []
        for frame_index, frame in enumerate(frames):
            for actor in sorted(frame.get("CBVs_id", ())):
                obs = frame.get("ego_CBV_obs", {}).get(actor)
                if obs is None:
                    rejected += 1
                    continue
                obs = np.asarray(obs, dtype=np.float32)
                if obs.shape != (3, 6) or not np.isfinite(obs).all():
                    rejected += 1
                    continue
                candidates.append((scenario_id, frame_index, actor, obs))
        if candidates:
            selected.append(candidates[rng.integers(len(candidates))])
    indices = sorted(rng.choice(len(selected), min(sample_size, len(selected)), replace=False))
    return [selected[i] for i in indices], len(records), len(selected), rejected


def support_envelope(path):
    """Marginal screening using author data with the same third-row padding."""
    with h5py.File(path, "r") as file:
        samples = np.concatenate([group["obs"][:] for group in file.values()]).reshape(-1, 18)
    same_padding = (samples[:, 12:] == 0).all(axis=1) & np.isfinite(samples).all(axis=1)
    values = samples[same_padding][:, FEATURES]
    if not len(values):
        raise ValueError("No HDF5 samples match the evaluation padding")
    return np.quantile(values, [0, .005, .995, 1], axis=0), int(len(values))


def screened(observation, limits):
    if not np.all(observation[2] == 0):
        return True, True
    values = observation.reshape(-1)[FEATURES]
    below = values + 1e-5 < limits
    above = values - 1e-5 > limits
    return bool((below[0] | above[3]).any()), bool((below[1] | above[2]).any())


class ReadOnlyLogger:
    def log(self, message, color=None):
        print(message)


def load_hjr(town, seed):
    config = yaml.safe_load((ROOT / "frea/feasibility/config/HJR.yaml").read_text())
    config.update(ROOT_DIR=str(ROOT), seed=seed)
    assert config["min_dis_threshold"] == .1
    model = HJR(config, ReadOnlyLogger())
    model.load_model(town, episode=2_000_000)
    if model.continue_episode != 2_000_000:
        raise FileNotFoundError(f"Cannot load the specified HJR for {town}, seed {seed}")
    model.set_mode("eval")
    model.Vh_net.requires_grad_(False)
    checkpoint = Path(model.model_path) / f"Scenario9_{town}/model.HJR.2000000.torch"
    return model, checkpoint


def predictor(model):
    device = next(model.Vh_net.parameters()).device

    def predict(observations):
        with torch.inference_mode():
            states = torch.as_tensor(observations, device=device)
            return model.get_feasibility_Vs(states).flatten().cpu().numpy()

    return predict


def measure(sample, predict, limits, radius):
    scenario, frame, actor, observation = sample
    start = time.perf_counter()
    fine = project(observation, predict, radius, FINE)
    coarse = project(observation, predict, radius, COARSE)
    elapsed = time.perf_counter() - start
    distance_delta = abs(fine.distance - coarse.distance)
    ood, tail = screened(observation, limits)
    projected_ood = None
    if fine.status == "ok":
        projected = observation.copy()
        projected[1, :2] = fine.point
        projected_ood, _ = screened(projected, limits)
    low = (fine.status != "ok" or coarse.status != "ok" or
           not np.isfinite(fine.residual) or fine.residual > MAX_RESIDUAL or
           not np.isfinite(distance_delta) or distance_delta > MAX_DISAGREEMENT or
           ood or projected_ood)
    return {
        "scenario": scenario, "frame": frame, "actor": actor,
        "status": fine.status, "coarse_status": coarse.status,
        "vh": fine.value, "distance_m": fine.distance, "residual_vh": fine.residual,
        "grid_delta_m": distance_delta, "contours": len(fine.contours),
        "input_outside_range": ood, "input_in_marginal_tail": tail,
        "projection_outside_range": projected_ood, "low_confidence": bool(low),
        "elapsed_ms": elapsed * 1000,
    }


def finite_quantiles(values):
    finite = [x for x in values if np.isfinite(x)]
    return [round(float(x), 5) for x in np.quantile(finite, [.05, .5, .95])] if finite else None


def summarize(rows):
    stats = {"n": len(rows)}
    for status in ("ok", "no_contour", "window_edge", "nonfinite_grid"):
        stats[status] = sum(row["status"] == status for row in rows)
    for key in ("low_confidence", "input_outside_range", "input_in_marginal_tail",
                "projection_outside_range"):
        stats[key] = sum(bool(row[key]) for row in rows)
    stats["usable"] = len(rows) - stats["low_confidence"]
    stats["safe"] = sum(row["vh"] < 0 for row in rows)
    stats["unsafe"] = sum(row["vh"] > 0 for row in rows)
    stats["unsafe_ok"] = sum(row["status"] == "ok" and row["vh"] > 0 for row in rows)
    stats["sign_errors"] = sum(bool(row["status"] == "ok" and
                                   np.sign(row["distance_m"]) != -np.sign(row["vh"])) for row in rows)
    for metric in ("distance_m", "residual_vh", "grid_delta_m", "elapsed_ms"):
        stats[metric + "_p05_p50_p95"] = finite_quantiles(
            [row[metric] for row in rows if row["status"] == "ok" or metric == "elapsed_ms"])
    return stats


def plot_examples(examples, output, radius):
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for axis, (title, sample, predict) in zip(axes.flat, examples):
        obs = sample[3]
        projected, (x, y, grid) = project(obs, predict, radius, FINE, evaluate_grid=True)
        bound = max(float(np.abs(grid).max()), 1e-6)
        mesh = axis.pcolormesh(x, y, grid, shading="auto", cmap="RdBu_r",
                               norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
        for line in projected.contours:
            axis.plot(*line.T, color="black", linewidth=1)
        axis.scatter(*obs[1, :2], c="gold", edgecolors="black", label="Recorded CBV")
        if projected.status == "ok":
            axis.plot([obs[1, 0], projected.point[0]], [obs[1, 1], projected.point[1]], color="gold")
            axis.scatter(*projected.point, c="black", marker="x", label="Projection")
        axis.set(title=f"{title} | {projected.status}", xlabel="CBV relative x (m)",
                 ylabel="CBV relative y (m)", aspect="equal")
        axis.legend(loc="upper right", fontsize=7)
        figure.colorbar(mesh, ax=axis, label="$V_h$")
    figure.savefig(output / "geometry_contours.png", dpi=170)
    figure.savefig(output / "geometry_contours.pdf")
    plt.close(figure)


def run(output, sample_size, random_seed, radius):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    all_rows, examples, groups = [], [], []
    sample_cache = {}
    provenance = {"radius_m": radius, "grids_m": [COARSE, FINE],
                  "max_residual_vh": MAX_RESIDUAL, "max_grid_delta_m": MAX_DISAGREEMENT,
                  "sample_size": sample_size, "sample_seed": random_seed,
                  "torch": torch.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu",
                  "records": {}, "hdf5": {}, "checkpoints": {}}
    base = ROOT / "log/eval/eval_cbv_pretrained_with_expert"
    for town in ("Town02", "Town05"):
        h5 = ROOT / f"frea/feasibility/data/Scenario9_{town}/merged_data.hdf5"
        limits, matched = support_envelope(h5)
        provenance["hdf5"][town] = {"path": str(h5.relative_to(ROOT)), "sha256": digest(h5),
                                    "padding_matched": matched, "feature_indices": FEATURES.tolist(),
                                    "limits": limits.tolist()}
        for seed in (0, 1, 2):
            model, checkpoint = load_hjr(town, seed)
            provenance["checkpoints"][f"{town}/{seed}"] = {
                "path": str(checkpoint.relative_to(ROOT)), "sha256": digest(checkpoint),
                "state_avg": model.Vh_net.state_avg.tolist(), "state_std": model.Vh_net.state_std.tolist()}
            predict = predictor(model)
            for av in ("expert", "plant"):
                path = base / f"{av}_fppo_adv_rule-based_seed0/Scenario9_{town}/records.pkl"
                key = f"{town}/{av}"
                if key not in provenance["records"]:
                    samples, scenarios, eligible, invalid = load_sample(path, sample_size, random_seed)
                    provenance["records"][key] = {"path": str(path.relative_to(ROOT)), "sha256": digest(path),
                                                  "scenarios": scenarios, "eligible_scenarios": eligible,
                                                  "missing_or_invalid_observations": invalid}
                    sample_cache[key] = samples
                samples = sample_cache[key]
                rows = [dict(town=town, av=av, hjr_seed=seed, **measure(sample, predict, limits, radius))
                        for sample in samples]
                stats = dict(town=town, av=av, hjr_seed=seed, **summarize(rows))
                print(json.dumps(stats), flush=True)
                groups.append(stats)
                all_rows.extend(rows)
                if seed == 0:
                    successful = [(row, sample) for row, sample in zip(rows, samples) if row["status"] == "ok"]
                    _, sample = (min(successful, key=lambda item: abs(item[0]["distance_m"]))
                                 if successful else (rows[0], samples[0]))
                    examples.append((f"{town} {av} HJR seed {seed}", sample, predict))
    with (output / "geometry_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    with (output / "geometry_summary.json").open("w", encoding="utf-8") as stream:
        json.dump({"provenance": provenance, "groups": groups}, stream, indent=2, allow_nan=False)
    plot_examples(examples, output, radius)
    distances = [row["distance_m"] for row in all_rows if row["status"] == "ok"]
    if distances:
        figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
        axis.hist(distances, bins=32, color="#2c6f91")
        axis.axvline(0, color="black", linewidth=1)
        axis.set(xlabel="Signed distance to sampled zero contour (m)", ylabel="Successful projections",
                 title="Offline HJR slice projections across 12 groups")
        figure.savefig(output / "geometry_distance.png", dpi=170)
        figure.savefig(output / "geometry_distance.pdf")
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--radius", type=float, default=RADIUS)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not np.isfinite(args.radius) or args.radius <= 0 or args.radius % COARSE:
        parser.error("--radius must be a positive multiple of 0.25 m")
    run(args.output, args.samples, args.seed, args.radius)
