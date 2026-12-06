"""Diagnose the 16 m projection failures and benchmark the two margins offline."""

import argparse
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import time

import contourpy
import joblib
import numpy as np
import torch

from tools.pcpo_validation.geometry import nearest_on_contours, project
from tools.pcpo_validation.run_geometry import (
    MAX_DISAGREEMENT, MAX_RESIDUAL, ROOT, digest, load_hjr, predictor, screened,
)

REFERENCE = ROOT / "plan/pcpo_geometry_20261117_radius16"
D_MIN = .1  # Experimental box clearance, not a recovered paper setting.
D_REF = 1.
V_REF = .5


def band(value):
    if value > 0:
        return "unsafe"
    return "band" if value >= -.5 else "far_safe"


def is_true(value):
    return value == "True"


def finite(value):
    return float(value) if np.isfinite(value) else None


def verify_asset(entry):
    path = ROOT / entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Input hash differs from original measurement: {path}")
    return path


def bbox_distance(frame, actor):
    nearby = list(frame["BVs_id"])
    if actor in nearby:
        return float(frame["BVs_ego_dis"][nearby.index(actor)])
    return None


def nearest_supported(observation, projection, limits):
    if projection.status != "ok":
        return False
    state = observation.copy()
    state[1, :2] = projection.point
    return not screened(state, limits)[0]


def query_summary(observation, fine, coarse, limits, prefix):
    delta = abs(fine.distance - coarse.distance)
    usable = (fine.status == coarse.status == "ok" and fine.residual <= MAX_RESIDUAL and
              delta <= MAX_DISAGREEMENT and nearest_supported(observation, fine, limits)
              and not screened(observation, limits)[0])
    return {f"{prefix}_status": fine.status, f"{prefix}_coarse_status": coarse.status,
            f"{prefix}_distance_m": finite(fine.distance), f"{prefix}_residual": finite(fine.residual),
            f"{prefix}_delta_m": finite(delta), f"{prefix}_passes": bool(usable)}


def domain_values(grid, limits):
    x, y, values = grid
    # Restrict to the marginal box in the two varying coordinates.
    inside_x = (limits[0, 3] <= x) & (x <= limits[3, 3])
    inside_y = (limits[0, 4] <= y) & (y <= limits[3, 4])
    inside = values[np.ix_(inside_y, inside_x)]
    covered = bool(x[0] <= limits[0, 3] and x[-1] >= limits[3, 3] and
                   y[0] <= limits[0, 4] and y[-1] >= limits[3, 4])
    return {
        "expanded_grid_min": float(values.min()), "expanded_grid_max": float(values.max()),
        "in_envelope_min": float(inside.min()) if inside.size else None,
        "in_envelope_max": float(inside.max()) if inside.size else None,
        "covers_marginal_box": covered,
        "in_envelope_straddles": bool(inside.size and inside.min() <= 0 <= inside.max()),
    }


def diagnose(observation, predict, limits, *, collect_all_evidence):
    input_outside = screened(observation, limits)[0]
    if input_outside and not collect_all_evidence:
        return {"decision": "input_outside_marginal_range", "accepted_distance_m": None}
    original = project(observation, predict, 16., .125)
    finer = project(observation, predict, 16., .0625)
    fine = query_summary(observation, finer, original, limits, "fine")
    if fine["fine_passes"] and not collect_all_evidence:
        return {"decision": "refined_inside_16m", "accepted_distance_m": finer.distance}
    wide_coarse = project(observation, predict, 32., .25)
    wide, grid = project(observation, predict, 32., .125, evaluate_grid=True)
    expanded = query_summary(observation, wide, wide_coarse, limits, "wide")
    domain = domain_values(grid, limits)
    if input_outside:
        decision, distance = "input_outside_marginal_range", None
    elif fine["fine_passes"]:
        decision, distance = "refined_inside_16m", finer.distance
    elif expanded["wide_passes"]:
        key = "range_extension" if abs(wide.distance) >= 16. else "wide_grid_confirmation_inside_16m"
        decision, distance = key, wide.distance
    elif wide.status == "ok" and not nearest_supported(observation, wide, limits):
        decision, distance = "nearest_projection_outside_marginal_range", None
    elif wide.status != "ok":
        if domain["covers_marginal_box"] and not domain["in_envelope_straddles"]:
            decision = "single_sign_on_sampled_marginal_box"
        elif domain["in_envelope_straddles"]:
            decision = "crossing_outside_guaranteed_search_disk"
        else:
            decision = "no_certified_root_within_search_and_support"
        distance = None
    else:
        decision, distance = "projection_precision_unresolved", None
    return dict(decision=decision, accepted_distance_m=finite(distance) if distance is not None else None,
                **fine, **expanded, **domain)


def grouped(rows, fields):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[key] for key in fields)].append(row)
    return [dict(zip(fields, key), n=len(group),
                 original_pass=sum(r["decision"] == "original_pass" for r in group),
                 final_pass=sum(r["accepted_distance_m"] is not None for r in group),
                 causes={cause: sum(r["decision"] == cause for r in group)
                         for cause in sorted({r["decision"] for r in group})})
            for key, group in sorted(buckets.items())]


def sample_proxy_checks(rows):
    paired = [r for r in rows if r["bbox_m"] is not None]
    projected = [r for r in paired if r["accepted_distance_m"] is not None]
    bbox = np.array([r["bbox_m"] for r in paired])
    center = np.array([r["center_m"] for r in paired])
    vh = np.array([float(r["vh"]) for r in paired])
    v = np.array([float(r["vh"]) for r in projected])
    d = np.array([r["bbox_m"] for r in projected])
    edge = np.array([r["accepted_distance_m"] for r in projected])
    geo = np.minimum(edge, d - D_MIN)
    expected = (vh > 0) | (bbox < D_MIN)
    scale_results = []
    for v_ref in (0.25, V_REF, 1.):
        for d_ref in (.5, D_REF, 2.):
            proxy = np.minimum(-v / v_ref, (d - D_MIN) / d_ref)
            all_proxy = np.minimum(-vh / v_ref, (bbox - D_MIN) / d_ref)
            scale_results.append(dict(v_ref=v_ref, d_ref_m=d_ref,
                proxy_active_hjr=int((-v / v_ref <= (d - D_MIN) / d_ref).sum()),
                sign_conflicts=int(((all_proxy < 0) != expected).sum()),
                spearman=rank_correlation(geo, proxy),
                proxy_margin_quantiles=quantiles(proxy)))
    return dict(paired=len(paired), projected_and_paired=len(projected),
                center_minus_bbox_quantiles_m=quantiles(center - bbox),
                bbox_violations=int((bbox < D_MIN).sum()),
                additional_bbox_violations_beyond_vh=int(((bbox < D_MIN) & (vh <= 0)).sum()),
                center_violations=int((center < D_MIN).sum()),
                geo_margin_quantiles_m=quantiles(geo),
                geo_active_edge=int((edge <= d - D_MIN).sum()),
                geo_sign_inconsistencies=int(((geo < 0) != ((v > 0) | (d < D_MIN))).sum()),
                scales=scale_results)


def quantiles(values):
    return [round(float(x), 6) for x in np.quantile(values, [.05, .5, .95])]


def rank_correlation(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def on_device(model, observations, radius, spacing, batch_size):
    """Batched CUDA queries; CPU contouring and per-candidate residual check included."""
    device = next(model.Vh_net.parameters()).device
    offsets = torch.linspace(-radius, radius, 2 * round(radius / spacing) + 1, device=device)
    yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
    xy = torch.stack([xx.flatten(), yy.flatten()], -1)
    offset_np = offsets.cpu().numpy().astype(float)
    corners = len(offsets)
    candidates, positions, distances = [], [], []
    with torch.inference_mode():
        for start in range(0, len(observations), batch_size):
            batch = observations[start:start + batch_size]
            x = torch.as_tensor(batch, device=device)
            states = x[:, None].expand(-1, len(xy), -1, -1).clone()
            states[:, :, 1, :2] += xy[None]
            v = model.get_feasibility_Vs(states.reshape(-1, 3, 6)).reshape(-1, corners, corners)
            for i, (obs, grid) in enumerate(zip(batch, v.cpu().numpy())):
                center = obs[1, :2].astype(float)
                origin = grid[corners // 2, corners // 2]
                if not np.isfinite(grid).all():
                    continue
                if origin == 0:
                    point, dist = center, 0.
                else:
                    lines = contourpy.contour_generator(x=center[0] + offset_np,
                                                        y=center[1] + offset_np, z=grid).lines(0.)
                    if not lines:
                        continue
                    point, dist = nearest_on_contours(center, lines)
                if dist < radius:
                    query = obs.copy()
                    query[1, :2] = point
                    candidates.append(query)
                    positions.append(start + i)
                    distances.append(-np.sign(origin) * dist)
        values = np.full(len(observations), np.nan)
        residual = values.copy()
        if candidates:
            values[positions] = distances
            residual[positions] = model.get_feasibility_Vs(
                torch.as_tensor(np.stack(candidates), device=device)).abs().view(-1).cpu().numpy()
    observations_at_root = observations.copy()
    if candidates:
        observations_at_root[positions] = np.stack(candidates)
    return values, residual, observations_at_root


def benchmark(model, records, limits):
    pool = [(frame["ego_CBV_obs"][actor], bbox_distance(frame, actor))
            for frames in records.values() for frame in frames for actor in sorted(frame["CBVs_id"])
            if actor in frame["ego_CBV_obs"]]
    pool = [(obs, dis) for obs, dis in pool if dis is not None and np.asarray(obs).shape == (3,6)
            and np.isfinite(obs).all() and np.isfinite(dis)]
    selected = np.random.default_rng(29).choice(len(pool), size=2048, replace=False)
    batch = np.asarray([pool[i][0] for i in selected], dtype=np.float32)
    distances = np.asarray([pool[i][1] for i in selected], dtype=np.float32)
    device = next(model.Vh_net.parameters()).device
    dis = torch.as_tensor(distances, device=device)
    predict = predictor(model)

    def one_pair():
        return [project(batch[0], predict, 16., spacing) for spacing in (.125, .25)]

    def timed(call):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = call()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return result, 1000 * (time.perf_counter() - start)

    timed(one_pair)
    distances_b, _, _ = on_device(model, batch[:8], 16., .125, 8)
    limits_for_compare = []
    for obs, distance in zip(batch[:8], distances_b):
        p = project(obs, predict, 16., .125)
        if (p.status == "ok") != bool(np.isfinite(distance)):
            raise AssertionError("Batched and scalar projection statuses differ on the benchmark check")
        if p.status == "ok":
            limits_for_compare.append(abs(float(distance - p.distance)))
    if limits_for_compare and max(limits_for_compare) > .005:
        raise AssertionError("Batched projection discrepancy exceeds 5 mm")

    def dual(size, chunk):
        return (on_device(model, batch[:size], 16., .125, chunk),
                on_device(model, batch[:size], 16., .25, chunk))

    timings = [timed(one_pair)[1] for _ in range(30)]
    batches = [dict(size=size, chunk=chunk, ms=timed(lambda: dual(size, chunk))[1])
               for size, chunk in ((128, 1), (128, 8))]
    ((fine, residual, projected), (coarse, _, _)), base_ms = timed(lambda: dual(2048, 8))
    batches.append(dict(size=2048, chunk=8, ms=base_ms))

    def screen_and_retry():
        passes = (np.isfinite(fine) & np.isfinite(coarse) & (residual <= MAX_RESIDUAL)
                  & (np.abs(fine - coarse) <= MAX_DISAGREEMENT))
        for index in np.flatnonzero(passes):
            passes[index] = not (screened(batch[index], limits)[0] or
                                 screened(projected[index], limits)[0])
        retries = [diagnose(obs, predict, limits, collect_all_evidence=False)
                   for obs in batch[~passes]]
        return int(passes.sum()), sum(r["accepted_distance_m"] is not None for r in retries)

    (screened_count, recovered_count), retry_ms = timed(screen_and_retry)

    with torch.inference_mode():
        xb = torch.as_tensor(batch, device=device)

        def proxy():
            vh = model.get_feasibility_Vs(xb).view(-1)
            return torch.minimum(-vh / V_REF, (dis - D_MIN) / D_REF)

        margin, _ = timed(proxy)
        pure_proxy = [timed(proxy)[1] for _ in range(30)]
        expected = (model.get_feasibility_Vs(xb).view(-1) > 0) | (dis < D_MIN)
        if not torch.equal(margin < 0, expected):
            raise AssertionError("Proxy sign does not represent both violations")

        # With one component fixed the margin cannot decrease when the other improves.
        vh_probe = torch.linspace(1, -1, 81, device=device)
        separation_probe = torch.linspace(0, 2, 81, device=device)
        vh_margin = torch.minimum(-vh_probe / V_REF, vh_probe.new_tensor(.25))
        separation_margin = torch.minimum(vh_probe.new_tensor(.25),
                                          (separation_probe - D_MIN) / D_REF)
        if not bool((torch.diff(vh_margin) >= 0).all() and
                    (torch.diff(separation_margin) >= 0).all()):
            raise AssertionError("Margin failed the monotonicity test")
    return dict(device=str(device), scalar_16m_ms_quantiles=quantiles(timings),
                batches=batches, proxy_2048_resident_ms_quantiles=quantiles(pure_proxy),
                adaptive_2048=dict(initial_pass=screened_count, recovered=recovered_count,
                                   retry_count=2048 - screened_count, screening_and_retry_ms=retry_ms,
                                   end_to_end_ms=base_ms + retry_ms),
                parity_max_m=max(limits_for_compare, default=0.), parity_found=len(limits_for_compare),
                proxy_sign_and_monotonicity="pass")


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((REFERENCE / "geometry_summary.json").read_text())
    provenance = manifest["provenance"]
    with gzip.open(REFERENCE / "geometry_samples.csv.gz", "rt", newline="") as f:
        inputs = list(csv.DictReader(f))
    if len(inputs) != 480 or sum(is_true(r["low_confidence"]) for r in inputs) != 127:
        raise ValueError("The original failure list does not match the reviewed sample")
    records = {key: joblib.load(verify_asset(value)) for key, value in provenance["records"].items()}
    all_rows = []
    benchmark_result = None
    for town in ("Town02", "Town05"):
        limits = np.asarray(provenance["hdf5"][town]["limits"])
        for seed in (0, 1, 2):
            key = f"{town}/{seed}"
            model, checkpoint = load_hjr(town, seed)
            if digest(checkpoint) != provenance["checkpoints"][key]["sha256"]:
                raise ValueError(f"Unexpected checkpoint for {key}")
            predict = predictor(model)
            for row in (r for r in inputs if r["town"] == town and int(r["hjr_seed"]) == seed):
                by_scenario = records[f"{town}/{row['av']}"]
                frame = by_scenario[int(row["scenario"])][int(row["frame"])]
                actor = int(row["actor"])
                obs = np.asarray(frame["ego_CBV_obs"][actor], dtype=np.float32)
                region = band(float(row["vh"]))
                if is_true(row["low_confidence"]):
                    outcome = diagnose(obs, predict, limits, collect_all_evidence=True)
                else:
                    outcome = dict(decision="original_pass", accepted_distance_m=float(row["distance_m"]))
                all_rows.append(dict(row, region=region, bbox_m=bbox_distance(frame, actor),
                                     center_m=float(np.linalg.norm(obs[1, :2])), **outcome))
            print(f"{key}: {len(all_rows)} samples processed", flush=True)
            if town == "Town02" and seed == 0:
                benchmark_result = benchmark(model, records["Town02/expert"], limits)
                print("Benchmarks complete", flush=True)

    summary = dict(reference=str(REFERENCE.relative_to(ROOT)),
                   reference_csv_sha256=digest(REFERENCE / "geometry_samples.csv.gz"),
                   by_region=grouped(all_rows, ("region",)),
                   by_map_seed=grouped(all_rows, ("town", "hjr_seed")),
                   by_map_av=grouped(all_rows, ("town", "av")),
                   by_map_seed_region=grouped(all_rows, ("town", "hjr_seed", "region")),
                   bin_counts=grouped([dict(r, vh_bin=np.searchsorted(
                       [-1.0, -.5, -.25, -.1, 0., .1, .5, 1.], float(r["vh"]), side="left").item())
                       for r in all_rows], ("vh_bin",)),
                   proxy=sample_proxy_checks(all_rows), benchmark=benchmark_result)
    names = list(dict.fromkeys(key for row in all_rows for key in row))
    csv_data = io.StringIO(newline="")
    writer = csv.DictWriter(csv_data, names)
    writer.writeheader()
    writer.writerows(all_rows)
    (output / "diagnosis.csv.gz").write_bytes(gzip.compress(csv_data.getvalue().encode(), mtime=0))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args().output)
