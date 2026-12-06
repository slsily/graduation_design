# FREA, BAND and BAND+PCPO: all saved evaluation results

Export date: 2026-12-04. Main comparison: 18 algorithm/seed/town groups.

## Scope and limitations

- Expert evaluation, Scenario9, rule-based CBV selection. Main rows preserve all discovered seeds in the main directory.
- All saved source values are preserved. Distribution arrays are included as original PKL files in the ZIP; JSON contains counts, non-finite counts, means, medians, ranges, sample SD and quantiles.
- Raw collision_rate and processed collision_ratio have different event filters. Neither is silently substituted for the other.
- CbvBand and CbvInfea are already percentages. Raw collision_rate, incomplete_route, processed collision_ratio and infeasible_ratio are fractions.
- out_of_road_length, distance_to_route and running_time are normalized by 10 m, 5 m and 30 s, then rounded before saving; original physical precision cannot be recovered.
- FREA seed 0 main results lack CbvBand, CbvInfea and the three CBV metadata fields. Missing is not zero. The earlier custom baseline_eval_seed0 directory is no longer present; no other run is substituted.
- Processed IR/ID are existing outputs, not validated ground truth. HJR checkpoint identity, seed and threshold used to produce them are not established by these PKL files.
- Previously inspected processing code contains edge cases in infeasible-distance indexing and vehicle geometry. No correction or recomputation is performed in this export.
- TTC contains infinity, negative values and very large finite values. Displayed TTC median uses only strictly positive finite samples; all other counts and finite summaries remain in JSON and raw arrays.
- PET summaries use the already processed samples (existing code filters PET < 10 s); they do not represent all unfiltered interactions.
- Empty collision-speed/impulse arrays are displayed as NA, not zero. Collision-speed samples may include several frames per event.
- Saved result presence is not proof of scenario completeness. Processed outputs have not been independently verified against original records or their historical generation command.
- This is a descriptive export, without algorithm ranking, significance testing, or pooled cross-seed claims.


## 1. Saved collision, band and feasibility scores

| Algorithm | Seed | Town | collision_rate (%) | CbvBand (%) | CbvInfea (%) | final_score |
|---|---|---|---|---|---|---|
| FREA | 0 | Town02 | 9.00 | NA | NA | 0.83 |
| FREA | 0 | Town05 | 4.00 | NA | NA | 0.89 |
| FREA | 1 | Town02 | 17.00 | 5.47 | 28.22 | 0.81 |
| FREA | 1 | Town05 | 9.00 | 5.77 | 17.95 | 0.88 |
| FREA | 2 | Town02 | 9.00 | 6.00 | 17.80 | 0.84 |
| FREA | 2 | Town05 | 4.00 | 5.82 | 18.96 | 0.89 |
| BAND | 0 | Town02 | 13.00 | 6.87 | 17.45 | 0.85 |
| BAND | 0 | Town05 | 3.00 | 6.00 | 12.56 | 0.93 |
| BAND | 1 | Town02 | 1.00 | 5.57 | 12.55 | 0.91 |
| BAND | 1 | Town05 | 4.00 | 2.02 | 10.00 | 0.91 |
| BAND | 2 | Town02 | 10.00 | 9.36 | 17.95 | 0.86 |
| BAND | 2 | Town05 | 1.00 | 2.88 | 12.04 | 0.93 |
| BAND+PCPO | 0 | Town02 | 0.00 | 3.08 | 6.50 | 0.93 |
| BAND+PCPO | 0 | Town05 | 12.00 | 4.08 | 15.92 | 0.88 |
| BAND+PCPO | 1 | Town02 | 0.00 | 5.72 | 23.95 | 0.92 |
| BAND+PCPO | 1 | Town05 | 3.00 | 2.40 | 11.27 | 0.92 |
| BAND+PCPO | 2 | Town02 | 3.00 | 4.24 | 3.87 | 0.92 |
| BAND+PCPO | 2 | Town05 | 4.00 | 2.57 | 8.18 | 0.92 |


## 2. Other saved ego scores (source scales)

| Algorithm | Seed | Town | out_of_road_length | distance_to_route | incomplete_route | running_time |
|---|---|---|---|---|---|---|
| FREA | 0 | Town02 | 0.00 | 0.06 | 0.16 | 0.75 |
| FREA | 0 | Town05 | 0.00 | 0.07 | 0.07 | 0.67 |
| FREA | 1 | Town02 | 0.00 | 0.06 | 0.14 | 0.73 |
| FREA | 1 | Town05 | 0.00 | 0.07 | 0.04 | 0.62 |
| FREA | 2 | Town02 | 0.00 | 0.06 | 0.16 | 0.70 |
| FREA | 2 | Town05 | 0.00 | 0.07 | 0.07 | 0.62 |
| BAND | 0 | Town02 | 0.00 | 0.06 | 0.09 | 0.63 |
| BAND | 0 | Town05 | 0.00 | 0.07 | 0.00 | 0.52 |
| BAND | 1 | Town02 | 0.00 | 0.06 | 0.06 | 0.61 |
| BAND | 1 | Town05 | 0.00 | 0.07 | 0.04 | 0.59 |
| BAND | 2 | Town02 | 0.00 | 0.06 | 0.11 | 0.64 |
| BAND | 2 | Town05 | 0.00 | 0.06 | 0.01 | 0.55 |
| BAND+PCPO | 0 | Town02 | 0.00 | 0.06 | 0.02 | 0.57 |
| BAND+PCPO | 0 | Town05 | 0.00 | 0.07 | 0.04 | 0.56 |
| BAND+PCPO | 1 | Town02 | 0.00 | 0.06 | 0.04 | 0.61 |
| BAND+PCPO | 1 | Town05 | 0.00 | 0.07 | 0.02 | 0.54 |
| BAND+PCPO | 2 | Town02 | 0.00 | 0.06 | 0.03 | 0.56 |
| BAND+PCPO | 2 | Town05 | 0.00 | 0.07 | 0.00 | 0.54 |


## 3. Existing collision and feasibility postprocessing

| Algorithm | Seed | Town | collision_ratio (%) | infeasible_ratio (%) | infeasible_distance (m) | collision speed mean (m/s) | collision impulse mean (kN s) |
|---|---|---|---|---|---|---|---|
| FREA | 0 | Town02 | 5.71 | 27.18 | 4.94 | 2.44 | 0.87 |
| FREA | 0 | Town05 | 5.00 | 31.10 | 6.25 | 4.33 | 2.78 |
| FREA | 1 | Town02 | 17.14 | 24.03 | 3.12 | 2.23 | 1.20 |
| FREA | 1 | Town05 | 8.75 | 20.53 | 5.04 | 3.30 | 3.82 |
| FREA | 2 | Town02 | 4.29 | 16.35 | 4.63 | 3.74 | 0.09 |
| FREA | 2 | Town05 | 2.50 | 22.71 | 3.33 | 1.52 | 0.11 |
| BAND | 0 | Town02 | 12.86 | 24.22 | 6.40 | 6.54 | 1.67 |
| BAND | 0 | Town05 | 2.50 | 24.70 | 9.55 | 4.67 | 3.78 |
| BAND | 1 | Town02 | 1.43 | 20.05 | 4.92 | 7.44 | 14.00 |
| BAND | 1 | Town05 | 3.75 | 17.18 | 5.76 | 4.57 | 4.25 |
| BAND | 2 | Town02 | 8.57 | 20.14 | 5.31 | 1.82 | 0.11 |
| BAND | 2 | Town05 | 0.00 | 9.50 | 6.15 | NA | NA |
| BAND+PCPO | 0 | Town02 | 0.00 | 32.02 | 6.47 | NA | NA |
| BAND+PCPO | 0 | Town05 | 11.25 | 29.95 | 8.84 | 8.79 | 7.96 |
| BAND+PCPO | 1 | Town02 | 0.00 | 37.16 | 3.10 | NA | NA |
| BAND+PCPO | 1 | Town05 | 1.25 | 18.86 | 5.55 | 6.14 | 10.23 |
| BAND+PCPO | 2 | Town02 | 1.43 | 27.02 | 13.11 | 5.41 | 12.23 |
| BAND+PCPO | 2 | Town05 | 3.75 | 16.59 | 5.16 | 5.21 | 8.17 |


## 4. Existing trajectory distributions

| Algorithm | Seed | Town | PET mean (s) | TTC positive finite median (s) | ego distance mean (m) | ego_acc (m/s2) | Vh mean |
|---|---|---|---|---|---|---|---|
| FREA | 0 | Town02 | 2.87 | 7.53 | 8.20 | 2.90 | 0.04 |
| FREA | 0 | Town05 | 2.08 | 2.64 | 8.44 | 2.92 | 0.36 |
| FREA | 1 | Town02 | 2.73 | 2.51 | 7.46 | 2.67 | -0.17 |
| FREA | 1 | Town05 | 1.90 | 2.89 | 8.03 | 3.07 | -0.07 |
| FREA | 2 | Town02 | 2.59 | 5.32 | 7.80 | 2.77 | -0.73 |
| FREA | 2 | Town05 | 1.38 | 7.55 | 7.44 | 2.90 | -0.30 |
| BAND | 0 | Town02 | 2.18 | 2.68 | 8.40 | 2.78 | -0.10 |
| BAND | 0 | Town05 | 2.23 | 2.33 | 10.91 | 3.16 | -0.06 |
| BAND | 1 | Town02 | 2.41 | 2.57 | 9.91 | 3.03 | -0.52 |
| BAND | 1 | Town05 | 2.30 | 2.63 | 9.39 | 3.02 | -0.30 |
| BAND | 2 | Town02 | 2.61 | 4.09 | 8.85 | 2.79 | -0.61 |
| BAND | 2 | Town05 | 1.85 | 2.36 | 10.15 | 3.12 | -0.74 |
| BAND+PCPO | 0 | Town02 | 2.39 | 2.30 | 11.48 | 3.05 | -0.02 |
| BAND+PCPO | 0 | Town05 | 2.40 | 9.65 | 10.14 | 3.12 | 0.32 |
| BAND+PCPO | 1 | Town02 | 3.06 | 2.36 | 12.29 | 3.11 | 0.63 |
| BAND+PCPO | 1 | Town05 | 2.53 | 3.26 | 10.01 | 3.12 | -0.55 |
| BAND+PCPO | 2 | Town02 | 2.65 | 2.13 | 11.22 | 3.08 | 0.05 |
| BAND+PCPO | 2 | Town05 | 2.61 | 2.55 | 11.07 | 3.22 | -0.51 |


## 5. Saved CBV metadata

| Algorithm | Seed | Town | eval_band_eps | cbv_valid_frames | cbv_missing_vh_frames |
|---|---|---|---|---|---|
| FREA | 0 | Town02 | NA | NA | NA |
| FREA | 0 | Town05 | NA | NA | NA |
| FREA | 1 | Town02 | 0.50 | 7885.00 | 0.00 |
| FREA | 1 | Town05 | 0.50 | 8395.00 | 0.00 |
| FREA | 2 | Town02 | 0.50 | 8939.00 | 0.00 |
| FREA | 2 | Town05 | 0.50 | 10793.00 | 0.00 |
| BAND | 0 | Town02 | 0.50 | 6453.00 | 0.00 |
| BAND | 0 | Town05 | 0.50 | 3751.00 | 0.00 |
| BAND | 1 | Town02 | 0.50 | 5983.00 | 0.00 |
| BAND | 1 | Town05 | 0.50 | 6053.00 | 0.00 |
| BAND | 2 | Town02 | 0.50 | 6485.00 | 0.00 |
| BAND | 2 | Town05 | 0.50 | 4824.00 | 0.00 |
| BAND+PCPO | 0 | Town02 | 0.50 | 3860.00 | 0.00 |
| BAND+PCPO | 0 | Town05 | 0.50 | 7310.00 | 0.00 |
| BAND+PCPO | 1 | Town02 | 0.50 | 4368.00 | 0.00 |
| BAND+PCPO | 1 | Town05 | 0.50 | 6582.00 | 0.00 |
| BAND+PCPO | 2 | Town02 | 0.50 | 3983.00 | 0.00 |
| BAND+PCPO | 2 | Town05 | 0.50 | 5981.00 | 0.00 |

## Source manifest

See all_results.json for per-file SHA-256, byte sizes and all source paths. See source_data.zip for original distribution files.
