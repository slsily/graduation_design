# Source and interpretation notes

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
