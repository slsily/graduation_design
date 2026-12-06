# BAND vs BAND+PCPO proxy: all saved evaluation metrics

Ego: Expert. Scenario9. Rule-based CBV selection. Seeds: 0, 1, 2. Maps: Town02, Town05.

Only the main evaluation directory is included; historical smoke runs and duplicate custom-output runs are excluded. JSON preserves full source precision.

## Collision and feasibility

collision_rate is multiplied by 100. CbvBand and CbvInfea are already percentages.

| Algorithm | Seed | Town | collision_rate (%) | CbvBand (%) | CbvInfea (%) |
|---|---:|---|---:|---:|---:|
| BAND | 0 | Town02 | 13.00 | 6.8650 | 17.4492 |
| BAND | 0 | Town05 | 3.00 | 5.9984 | 12.5567 |
| BAND | 1 | Town02 | 1.00 | 5.5658 | 12.5522 |
| BAND | 1 | Town05 | 4.00 | 2.0155 | 9.9950 |
| BAND | 2 | Town02 | 10.00 | 9.3601 | 17.9491 |
| BAND | 2 | Town05 | 1.00 | 2.8814 | 12.0439 |
| BAND+PCPO proxy | 0 | Town02 | 0.00 | 3.0829 | 6.5026 |
| BAND+PCPO proxy | 0 | Town05 | 12.00 | 4.0766 | 15.9234 |
| BAND+PCPO proxy | 1 | Town02 | 0.00 | 5.7234 | 23.9469 |
| BAND+PCPO proxy | 1 | Town05 | 3.00 | 2.4005 | 11.2732 |
| BAND+PCPO proxy | 2 | Town02 | 3.00 | 4.2430 | 3.8664 |
| BAND+PCPO proxy | 2 | Town05 | 4.00 | 2.5748 | 8.1759 |

## Ego driving metrics

Source scales are preserved. out_of_road_length, distance_to_route and running_time were divided by 10 m, 5 m and 30 s respectively, then rounded to two decimals before saving. incomplete_route is a 0-1 fraction. final_score is the original ego driving score.

| Algorithm | Seed | Town | out_of_road_length | distance_to_route | incomplete_route | running_time | final_score |
|---|---:|---|---:|---:|---:|---:|---:|
| BAND | 0 | Town02 | 0.00 | 0.06 | 0.09 | 0.63 | 0.85 |
| BAND | 0 | Town05 | 0.00 | 0.07 | 0.00 | 0.52 | 0.93 |
| BAND | 1 | Town02 | 0.00 | 0.06 | 0.06 | 0.61 | 0.91 |
| BAND | 1 | Town05 | 0.00 | 0.07 | 0.04 | 0.59 | 0.91 |
| BAND | 2 | Town02 | 0.00 | 0.06 | 0.11 | 0.64 | 0.86 |
| BAND | 2 | Town05 | 0.00 | 0.06 | 0.01 | 0.55 | 0.93 |
| BAND+PCPO proxy | 0 | Town02 | 0.00 | 0.06 | 0.02 | 0.57 | 0.93 |
| BAND+PCPO proxy | 0 | Town05 | 0.00 | 0.07 | 0.04 | 0.56 | 0.88 |
| BAND+PCPO proxy | 1 | Town02 | 0.00 | 0.06 | 0.04 | 0.61 | 0.92 |
| BAND+PCPO proxy | 1 | Town05 | 0.00 | 0.07 | 0.02 | 0.54 | 0.92 |
| BAND+PCPO proxy | 2 | Town02 | 0.00 | 0.06 | 0.03 | 0.56 | 0.92 |
| BAND+PCPO proxy | 2 | Town05 | 0.00 | 0.07 | 0.00 | 0.54 | 0.92 |

## Evaluation metadata

| Algorithm | Seed | Town | eval_band_eps | cbv_valid_frames | cbv_missing_vh_frames |
|---|---:|---|---:|---:|---:|
| BAND | 0 | Town02 | 0.5 | 6453 | 0 |
| BAND | 0 | Town05 | 0.5 | 3751 | 0 |
| BAND | 1 | Town02 | 0.5 | 5983 | 0 |
| BAND | 1 | Town05 | 0.5 | 6053 | 0 |
| BAND | 2 | Town02 | 0.5 | 6485 | 0 |
| BAND | 2 | Town05 | 0.5 | 4824 | 0 |
| BAND+PCPO proxy | 0 | Town02 | 0.5 | 3860 | 0 |
| BAND+PCPO proxy | 0 | Town05 | 0.5 | 7310 | 0 |
| BAND+PCPO proxy | 1 | Town02 | 0.5 | 4368 | 0 |
| BAND+PCPO proxy | 1 | Town05 | 0.5 | 6582 | 0 |
| BAND+PCPO proxy | 2 | Town02 | 0.5 | 3983 | 0 |
| BAND+PCPO proxy | 2 | Town05 | 0.5 | 5981 | 0 |

## Data status

- All 12 evaluation groups have records.pkl; eval_analysis/processed_data does not exist.
- TTC, PET, distance distributions, mean acceleration, collision speed/impulse and trajectory-filtered feasibility metrics have no generated outputs; they are uncomputed, not zero.
- Readable result files do not establish scenario completeness or checkpoint identity.

## Sources

- BAND / seed 0 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed0\Scenario9_Town02\results.pkl`
- BAND / seed 0 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed0\Scenario9_Town05\results.pkl`
- BAND / seed 1 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed1\Scenario9_Town02\results.pkl`
- BAND / seed 1 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed1\Scenario9_Town05\results.pkl`
- BAND / seed 2 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed2\Scenario9_Town02\results.pkl`
- BAND / seed 2 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed2\Scenario9_Town05\results.pkl`
- BAND+PCPO proxy / seed 0 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed0\Scenario9_Town02\results.pkl`
- BAND+PCPO proxy / seed 0 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed0\Scenario9_Town05\results.pkl`
- BAND+PCPO proxy / seed 1 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed1\Scenario9_Town02\results.pkl`
- BAND+PCPO proxy / seed 1 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed1\Scenario9_Town05\results.pkl`
- BAND+PCPO proxy / seed 2 / Town02: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed2\Scenario9_Town02\results.pkl`
- BAND+PCPO proxy / seed 2 / Town05: `log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed2\Scenario9_Town05\results.pkl`
