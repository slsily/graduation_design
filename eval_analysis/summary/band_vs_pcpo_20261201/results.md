# BAND vs BAND+PCPO proxy

Existing Expert evaluation results, seeds 0, 1, 2. Mean +/- sample SD.

| Algorithm | Town | Collision (%) | CbvBand (%) | CbvInfea (%) | Ego final score |
|---|---|---:|---:|---:|---:|
| BAND | Town02 | 8.00 +/- 6.24 | 7.26 +/- 1.93 | 15.98 +/- 2.98 | 0.87 +/- 0.03 |
| BAND | Town05 | 2.67 +/- 1.53 | 3.63 +/- 2.09 | 11.53 +/- 1.36 | 0.92 +/- 0.01 |
| BAND+PCPO proxy | Town02 | 1.00 +/- 1.73 | 4.35 +/- 1.32 | 11.44 +/- 10.91 | 0.92 +/- 0.01 |
| BAND+PCPO proxy | Town05 | 6.33 +/- 4.93 | 3.02 +/- 0.92 | 11.79 +/- 3.90 | 0.91 +/- 0.02 |

## Per-seed results

| Algorithm | Seed | Town | Collision (%) | CbvBand (%) | CbvInfea (%) | Ego final score | Valid CBV samples | Missing Vh |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BAND | 0 | Town02 | 13.00 | 6.87 | 17.45 | 0.85 | 6453 | 0 |
| BAND | 0 | Town05 | 3.00 | 6.00 | 12.56 | 0.93 | 3751 | 0 |
| BAND | 1 | Town02 | 1.00 | 5.57 | 12.55 | 0.91 | 5983 | 0 |
| BAND | 1 | Town05 | 4.00 | 2.02 | 10.00 | 0.91 | 6053 | 0 |
| BAND | 2 | Town02 | 10.00 | 9.36 | 17.95 | 0.86 | 6485 | 0 |
| BAND | 2 | Town05 | 1.00 | 2.88 | 12.04 | 0.93 | 4824 | 0 |
| BAND+PCPO proxy | 0 | Town02 | 0.00 | 3.08 | 6.50 | 0.93 | 3860 | 0 |
| BAND+PCPO proxy | 0 | Town05 | 12.00 | 4.08 | 15.92 | 0.88 | 7310 | 0 |
| BAND+PCPO proxy | 1 | Town02 | 0.00 | 5.72 | 23.95 | 0.92 | 4368 | 0 |
| BAND+PCPO proxy | 1 | Town05 | 3.00 | 2.40 | 11.27 | 0.92 | 6582 | 0 |
| BAND+PCPO proxy | 2 | Town02 | 3.00 | 4.24 | 3.87 | 0.92 | 3983 | 0 |
| BAND+PCPO proxy | 2 | Town05 | 4.00 | 2.57 | 8.18 | 0.92 | 5981 | 0 |

## Notes

- Sources: existing log/eval/eval_cbv_pretrained_with_expert results.pkl only; no rerun or checkpoint audit.
- Each summary uses equal weights for seeds 0, 1, 2 within a town; sample standard deviation uses ddof=1.
- collision_rate is multiplied by 100 for percent display; CbvBand and CbvInfea are already percentages.
- final_score is the ego driving score, displayed on its original scale.
- All 12 files have eval_band_eps=0.5 and cbv_missing_vh_frames=0.
- Results-file presence alone does not confirm evaluation scenario completeness or checkpoint identity.

## Sources

- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed0\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed0\Scenario9_Town05\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed1\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed1\Scenario9_Town05\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed2\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_band_paper_core_rule-based_seed2\Scenario9_Town05\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed0\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed0\Scenario9_Town05\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed1\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed1\Scenario9_Town05\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed2\Scenario9_Town02\results.pkl
- log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_pcpo_band_proxy_rule-based_seed2\Scenario9_Town05\results.pkl
