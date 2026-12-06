# Evidence notes

- Core scorer: frea/util/cbv_metrics.py:get_cbv_rates.
- HJR input: stored ego_CBV_obs, row order Ego / target CBV / zero padding, 3 x 6, flattened to 18.
- CriticPPO applies stored state normalization, MLP and stored value rescaling.
- Canonical HJR training entry is frea/feasibility/train_feasibility.py; it reads map-specific merged_data.hdf5.
- Dataset files exist locally for both maps. Their presence alone does not prove a checkpoint was trained from those exact bytes.
- Preserve the original six missing CBV fields in FREA seed 0 results; new results go only to this output directory.

- Empirical range exceedance reaches 31.55%; preserve all samples and limit interpretation to learned-model scores.
- Nonpositive target widths also exist in candidate training data; do not misclassify this as an evaluation-only preprocessing mismatch.
- 16 original aggregate rates reproduced; 2 original FREA seed0 groups remain historically unidentified.

- Empirical range exceedance reaches 31.55%; preserve all samples and limit interpretation to learned-model scores.
- Nonpositive target widths also exist in candidate training data; do not misclassify this as an evaluation-only preprocessing mismatch.
- 16 original aggregate rates reproduced; 2 original FREA seed0 groups remain historically unidentified.

- Empirical range exceedance reaches 31.55%; preserve all samples and limit interpretation to learned-model scores.
- Nonpositive target widths also exist in candidate training data; do not misclassify this as an evaluation-only preprocessing mismatch.
- 16 original aggregate rates reproduced; 2 original FREA seed0 groups remain historically unidentified.
