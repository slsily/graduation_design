# Common HJR evaluation of FREA, BAND and BAND+PCPO

## Scope
Only offline evaluation of original controlled-CBV observations. Do not change original records, code, configurations or weights. No CARLA run and no training.

## Phases
- [x] Inventory six HJR checkpoints and candidate training datasets; distinguish historical evidence from inference.
- [x] Check feature semantics, normalization, padding and empirical training-data range coverage.
- [x] Lock common evaluator independently of algorithm results; recompute 18 groups.
- [x] Verify original-rate reconstruction, counts, hashes and inference implementation.
- [x] Report per-run comparisons, seed summaries, weighted rates and limited conclusions.

## Decisions
- The primary comparison will use one frozen model per map across all three CBV seeds, if input compatibility is established.
- Seed 0 is the proposed fixed evaluator because existing offline feasibility processing already uses it, not because of algorithm rankings.
- Treat HJR as an approximate learned evaluator, not certified ground truth.
- Distinguish sample-weighted rates from equal-seed means and never treat frames as independent runs.

## Errors / limitations
- Initial lookup of root train_feasibility.py failed; the implementation is frea/feasibility/train_feasibility.py.
- Historical evaluation logs do not contain checkpoint hashes; exact original model identity may remain unprovable.

## Status
Completed conditional learned-model diagnostic evaluation; broad physical validity remains unverified. No original experiment files changed.
