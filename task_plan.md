# Remove legacy CBV policies

- [x] Inspect registry, training branches, configurations and tests.
- [x] Remove three legacy policy classes, registry entries and runnable YAMLs.
- [x] Update supported-policy documentation, smoke tools and tests.
- [x] Run CPU regression tests and review the diff.

Scope: preserve existing unrelated edits and historical experiment records. Retain independent historical math kernels and frozen test sources for audit comparisons; remove legacy training integration.

Validation: 63 CPU tests passed in 16.979 seconds; git diff --check passed. No CARLA run was performed.

# Fix PCPO distance overflow (2026-11-29)

- [x] Reproduce the GJK clipping sentinel with known geometry; inspect failed row.
- [x] Fix the shared bounding-box distance producer; retain strict proxy guards.
- [x] Verify finite near/far distances, baseline threshold behavior, and PCPO updates.
- [x] Record findings and recovery instructions without changing existing checkpoints.

Evidence limit: snapshot row 1803 contains finite planar observations and a zero-width CBV; world z/bbox offsets/pitch/roll are absent. Exact failing geometry cannot be reconstructed. The default GJK clipping overflow is independently reproduced with 400 m separated boxes.

Validation: 4 new distance tests passed; all 67 CPU regressions passed in 12.246 seconds. No live CARLA replay performed. Seed 1 production checkpoints remain Town02=50 and Town05=2000.

Tool notes: initial source-inspection subprocess lacked the workspace Numba cache override and stalled; stopped that subprocess and used the override for reproduction/tests. Optional OS process inventory was denied; no dependency on that inventory.
