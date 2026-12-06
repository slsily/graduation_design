# Legacy policy removal notes

The three removed policies are fppo_adv_band_legacy, fppo_adv_pcpo_legacy and fppo_adv_pcpo_band_legacy.
The workspace already contains uncommitted proxy-policy changes; these must be preserved.
Supported extensions after removal: paper Band core, PCPO proxy, Band+PCPO proxy.
Historical reports and frozen reference sources remain audit evidence, not supported runtime entry points.

Removed six production YAMLs and eight S4 configuration copies. Legacy modes are rejected by the shared training constructor. Regression validation: 63 tests passed; output is in plan/legacy_removal_tests.txt.

2026-11-29 distance fix: distance3d.gjk defaults max_distance_squared=100000 and returns float64 MAX_FLOAT on clipping, overflowing the rollout's float32 distance fields. Disabled clipping in the shared producer and reject any remaining invalid/unrepresentable result. Failed snapshot episode 90 row 1803 has both distances inf but finite Vh/observations; absent full 3D geometry prevents proving the exact triggering mechanism for that row.

Verification: 4 new real-GJK geometry tests passed, all 67 CPU regression tests passed in 12.246 seconds. Seed 1 checkpoints verified as Town02=50, Town05=2000. Recovery command and evidence limits are recorded in plan/PCPO_DISTANCE_FIX_20261129.md.
