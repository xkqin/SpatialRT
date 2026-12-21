# Before/After Qualification Summary

- before: `/deeplink/songyzhang/spatialrt/verifier/results/auditfix_5a2578e/baseline`
- after: `/deeplink/songyzhang/spatialrt/verifier/results/auditfix_5a2578e/current`
- profile: `complete`
- status: **FAIL**
- missing before: `[]`
- missing after: `[]`

| Gate | Result | Detail |
|---|---|---|
| required_artifacts_present | PASS | {"missing_before": [], "missing_after": [], "required_count": 18} |
| smoke_after_all_pass | PASS | after all_pass=True |
| smoke_hash_equivalence | PASS | {"common_hashes": 5, "equal": 5, "different": [], "note": ""} |
| smoke_after_tests | PASS | 8/8 pass |
| parity_after_all_pass | PASS | after all_pass=True |
| parity_hash_equivalence | PASS | {"common_hashes": 2, "equal": 2, "different": [], "note": ""} |
| parity_after_tests | PASS | 6/6 pass |
| func_matrix_after_all_pass | PASS | after all_pass=True |
| func_matrix_hash_equivalence | PASS | {"common_hashes": 10, "equal": 10, "different": [], "note": "baseline has known ISSUE-001 / fail-closed defects"} |
| functional_matrix_after_all_pass | PASS | after all_pass=True |
| functional_matrix_hash_equivalence | PASS | {"common_hashes": 5, "equal": 5, "different": [], "note": "baseline has known ISSUE-001 / fail-closed defects"} |
| generalization_after_all_pass | PASS | after all_pass=True |
| generalization_hash_equivalence | PASS | {"common_hashes": 0, "equal": 0, "different": [], "note": "baseline has known ISSUE-001 / fail-closed defects"} |
| extended_after_all_pass | PASS | after all_pass=True |
| extended_hash_equivalence | PASS | {"common_hashes": 3, "equal": 3, "different": [], "note": "baseline has known ISSUE-001 / fail-closed defects"} |
| env_identity_recorded | PASS | {"after_variant": "current", "after_so_sha256": "36ae6466996409799f4c217122a260c5e32197b92b3ddb18a11b245b2c7e2bbe", "soc": "Ascend910B2", "kernel_version": 768} |
| unittest_after_pass | PASS | {"log_tail": "\n----------------------------------------------------------------------\nRan 44 tests in 0.499s\n\nOK (skipped=29)"} |
| preview_stats_valid | PASS | {"mode_b_dynamic": {"finite": true, "depth_min_m": 1.73535, "depth_max_m": 5.1875, "sha256": "a94f94f954d0cd7b9d61018361acd40c182a50b3b83b2ef0630363d8c9ebe825"}, "mode_a_dynamic": {"finite": true, "depth_min_m": 1.73535, "depth_max_m": 3.0, "sha256": "e2ace... |
| stability_after_all_pass | PASS | after all_pass=True |
| stability_cases | PASS | [{"case": "mode_b_B256_128x128", "before_ms": 16.7873, "after_ms": 13.0877, "median_ratio": 0.7796, "after_tail_ratio": 0.0041, "after_memory_flat": true, "after_out_finite": true, "pass": true}, {"case": "mode_b_B1024_128x128", "before_ms": 61.122, "after_... |
| perf_no_regression_and_hashes | PASS | {"max_regress_pct": 0.0, "rows": [{"backend": "Mode B (360 LightField)", "res": "80x80", "N": 64, "dyn": false, "before_fps": 22120.7, "after_fps": 34781.9, "ratio": 1.5724, "regress_pct": -57.24, "sha_equal": true, "pass": true}, {"backend": "Mode B (360 L... |
| perf_light_no_regression_and_hashes | PASS | {"max_regress_pct": 0.0, "rows": [{"backend": "Mode B (360 LightField)", "res": "80x80", "N": 64, "dyn": false, "before_fps": 33740.9, "after_fps": 53428.8, "ratio": 1.5835, "regress_pct": -58.35, "sha_equal": true, "pass": true}, {"backend": "Mode B (360 L... |
| pooled_60_no_regression | PASS | [{"rgbd": true, "before": {"median_ms": 999.800782, "fps_median": 1024.2, "min_ms": 999.590637, "max_ms": 1000.14032, "n_samples": 60}, "after": {"median_ms": 581.645691, "fps_median": 1760.5, "min_ms": 581.464783, "max_ms": 581.782776, "n_samples": 60}, "r... |
| rl_r0_overlap_no_regression | PASS | [{"metric": "solo_aic_tflops", "before": 315.62, "after": 317.94, "pass": true}, {"metric": "solo_aiv_fps", "before": 17194.3, "after": 20148.3, "pass": true}, {"metric": "hardware_overlap_efficiency_pct", "before": 85.12, "after": 83.88, "pass": true}] |
| author_align_delta_le_2pp | FAIL | {"missing_regimes": [], "rows": [{"regime": "no_dr", "suite": "in_domain", "before_pct": 99.74, "after_pct": 99.87, "delta_pp": 0.13, "pass": true}, {"regime": "no_dr", "suite": "ood_appearance", "before_pct": 1.56, "after_pct": 1.69, "delta_pp": 0.13, "pas... |
| ablation_after_all_pass | FAIL | {"gates": {"blind_rgbd_lt_2pct": false, "blind_rgb_lt_2pct": true, "shuffled_drop_ge_50pp": true}, "results": {"normal": {"success_rate_pct": 89.84, "final_step_success_pct": 84.38, "last5_hold_success_pct": 79.69, "mean_final_err_cm": 2.32}, "blind_rgbd": ... |
| checkpoint_parity_delta_le_2pp | PASS | {"ckpt": "/deeplink/songyzhang/spatialrt/verifier/results/auditfix_5a2578e/baseline/ckpts_baseline/policy_full_spatialrt_dr_seed0.pt", "before_sr": 83.98, "after_sr": 83.98, "delta_pp": 0.0} |
