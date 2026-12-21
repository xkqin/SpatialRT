# Audit-Fix Verification Report (PR #12)

- Date: 2026-12-21
- PR: https://github.com/xkqin/SpatialRT/pull/12
- Branch: `songyzhang:feat/ascend-uhd-exact-simd-optimization`
- Verified commit: `1fff991` (`fix(ascend): address PR #12 audit findings`)
  - Full `pipeline.sh` source snapshot corresponds to `41e7468`; `41e7468..1fff991` only changed
    `ascend_npu/spatialrt_ascend.py` (P-dimension validation + DR docstring) and `verifier/run_smoke.py`
    (face-unique small/odd-S regression test), with **no kernel `ascend_npu/csrc` changes**.
  - POD working tree (`61` tracked files under `ascend_npu/csrc`, `ascend_npu/spatialrt_ascend.py`, `verifier`)
    and `verifier/build_current` kernel source hashes were verified identical to `1fff991` (0 missing, 0 diff).
- Device/environment: POD `10.119.13.237` (`syz-spatialrt-test1-1704-worker-0`), 2×Ascend910B2 (48 AIV),
  CANN `9.3.0.P257`, Python `3.12.13`, torch `2.10.0+cpu`, torch_npu `2.10.0.post7`, Release `-O3 -DNDEBUG`.
- Full pipeline command:
  ```bash
  bash verifier/pipeline.sh --profile complete --tag auditfix_5a2578e
  # resumed after current-only gating of new regression tests:
  bash verifier/pipeline.sh --profile complete --tag auditfix_5a2578e --skip-build --resume
  ```
- Raw artifacts: [`auditfix_verification/`](./auditfix_verification/)
  (`qualification_summary.md/.json`, `pipeline_manifest.json/.jsonl`, `source_snapshot.sha256`,
  build receipts, baseline/current JSON receipts, `extended_functional_extra.log`, `extended_functional_test.py`).

## 1. Full Pipeline Qualification Result

- `profile=complete`, `complete=True`, `status=FAIL`
- Gates: **25/27 PASS**; failed: `author_align_delta_le_2pp`, `ablation_after_all_pass`
- Missing required artifacts: before=`[]`, after=`[]`

### Gate matrix

| Gate | Result | Summary |
|---|---|---|
| `required_artifacts_present` | PASS | missing_before=[]; missing_after=[] |
| `smoke_after_all_pass` | PASS | after all_pass=True |
| `smoke_hash_equivalence` | PASS | common_hashes=5; equal=5 |
| `smoke_after_tests` | PASS | 8/8 pass |
| `parity_after_all_pass` | PASS | after all_pass=True |
| `parity_hash_equivalence` | PASS | common_hashes=2; equal=2 |
| `parity_after_tests` | PASS | 6/6 pass |
| `func_matrix_after_all_pass` | PASS | after all_pass=True |
| `func_matrix_hash_equivalence` | PASS | common_hashes=10; equal=10 |
| `functional_matrix_after_all_pass` | PASS | after all_pass=True |
| `functional_matrix_hash_equivalence` | PASS | common_hashes=5; equal=5 |
| `generalization_after_all_pass` | PASS | after all_pass=True |
| `generalization_hash_equivalence` | PASS | common_hashes=0; equal=0 |
| `extended_after_all_pass` | PASS | after all_pass=True |
| `extended_hash_equivalence` | PASS | common_hashes=3; equal=3 |
| `env_identity_recorded` | PASS | after_variant=current; after_so_sha256=36ae6466996409799f4c217122a260c5e32197b92b3ddb18a11b245b2c7e2bbe |
| `unittest_after_pass` | PASS | log_tail= ---------------------------------------------------------------------- Ran 44 tests in 0.499s  OK (skipped=29) |
| `preview_stats_valid` | PASS | mode_b_dynamic={'finite': True, 'depth_min_m': 1.73535, 'depth_max_m': 5.1875, 'sha256': 'a94f94f954d0cd7b9d61018361acd40c182a50b3b83b2ef0630363d8c9ebe825'}; mode_a_dynamic={'fi... |
| `stability_after_all_pass` | PASS | after all_pass=True |
| `stability_cases` | PASS | [{'case': 'mode_b_B256_128x128', 'before_ms': 16.7873, 'after_ms': 13.0877, 'median_ratio': 0.7796, 'after_tail_ratio': 0.0041, 'after_memory_flat': True, 'after_out_finite': Tr... |
| `perf_no_regression_and_hashes` | PASS | max_regress_pct=0.0; rows=[{'backend': 'Mode B (360 LightField)', 'res': '80x80', 'N': 64, 'dyn': False, 'before_fps': 22120.7, 'after_fps': 34781.9, 'ratio': 1.5724, 'regress_p... |
| `perf_light_no_regression_and_hashes` | PASS | max_regress_pct=0.0; rows=[{'backend': 'Mode B (360 LightField)', 'res': '80x80', 'N': 64, 'dyn': False, 'before_fps': 33740.9, 'after_fps': 53428.8, 'ratio': 1.5835, 'regress_p... |
| `pooled_60_no_regression` | PASS | [{'rgbd': True, 'before': {'median_ms': 999.800782, 'fps_median': 1024.2, 'min_ms': 999.590637, 'max_ms': 1000.14032, 'n_samples': 60}, 'after': {'median_ms': 581.645691, 'fps_m... |
| `rl_r0_overlap_no_regression` | PASS | [{'metric': 'solo_aic_tflops', 'before': 315.62, 'after': 317.94, 'pass': True}, {'metric': 'solo_aiv_fps', 'before': 17194.3, 'after': 20148.3, 'pass': True}, {'metric': 'hardw... |
| `author_align_delta_le_2pp` | **FAIL** | missing_regimes=[]; rows=[{'regime': 'no_dr', 'suite': 'in_domain', 'before_pct': 99.74, 'after_pct': 99.87, 'delta_pp': 0.13, 'pass': True}, {'regime': 'no_dr', 'suite': 'ood_a... |
| `ablation_after_all_pass` | **FAIL** | gates={'blind_rgbd_lt_2pct': False, 'blind_rgb_lt_2pct': True, 'shuffled_drop_ge_50pp': True}; results={'normal': {'success_rate_pct': 89.84, 'final_step_success_pct': 84.38, 'l... |
| `checkpoint_parity_delta_le_2pp` | PASS | ckpt=/deeplink/songyzhang/spatialrt/verifier/results/auditfix_5a2578e/baseline/ckpts_baseline/policy_full_spatialrt_dr_seed0.pt; before_sr=83.98 |

### Failed-gate analysis (known RL training nondeterminism)

1. **`author_align_delta_le_2pp`** — 4 regimes × 3 seeds × 900 steps; 11/24 rows exceed ±2pp
   (largest +19.15pp on `full_spatialrt_dr/ood_appearance`). Baseline and current run separate
   stochastic RL training trajectories (documented in `FINAL_QUALIFICATION_REPORT.md`: same-seed
   baseline-vs-baseline also diverges). Fixed-checkpoint evaluation shows 0.0pp delta and all render
   outputs are bit-identical.
2. **`ablation_after_all_pass`** — current trained checkpoint: normal 89.84%, blind_rgb 1.95%,
   shuffled 0.39% (drop 89.45pp), `blind_rgbd = 3.91%` vs `<2%` gate. Baseline ablation also fails
   (`blind_rgbd = 5.08%`, `blind_rgb = 8.98%`), confirming stochastic checkpoint/RL variance rather
   than a renderer regression. `checkpoint_parity_delta_le_2pp` passes with delta 0.0pp
   (83.98% vs 83.98%).

## 2. Correctness / Bit-Exact Summary

- `smoke`: 8/8 PASS, 5/5 common hashes equal to baseline
- `parity`: 6/6 PASS, 2/2 common hashes equal
- `func_matrix`: 7/7 PASS, 10/10 common hashes equal (known baseline fail-closed defects exempted)
- `functional_matrix`: PASS, 5/5 common hashes equal
- `generalization`: PASS
- `extended`: PASS, 3/3 common hashes equal
- `stability`: PASS (100 iters incl. B8192; tail ≤0.5%, memory flat, finite)
- `preview`: PASS (finite, valid depth range)
- `unittest`: 44 tests, OK (29 skipped for unavailable CUDA/Metal)
- `rl_r0`: PASS — solo AIC 315.62→317.94 TFLOPS, solo AIV 17194.3→20148.3 FPS, overlap 85.12%→83.88%
- `pooled_60`: PASS — rgbd 999.80→581.65 ms (1.7189×), rgb 1014.87→597.48 ms (1.6986×), SHA equal

## 3. Performance & Output Hash (current vs baseline, full pipeline)

All rows below have `output_sha256` equal between baseline and current.

### `perf`

| Backend | Res | N | dyn | before ms | after ms | speedup | SHA equal |
|---|---|---:|---|---:|---:|---:|---|
| Mode B | 80x80 | 64 | no | 2.8932 | 1.8400 | 1.572× | yes |
| Mode B | 80x80 | 1024 | no | 29.4795 | 24.4299 | 1.207× | yes |
| Mode B | 80x80 | 8192 | no | 227.3762 | 191.4216 | 1.188× | yes |
| Mode B | 128x128 | 64 | no | 6.5643 | 4.0553 | 1.619× | yes |
| Mode B | 128x128 | 1024 | no | 68.8238 | 57.6485 | 1.194× | yes |
| Mode B | 128x128 | 4096 | no | 266.4476 | 227.3127 | 1.172× | yes |
| Mode B | 80x80 | 64 | yes | 4.2127 | 2.7608 | 1.526× | yes |
| Mode B | 80x80 | 1024 | yes | 43.5984 | 35.8644 | 1.216× | yes |
| Mode B | 128x128 | 64 | yes | 8.6727 | 5.1312 | 1.690× | yes |
| Mode B | 128x128 | 1024 | yes | 91.9066 | 72.4111 | 1.269× | yes |
| Mode B | 128x128 | 4096 | yes | 356.3900 | 285.1059 | 1.250× | yes |
| Mode A | 80x80 | 1024 | no | 0.5713 | 0.5662 | 1.009× | yes |
| Mode A | 128x128 | 1024 | no | 1.3567 | 1.3364 | 1.015× | yes |
| Mode A | 80x80 | 1024 | yes | 14.2277 | 12.6998 | 1.120× | yes |
| Mode A | 128x128 | 1024 | yes | 17.7224 | 14.7731 | 1.200× | yes |
| Mode A | 128x128 | 4096 | yes | 68.9034 | 58.0111 | 1.188× | yes |

### `perf_light`

| Backend | Res | N | dyn | before ms | after ms | speedup | SHA equal |
|---|---|---:|---|---:|---:|---:|---|
| Mode B | 80x80 | 64 | no | 1.8968 | 1.1979 | 1.583× | yes |
| Mode B | 80x80 | 1024 | no | 20.1073 | 17.1521 | 1.172× | yes |
| Mode B | 80x80 | 8192 | no | 155.3239 | 136.0909 | 1.141× | yes |
| Mode B | 128x128 | 64 | no | 4.6195 | 2.8350 | 1.629× | yes |
| Mode B | 128x128 | 1024 | no | 50.0085 | 42.7184 | 1.171× | yes |
| Mode B | 128x128 | 4096 | no | 194.9699 | 170.1324 | 1.146× | yes |
| Mode B | 80x80 | 64 | yes | 2.4020 | 1.6449 | 1.460× | yes |
| Mode B | 80x80 | 1024 | yes | 25.4881 | 21.7708 | 1.171× | yes |
| Mode B | 128x128 | 64 | yes | 5.6268 | 3.6087 | 1.559× | yes |
| Mode B | 128x128 | 1024 | yes | 60.9712 | 51.1240 | 1.193× | yes |
| Mode B | 128x128 | 4096 | yes | 237.9838 | 202.9406 | 1.173× | yes |
| Mode A | 80x80 | 1024 | no | 0.5765 | 0.5680 | 1.015× | yes |
| Mode A | 128x128 | 1024 | no | 1.3562 | 1.3292 | 1.020× | yes |
| Mode A | 80x80 | 1024 | yes | 5.0514 | 4.6026 | 1.098× | yes |
| Mode A | 128x128 | 1024 | yes | 10.1821 | 8.9004 | 1.144× | yes |
| Mode A | 128x128 | 4096 | yes | 39.4230 | 34.4042 | 1.146× | yes |

## 4. Extended Functional Regression Tests (all PASS)

Command: `python3 /tmp/validate_functional_more.py` (script archived as `auditfix_verification/extended_functional_test.py`;
full output in `auditfix_verification/extended_functional_extra.log`).

| Test | Coverage | Result |
|---|---|---|
| `face_unique_rgb_depth_S1/S3/S5/S127/S128/S132` | 6 camera orientations per face, per-face unique RGB + unique radial depth | PASS (RGB ≤2.2e-4, depth ≤1.01e-3 m per face) |
| `raw_c_abi_face_unique_S127` | Direct C-ABI + padded two-plane RGB layout, all 6 faces | PASS |
| `mode_b_odd_res_S127` | 130×98 non-square output + odd S=127 | PASS (RGB 2e-4, depth 9.8e-4 m) |
| `dr_partial_args_old_new_parity` | DR arg subsets (cam/link/light/table/all), S=128/160, old vs new kernel | PASS (bit-identical) |
| `dr_validation_edges` | CPU, non-contiguous, wrong dtype/shape, first-dim, link L validation | PASS (all rejected with ValueError) |
| `odd_S127_static_dynamic_oak` | Odd S=127 + dynamic mesh + shadow + oak material | PASS |
| `P_MISMATCH_VALIDATION` | probes_rgb/probes_rad P mismatch rejected | PASS |
| `sweep S=1,2,3,4,5,8,9,16,64,100,127,128` constant probe | small/odd S analytic RGB/depth | PASS |

Additional smoke regression tests baked into `verifier/run_smoke.py` (current-only):
`small_odd_S_constant_probe` (S=1/3/127) and `face_unique_small_odd_S_probe` (S=1/3/127/132); current smoke 8/8 PASS.

## 5. Notes

- Pipeline `env.txt` records the POD clone's stale `git_head=92a6d7a`; the authoritative source identity is
  `auditfix_verification/source_snapshot.sha256` plus the later file-hash check against commit `1fff991`.
- `build_current_receipt.json` `source_py_sha256` is from the full-pipeline build (`41e7468` wrapper);
  the final `1fff991` wrapper was copied into `build_current/spatialrt_ascend.py` and re-tested with smoke +
  extended functional tests. No kernel csrc change occurred between `41e7468` and `1fff991`.
- Two failed gates are the previously documented stochastic RL training/eval variance gates;
  all functional, bit-exactness, performance, stability, DR and pooled-60 gates pass.

