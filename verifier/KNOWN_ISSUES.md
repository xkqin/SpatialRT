# SpatialRT Ascend Verifier — Known Issues / Findings

Recorded against commit `92a6d7a1f58f56da7bb567cc9fa735a8579227b8`, A3 single-card container
(`Ascend910_9382`, CANN 9.2.1, `.so` sha256 `bb2d4204...e292`).

## Issue summary

| ID | Severity | Component | Status |
|---|---|---|---|
| ISSUE-001 | P0 / correctness | `ascend_npu` output write path (Mode A & B) | **Fixed** (MTE3 DataCopyPad; generalization 5/5 pass) |
| ISSUE-002 | P1 / accuracy | CUDA golden parity | Open — blocked by missing golden |
| ISSUE-003 | P1 / coverage | Generalization matrix gaps | Partially covered |
| ISSUE-004 | P1 / benchmark validity | Perf fixture bias / README comparability | Mitigated in verifier; needs exact fixture |
| ISSUE-005 | P1 / functionality | Ascend backend missing features (DR/ESDF/adapters/multi-NPU) | Open |
| ISSUE-006 | P1 / A3 portability | Hardcoded 48 AIV / workspace / SOC mismatch | Open |
| ISSUE-007 | P2 / provenance | Self-reported receipts / parity wording | Open |
| ISSUE-008 | P1 / RL | Ascend RL/e2e (R1/R2) not implemented | **Mitigated** — P1-P4 author-aligned DAgger done |
| ISSUE-009 | P1 / alignment | Full-DR OOD success 45.96±20.27% vs author 88.28±1.59%; high seed variance | Open — calibration gap |
| ISSUE-010 | P2 / overlap | Small 118K policy ∥ AIV render overlap only 0.55% (7B GEMM R0 90.56%) | Open — investigate |

---

## ISSUE-001 (P0): Mixed-resolution / multi-core output corruption — FIXED

**Component**
- `ascend_npu/csrc/splitspace_ascend910b_vec_v2.h:2014` `write_tile_output_256`
  - fast path: `DataCopy` (MTE3) at `:2049-2060` when `tile_w == 16 && (W & 3) == 0`
  - fallback: direct scalar GM stores at `:2066-2074` (`out_rgbd_gm[...] = ub_out_f16.GetValue(...)`)
- Kernels: `k_ascend_render_lightfield.cpp:1129` and `k_ascend_render_gbuffer.cpp:494`,
  followed by per-core `dcci(out_frames_gm, ENTIRE_DATA_CACHE, CACHELINE_OUT)`
  (`k_ascend_render_lightfield.cpp:1143`, `k_ascend_render_gbuffer.cpp:507`).

**Symptom**
- Multiple cores writing output via cached scalar GM stores can corrupt rows at strip /
  camera boundaries when row/camera byte strides are not 64-byte cache-line aligned
  (`W % 4 != 0`, e.g. `130×98`, `47×33`).
- Observed values: wrong RGB (`rgb_err_u8` up to 237), depth errors up to ~7.2 m, and
  occasionally NaN / uninitialized values. Results vary between repeated runs (race).
- Reproduced in `run_generalization.py`:
  - `analytic_mode_a_bg_copy_random`: `H=98, W=130, n_bg=1, n_cams=3` → `rgb_err_u8=237`,
    `depth_err_m=7.237` (FAIL).
  - `randomized_holdout_stress` seed 404 (`P=42, 130×98`, Mode B static) → Bstat=False.
- Single-camera `130×98` smoke test passed by luck; `N_cams >= 2` exposes the issue.

**Root-cause hypothesis**
- Row/camera byte strides (`W*8`, `H*W*8`) are not multiples of the 64 B cache line, so
  adjacent tile rows/cameras share a cache line across cores. Each core uses cached scalar
  stores and flushes its whole data cache with `CACHELINE_OUT`; false sharing / stale-line
  writeback loses or corrupts neighbouring bytes.

**Fix direction (not applied yet)**
- Replace the scalar fallback with MTE3 `DataCopyPad` / per-row strided DMA (byte-granular
  copy) to bypass the scalar cache, or
- otherwise guarantee each core writes whole cache lines (padding/alignment/serialization).
- After fixing: re-run `run_smoke.py`, `run_parity.py`, `run_generalization.py` and diff
  hashes/timings.

---

## ISSUE-002 (P1): No CUDA golden parity on the Ascend host

- `run_parity.py --golden` and threshold schema exist, but no CUDA golden NPZ is in the
  repo/container (`cuda_golden_suite.npz` was only on an external path).
- Current parity passes only analytic + determinism + invariance checks; golden is marked
  `skipped`. Accuracy vs CUDA is therefore **not gated** yet.
- Need: a CUDA host + generator script producing `mode_b_static_f16`,
  `mode_b_dynamic_f16`, `mode_a_static_f16`, `mode_a_dynamic_f16` from the same fixture.

## ISSUE-003 (P1): Generalization coverage gaps

Covered now: P=1/16/42, S=128, box/dense (96/144, 276/504) meshes, FOV 60/78/90,
80/128 and odd `130×98`, shadow on/off, random capsule depth/color, ring cams + varied
poses, 2× determinism, single-camera vs batch-row equality, randomized analytic probes.

Not covered yet:
- `S > 128` UHD path (scalar per-pixel; 720p/1080p);
- real UE5 capsule (`P=42, real depth/radiance`) and `cuda_golden_suite.npz`;
- oak-material triangles (`v_col.a < -1.5`), near-plane crossing, cubemap seams;
- over-limit truncation (`T > 528/1024`, `V > 296/1024`, `P > 42`);
- multi-camera-per-world (`cams_per_world > 1`) long sequences;
- Mode A G-buffer with more background views / dynamic-only regions;
- RL closed-loop (R1/R2).

## ISSUE-004 (P1): Benchmark fixture bias / README comparability

- Old light fixture (`P=16, V=96/T=144`, repeated identical cams/poses) overstates
  throughput by 30–50% vs HOLD-OUT-style `P=42, V=276/T=504`, varied camera/poses:
  - Mode B dynamic 128×128 N=1024: 16,894 → 13,502 (varied light) → 11,212 (README-like)
  - Mode A dynamic 128×128 N=1024: 100,579 → 57,980
  - Mode B static 80×80 N=1024: 50,097 → 34,845
- `run_perf.py` now defaults to canonical README-like fixture; `--fixture light` kept for
  old-case comparison.
- Same-N comparison with 910B2 receipt: Mode B static 80 0.99×, Mode B dyn 128 1.08×,
  Mode A dyn 128 1.50× (unexplained; needs exact UE5 fixture/golden to settle).
- README headline values are at `N=32768/65535`; our sweep is mostly `N<=8192`, so don't
  compare different-N numbers directly.

## ISSUE-005 (P1): Ascend backend functional gaps

Missing vs CUDA main path:
- Visual DR (`_dr_batch`, `apply_sensor_dr`), ESDF / swept-ray collision, WorldMutator;
- Isaac camera prep / RH link conversion; baked capsule pipeline (`baker` is CUDA);
- high-level `spatialrt` package integration (Isaac/MuJoCo adapters), Multi-NPU/HCCL;
- Python `SplitSpaceAscendSensor` only exposes Mode B (Mode A via raw C-ABI);
- fixed caps: `P<=42`, `V2_MAX_UB_VERTS=296`, `V2_MAX_UB_VIS_TRIS=528` (silent triangle
  truncation above cap), `GB_MAX_UB_VERTS/TRIS=1024`.

## ISSUE-006 (P1): A3/910C portability

- `DEFAULT_AIV_CORES = 48` also sizes `TILE_WS_TOTAL_BYTES` and launch cores
  (`host_acl_helpers.cpp:30-33,187,273`); 910C with more AIV would idle cores / mismatch
  workspace.
- Image env `SOC_VERSION=ascend910_9391`; runtime device reports `Ascend910_9382`;
  built with 9391 and runs, but not formally validated for all A3 variants.
- No A3-specific receipt/benchmark in upstream `ascend_npu/results/`.

## ISSUE-007 (P2): Receipt provenance / wording

- Upstream receipts note `Gemini-4-Carbon Co-Audited`; ada receipt path is a Windows
  agent scratch directory → treat upstream numbers as self-reported until reproduced.
- Mode B is not byte-identical to CUDA (receipt: ~91.2% FP16 bit match, max channel err 93).
- "AIV ∥ AIC" is stated as an open architectural hypothesis; only the synthetic
  concurrency harness exists, no real VLA/PPO/GRPO training receipt.

## ISSUE-008 (P1): Ascend RL/e2e validation not yet running

- R0 (AIV render ∥ AIC GEMM) measured: solo AIC 317.35 TFLOPS, solo AIV 17,327 FPS,
  concurrent 5.691 s vs serial 5.8597 s, overlap efficiency 90.56% (single GEMM, not full
  training loop).
- R1/R2 (closed-loop reaching, Visual DR/OOD ablation) need an Ascend high-level sensor
  wrapper (`reset`, clean outputs, DynamicMeshRegistry) and a Visual DR port; the upstream
  `exp_pixel_e2e_visual_dr_ablation.py` is CUDA-only.
- Full project RL validation typically runs ~2 h (4 DR regimes × 3 seeds × 360 train
  steps × 256 envs + 5 eval suites × 768 episodes; or real downstream RL); cannot run on
  Ascend until the above pieces exist.


---

## ISSUE-009 (P1): Author-method alignment gap on full DR

- Protocol aligned (`verifier/author_align/`): same env/policy/hyperparams/4 regimes/
  5 suites/900 steps × 3 seeds. no_dr OOD full = 1.82±0.66% vs author 2.60±1.76% (aligned).
- `full_spatialrt_dr` OOD full = **45.96±20.27%** vs author docs **88.28±1.59%**:
  direction correct (1.82→45.96) but substantially lower and high variance
  (seed0/1/2 = 63.7 / 17.6 / 56.6%; geom seed1 also collapsed 46.1% vs 98.8/97.3%).
- Likely contributors: DR RNG not bit-identical; 3D DR on Ascend v3.1 shading/software TMU
  differs from CUDA v4; clean Ascend lightfield depth has ~20–30% high-jump pixels causing
  depth-edge dropout to remove more pixels; NPU training RNG/numerics causing occasional
  seed collapse. Needs a CUDA reference run / golden to calibrate.
- Receipt: `verifier/results/author_align_p4_full_900.json`.

## ISSUE-010 (P2): Training-loop AIC∥AIV overlap

- 7B-scale AIC GEMM ∥ AIV render: overlap efficiency **90.56%** (R0).
- Author-aligned 118K CNN policy updates ∥ AIV render: overlap efficiency **0.55%**
  (solo render 3.79 s, solo policy 0.51 s, serial 4.39 s, concurrent 4.39 s).
- Small policy compute does not meaningfully overlap; likely uses vector cores / stream
  serialization. Receipt: `verifier/results/author_align_overlap.json`.


---

## ISSUE-009 update (localized)

Diagnosis recorded in `verifier/author_align/DIAGNOSIS.md`:
- **Absolute gap** is dominated by **convergence speed at fixed 900 steps**: full seed0
  900 OOD full 63.7% -> **1800 steps 83.2%** (near author 88.28%); seed1 17.6% -> 74.6%.
  DR operations verified correct (link DR exact vs modified mesh, photo det matches CPU ref,
  camera conversion 1e-7, configs/distributions from upstream controller). Remaining small
  gap likely RNG stream/order + Ascend renderer observation differences (clean depth seams).
- **Stability gap** (seed1 collapse) is localized to **link full-color override DR**
  (`full_color_link_names`): override-only 47.7% vs tint-only 98.4%, camera-only 98.8%,
  light-only 99.2%, tabletop-only 98.8%; DR seed change still collapses; recovers at 1800
  steps (94.5% in_domain / 74.6% ood_full). It is optimization instability/bad local
  optimum, not a kernel math bug.


### ISSUE-001 resolution (2026-12-16)

- Replaced the scalar GM output fallback in `write_tile_output_256` (`vec_v2.h`) with
  MTE3 `DataCopyPad` per-row byte-granular DMA for both FP16 RGB-D and u8 RGB modes
  (no cached scalar GM stores / no cross-core cache-line false sharing).
- Verification:
  - `run_smoke` 7/7 PASS (hashes unchanged)
  - `run_parity` 6/6 PASS (hashes unchanged)
  - `run_generalization` **5/5 PASS** (previously failing `H=98,W=130` and `H=33,W=47`
    now RGB err 0 / depth err 0.00195 m; stress `130×98` Mode B also passes)
  - canonical perf unchanged: Mode B static +8.5–9.0%, dynamic +5–6.3% vs frozen baseline;
    all 16 perf output hashes bit-identical to baseline.
- New device libs after fix:
  - `libspatialrt_ascend910b_lf.so` sha256 `3badf9b84642e7ba737ddd4cca07133ecd406761cf007b887ea7d4346a57ad44`
  - `libspatialrt_ascend910b_gb.so` sha256 `53899b70c8d841349e4f2c94ca84ab5fae4b3658d5c8cc09dd8be0a8631f0b48`
