# SpatialRT Ascend Verifier

Single-card validation environment for the SpatialRT Ascend (A2 / A3) backend.
It checks **function**, **accuracy**, **determinism / batch invariance**, **generalization /
hold-out behavior**, **performance**, and the **AIV∥AIC concurrency (R0 RL)** claim, and
writes machine-readable receipts.

## 1. How the environment is built (HiDev A3 / `hidev`)

- Host: `hidev` (A3-001), Ascend 910 family, 8 cards × 2 dies; single die exposed with
  `ASCEND_RT_VISIBLE_DEVICES=15`.
- Container daemon: the ai4s Docker daemon (`unix:///run/ai4s-docker/docker.sock`), whose
  data root is on `/home/ai4s-docker/data` (plenty of space).
- Image: `quay.io/ascend/vllm-ascend:nightly-releases-v0.30.0-a3-openeuler`
  (CANN 9.2.1, Python 3.12.16, torch 2.10.0+cpu, torch_npu 2.10.0.post7, vllm 0.30.0).
- Container: `spatialrt-verifier`, mounts this repo at `/workspace`.

Creation command (run on `hidev`):

```bash
D="docker -H unix:///run/ai4s-docker/docker.sock"
$D run -d --name spatialrt-verifier --net=host --shm-size=32g \
  --privileged --security-opt label=disable \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  $(for i in $(seq 0 15); do echo -n "--device /dev/davinci$i "; done) \
  -e ASCEND_RT_VISIBLE_DEVICES=15 \
  -v /home/nt-syz/spatialrt:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  quay.io/ascend/vllm-ascend:nightly-releases-v0.30.0-a3-openeuler sleep infinity
```

Build the engine inside the container:

```bash
docker -H unix:///run/ai4s-docker/docker.sock exec spatialrt-verifier bash -lc \
  'cd /workspace/ascend_npu && SOC_VERSION=Ascend910_9391 bash build.sh'
```

Notes from the first run:

- The image env sets `SOC_VERSION=ascend910_9391`; the actual runtime device reports
  `soc_name = Ascend910_9382`. The `Ascend910_9391` build compiles and runs on this device.
- `npu-smi` inside the container still lists all 16 dies, but the runtime (torch_npu / ACL)
  sees exactly 1 visible device (`torch.npu.device_count() == 1`) with 64 GB HBM.
- The host root disk `/` is 100% full; do **not** use the system `docker` socket for new
  containers. Use the ai4s socket above.

## 2. Directory layout

| File | Purpose |
|---|---|
| `common.py` | deterministic fixtures, randomized/ring fixtures, RGB/RGB-D metrics, Ascend C-ABI wrappers |
| `run_env_check.py` | records environment, CANN/SOC, `.so` SHA256, device/memory info |
| `run_smoke.py` | functional smoke: Mode B static/dynamic, Mode A static/dynamic, odd resolution, memory stability |
| `run_parity.py` | analytic checks (constant probe, Mode A bg copy), 3× bit-identical determinism, batch invariance (N=1/8/64), optional CUDA-golden parity |
| `run_perf.py` | Tier-1 device-resident throughput (Mode B/A, static/dynamic, scaling) with warmup + median/IQR + output hash; Tier-3 Python sensor timing. Default `--fixture canonical` = P=42 + dense 276v/504t mesh + varied ring cams/poses; `--fixture light` = old P=16 repeated-camera case |
| `run_generalization.py` | hold-out / generalization suite: randomized analytic cases, randomized stress matrix, varied cameras/poses, near-limit mesh/probes, odd resolution, single-cam vs batch consistency, targeted-vs-varied perf bias, README-protocol comparison |
| `run_rl_r0.py` | R0 RL-architecture gate: wraps `bench_aiv_aic_concurrent_verify.py` (AIV render ∥ AIC 7B-scale GEMM) |
| `thresholds.json` | PASS gates for analytic checks, determinism, batch invariance, golden parity, perf |
| `KNOWN_ISSUES.md` | Tracked problems/findings (P0 output corruption bug, missing golden, coverage gaps, A3/RL gaps) |
| `AUTHOR_METHOD_ALIGNMENT.md` | Author-method alignment plan: exact `exp_pixel_e2e_visual_dr_ablation.py` recipe, Ascend mapping, DR port phases |
| `author_align/` | P1 author-aligned Pixel-E2E DAgger on Ascend (`no_dr` done; README + receipts) |
| `run_all.sh` | runs env→smoke→parity→perf→generalization→R0, writes receipts under `results/<tag>/`, continues on individual failures and exits nonzero if any fail |
| `results/` | generated receipts (`*.json` + `*.log`) |

## 3. How to run

```bash
# inside the container
docker -H unix:///run/ai4s-docker/docker.sock exec spatialrt-verifier bash -lc '
  cd /workspace
  export LD_LIBRARY_PATH=/workspace/ascend_npu/build:/workspace/ascend_npu/build/lib:$LD_LIBRARY_PATH
  bash verifier/run_all.sh /workspace/verifier/results/run1
'
```

Individual steps:

```bash
cd /workspace
export LD_LIBRARY_PATH=/workspace/ascend_npu/build:/workspace/ascend_npu/build/lib:$LD_LIBRARY_PATH
python3 verifier/run_env_check.py      --out verifier/results/env_check.json
python3 verifier/run_smoke.py          --out verifier/results/smoke.json
python3 verifier/run_parity.py         --out verifier/results/parity.json
python3 verifier/run_parity.py         --out verifier/results/parity_golden.json --golden /path/golden.npz
python3 verifier/run_perf.py           --out verifier/results/perf.json            # canonical fixture
python3 verifier/run_perf.py           --out verifier/results/perf_light.json --fixture light
python3 verifier/run_generalization.py --out verifier/results/generalization.json
python3 verifier/run_rl_r0.py          --out verifier/results/rl_r0.json
```

`SKIP_RL=1 bash verifier/run_all.sh` skips the R0 concurrency test.

## 4. What is verified and how

### 4.1 Smoke / functional

- **Constant probe (Mode B analytic)**: single probe at the origin with constant RGB
  `(128,64,32)` and constant radial depth `320 cm`; camera at the origin. RGB must equal
  `(128,64,32)/255`, and metric Z-depth must equal
  `3.20 * cos(theta)` (`theta` from pixel ray; centre 3.199 m, corner ≈ 2.113 m at 78° FOV).
- **Mode B synthetic static** (`P=16, S=128`, 4 cams): shape/finite/depth range.
- **Mode B synthetic dynamic** (12-link robot, contact shadow): finite + changed pixel
  fraction > 0 versus static.
- **Mode A static background copy** (`V=T=L=0`): output must equal the G-buffer background
  (`rgb_u8` within 2, depth within 0.01 m).
- **Mode A odd resolution** (`130×98`): exercises the non-16-multiple / scalar fallback path
  and still matches the background (single camera).
- **Mode A dynamic robot** (`V=96, T=144, L=12`): finite + changed pixel fraction > 0.
- **Memory stability**: 50 cached renders, free HBM delta < 32 MB.

### 4.2 Accuracy / regression

- `determinism_mode_b_dynamic`: 3 repeated runs must have identical SHA256 (bit-identical).
- `determinism_mode_a_dynamic`: same for Mode A.
- `batch_invariance_mode_b_dynamic`: the same camera replicated `N=1, 8, 64` must produce the
  same per-camera output (max abs diff ≤ 1e-3). This catches job/batch/sort/cache state bugs.
- `golden_cuda_parity` (optional, `--golden`): compares Mode B/A static/dynamic FP16 RGB-D
  against a CUDA-generated golden NPZ with keys:
  `mode_b_static_f16`, `mode_b_dynamic_f16`, `mode_a_static_f16`, `mode_a_dynamic_f16`.
  Metrics: RGB PSNR, MAE, ≤1/255, depth MAE/p99/max, exact FP16 bit match.
  Gates live in `thresholds.json` → `golden.*` (placeholder until a real CUDA golden is
  generated from this same fixture on an NVIDIA machine).
- Golden generation is still TODO: the repo does not ship a CUDA golden generator;
  write one on a CUDA node using the same fixture (`common.py`) and the CUDA C-ABI.

### 4.3 Performance

- Tier-1 (device-resident, no D2H) throughput for Mode B/A, static/dynamic, 80/128, N up to
  4096 (8192 for static Mode B), with 2 warmup calls, adaptive timed iterations, 3 repeats,
  median/min/max/IQR, and an output SHA256 guard.
- Tier-3 Python path (`SplitSpaceAscendSensor`, numpy, includes D2H) at 128/1024.
- Canonical fixture is intentionally **not** the old targeted case: P=42 capsule,
  near-limit 276-vertex/504-triangle mesh, ring of 64 cameras, 16 varied joint poses,
  exposure 0.98. `--fixture light` reproduces the earlier P=16/repeated-camera numbers for
  comparison.
- `--full` adds 32768/65535 cases and other large sweeps.
- `thresholds.json → perf.regression_ratio_max` is the intended gate for before/after
  comparisons against a frozen baseline (currently informational only).

### 4.4 RL / end-to-end (R0)

`run_rl_r0.py` calls `ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py`:
- Stream A: `[4096,4096] × [4096,11008]` BF16 GEMM on AIC (7B-scale FFN projection).
- Stream B: SpatialRT Mode B on AIV (`N=4096`, 128×128, dynamic robot).
- Reports solo AIC TFLOPS, solo AIV FPS, concurrent wall time, and overlap efficiency.
- This is the only RL-related claim currently runnable on Ascend without porting Visual DR /
  Isaac adapters. R1 (closed-loop reaching without DR) and R2 (DR ablation) are described in
  `docs/ascend_analysis/05_validation_plan.md`.

### 4.5 Generalization / hold-out (`run_generalization.py`)

Designed specifically to catch optimizations that only work on one tuned fixture:

1. **Randomized analytic constant-probe** (5 seeds, random RGB, radial depth 2–5 m,
   FOV 55/78/95, random pitch/yaw/roll, camera at probe origin) → RGB + Z-depth checks.
2. **Randomized Mode A background-copy** across shape/depth/background count:
   `80×80`, `98×130`, `64×100`, `33×47`, `128×128`, multi-background indices, random
   depth 50–800 cm → ULP/0.01 m checks.
3. **Deterministic hold-out stress matrix** (varied capsule seeds):
   `P=1/16/42`, `res=128×128/80×80/130×98`, `FOV=60/78/90`, shadow on/off,
   box (96v/144t) and dense (276v/504t) meshes, ring cameras + varied per-world poses:
   - Mode B static: finite, 2× bit-identical, **single-camera vs batch-row** bit-identical.
   - Mode B dynamic: finite, 2× bit-identical, single-camera vs batch-row bit-identical,
     changed-pixel fraction > 0 vs static.
   - Mode A dynamic: finite, 2× bit-identical, single-camera vs batch-row bit-identical.
4. **Targeted vs varied performance bias** (N=1024):
   - light fixture + repeated camera/pose vs same fixture + ring cameras/varied poses vs
     README-like P=42 + dense mesh + ring cameras/poses.
5. **README-protocol comparison**: compares README-like A3 single-card medians against
   same-mode/res/N rows from `ascend_npu/results/h2h_ascend910b2_receipt.json`.

## 5. Notes / limitations

- The metrics and cases in this directory are self-contained; they do not depend on
  `/mnt/qinxukun/...` or any external data.
- CUDA golden tensors are not available on the Ascend host; `run_parity.py` therefore passes
  on analytic + determinism + invariance checks and leaves golden parity as `skipped` unless
  `--golden` is supplied. This is the main remaining accuracy gap.
- The Python wrapper only exposes Mode B; Mode A is exercised through the C-ABI in
  `common.gb_render` (same as the upstream benchmark scripts).
- The Ascend backend limits (`P ≤ 42`, `V ≤ 296/1024`, visible tris ≤ 528/1024) are now
  exercised close to the limit by the canonical/generalization fixtures
  (`P=42, V=276, T=504`); beyond-limit behavior (silent truncation of visible triangles) is
  still not covered.
- **Known upstream bug found by generalization**: Mode A/B output scalar fallback path
  corrupts outputs for non-cacheline-aligned widths when multiple cores write concurrently
  (see Section 6.4). The verifier reports these cases as FAIL; it does not mask them.
- Device/software identity is recorded by `run_env_check.py`; keep `results/` with receipts.

## 6. Baseline results — A3 single card (2026-12-16)

Full canonical run: `results/run_all/` (also copied from the container at
`/workspace/verifier/results/run_all`). `run_all.sh` exits nonzero because the known bug
below makes `generalization` fail; every other step passed.

| Item | Value |
|---|---|
| Container | `spatialrt-verifier` on `hidev` (A3-001), ai4s docker daemon |
| Image | `quay.io/ascend/vllm-ascend:nightly-releases-v0.30.0-a3-openeuler` |
| CANN / Python / torch / torch_npu | CANN 9.2.1 / 3.12.16 / 2.10.0+cpu / 2.10.0.post7 |
| Visible devices | 1 (`ASCEND_RT_VISIBLE_DEVICES=15`), 64 GB HBM per die |
| Build | `SOC_VERSION=Ascend910_9391 bash build.sh` (succeeded) |
| Runtime `soc_name` | `Ascend910_9382` |
| `kernel_version` | `768` (0x000300) |
| `.so` sha256 | `bb2d42041ec0cdaf80189023bcc59f95b1e9dcf4b4dda2a50385a2480975e292` |

### 6.1 Pass/fail summary

- `smoke`: **7/7 PASS** — free HBM delta -2.09 MB over 50 renders (no leak).
- `parity`: **6/6 PASS** — analytic constant probe (RGB max err 8e-6, depth max err
  0.00098 m), Mode A bg copy (RGB 0 ULP, depth 0.000837 m), Mode B/A dynamic determinism
  (3× SHA256 identical), batch invariance N=1/8/64 (max abs diff 0.0), golden parity skipped.
- `perf`: 16 Tier-1 rows + 2 Tier-3 rows (canonical fixture) below.
- `generalization`: **3/5 PASS**
  - `analytic_constant_probe_random`: PASS (5 seeds)
  - `analytic_mode_a_bg_copy_random`: **FAIL** at `98×130` (bug, 6.4)
  - `randomized_holdout_stress`: **FAIL** at `P=42, 130×98` Mode B static (same bug, 6.4);
    `P=1/16/42` square-res cases and all shadow/mesh/fov variations pass.
  - `perf_varied_vs_targeted`: PASS (informational)
  - `readme_protocol_comparison`: PASS (informational)
- `rl_r0`: **PASS** — solo AIC 317.35 TFLOPS, solo AIV 17,327.1 FPS (4096 envs, 128×128
  dynamic), concurrent 5.691 s vs serial 5.8597 s, overlap efficiency **90.56%**,
  longer-stream overlap ratio 99.69%.

### 6.2 Canonical Tier-1 / Tier-3 throughput (median of 3 repeats; warmup 2)

| Backend | Res | N | Dynamic | Median FPS | Median ms | IQR FPS |
|---|---|---:|---:|---:|---:|---:|
| Mode B (360 LightField) | 80x80 | 64 | False | 22,298.0 | 2.870 | 19.3 |
| Mode B (360 LightField) | 80x80 | 1024 | False | 34,812.6 | 29.415 | 41.7 |
| Mode B (360 LightField) | 80x80 | 8192 | False | 36,126.1 | 226.761 | 1.5 |
| Mode B (360 LightField) | 128x128 | 64 | False | 9,789.0 | 6.538 | 1.7 |
| Mode B (360 LightField) | 128x128 | 1024 | False | 14,943.5 | 68.525 | 1.2 |
| Mode B (360 LightField) | 128x128 | 4096 | False | 15,417.9 | 265.666 | 0.2 |
| Mode B (360 LightField) | 80x80 | 64 | True | 15,276.6 | 4.189 | 4.9 |
| Mode B (360 LightField) | 80x80 | 1024 | True | 23,617.5 | 43.358 | 1.3 |
| Mode B (360 LightField) | 128x128 | 64 | True | 7,432.7 | 8.611 | 4.1 |
| Mode B (360 LightField) | 128x128 | 1024 | True | 11,209.1 | 91.355 | 0.3 |
| Mode B (360 LightField) | 128x128 | 4096 | True | 11,555.8 | 354.455 | 0.3 |
| Mode A (G-Buffer) | 80x80 | 1024 | False | 1,823,639.5 | 0.561 | 2,028.2 |
| Mode A (G-Buffer) | 128x128 | 1024 | False | 760,993.2 | 1.346 | 344.3 |
| Mode A (G-Buffer) | 80x80 | 1024 | True | 72,314.5 | 14.160 | 8.0 |
| Mode A (G-Buffer) | 128x128 | 1024 | True | 57,996.7 | 17.656 | 5.9 |
| Mode A (G-Buffer) | 128x128 | 4096 | True | 59,506.1 | 68.833 | 2.8 |
| Tier3 Python sensor | 128x128 | 1024 | False | 13,631.3 | 75.121 | - |
| Tier3 Python sensor | 128x128 | 1024 | True | 10,405.9 | 98.405 | - |

### 6.3 Consistency with the README / 910B2 receipt

README numbers are from the 910B2 strict receipt: `P=42, S=128, V=294, T=524, L=12`,
real UE5 8-view G-buffer, ring cameras/poses, mostly `N=32768/65535`. Our README-like
fixture is `P=42, S=128, V=276, T=504, L=12`, synthetic random capsule / 8 synthetic
backgrounds, 64 ring cameras + 16 varied poses, A3 single die (`Ascend910_9382`).
Same `N`/res rows:

| Workload | 910B2 receipt FPS | A3 single card FPS | A3 / 910B2 |
|---|---:|---:|---:|
| Mode B static 80x80 N=1024 | 35,205.7 | 34,844.7 | **0.99×** |
| Mode B dynamic 128x128 N=1024 | 10,363.0 | 11,211.5 | **1.08×** |
| Mode A dynamic 128x128 N=1024 | 38,622.5 | 57,980.2 | **1.50×** |

Additional cross-checks at different N:
- Mode B static 80x80: A3 N=8192 `36,126` vs README N=65535 `36,675` (-1.5%).
- Mode B static 128x128: A3 N=4096 `15,418` vs receipt N=8192 `15,648` (-1.5%).
- Mode B dynamic 128x128: A3 N=4096 `11,556` vs receipt N=32768 `10,728` (+7.7%).
- Mode A static 128x128: A3 N=1024 `760,993` vs receipt N=32768 `811,987` (-6.3%;
  different N).
- Mode A dynamic 128x128: A3 N=4096 `59,506` vs receipt N=32768 `40,375` (+47%).

**Verdict**: Mode B numbers are consistent with the README/910B2 receipt within ~1–8%.
Mode A is mixed: static is within 7% (different N), while dynamic is ~1.5× higher on A3.
The Mode A difference is not fully explained yet (hardware/clock, fixture geometry, or
scheduler differences) and should not be treated as a proven speedup until the exact
upstream fixture is reproduced.

### 6.4 Generalization findings

**Critical — targeted fixture bias** (N=1024):

| Case | Targeted (P=16, 96v/144t, repeated cam/pose) | Varied (same fixture, ring cams/varied poses) | README-like (P=42, 276v/504t, ring/varied) |
|---|---:|---:|---:|
| Mode B dynamic 128x128 | 16,894 FPS | 13,502 FPS (-20%) | 11,212 FPS (-34%) |
| Mode B static 80x80 | 50,097 FPS | — | 34,845 FPS (-30%) |
| Mode A dynamic 128x128 | 100,579 FPS | — | 57,980 FPS (-42%) |

The original light/repeated-camera perf fixture overstates throughput by 30–50%.
`run_perf.py` now defaults to the canonical README-like fixture; keep `--fixture light`
only for before/after comparison of the old baseline.

**Critical — real correctness bug (upstream `ascend_npu` output path)**:

- Reproducer: `run_generalization.py` case `analytic_mode_a_bg_copy_random`, config
  `H=98, W=130, N_cams=3`: `rgb_err_u8=237`, `depth_err=7.237 m`; also
  `randomized_holdout_stress` seed 404 `P=42, 130×98` Mode B static fails.
- Symptom: rows at strip/camera boundaries contain wrong values or NaN/uninitialized data;
  repeated runs vary (race). Single-camera `130×98` in smoke passed by luck; `N_cams>=2`
  exposes it.
- Affected path: `write_tile_output_256` scalar fallback used when
  `tile_w != 16 || (W & 3) != 0` (both Mode A and Mode B kernels). Row/camera byte strides
  (`W*8` / `H*W*8`) are not 64-byte cache-line aligned, yet each core writes cached scalar
  GM stores and flushes `ENTIRE_DATA_CACHE` with `CACHELINE_OUT` → cross-core false sharing
  / lost writes on shared cache lines.
- Fix direction (not applied yet): replace scalar GM stores in the fallback with MTE3
  `DataCopyPad` / per-row strided DMA (as the fast path already does), or otherwise avoid
  cached partial-cache-line writes across cores. Re-run the generalization suite after fix.

**What the generalization suite already covers**: P=1/16/42, S=128, box and dense
276v/504t meshes, FOV 60/78/90, resolutions 80/128 and non-square odd, shadow on/off,
random capsule depth/color, ring cameras and varied poses, 2× determinism, single-camera vs
batch-row equality, randomized analytic constant probe and Mode A copy, and perf bias.
**Not yet covered**: CUDA golden parity (no CUDA golden), S>128 UHD, real UE5 capsule,
oak-material triangles, near-plane crossing, over-limit truncation, multi-camera-per-world
long sequences, RL closed-loop (R1/R2).

### 6.5 Other findings

- Output depth is **metric Z-depth** (`radial depth * cos(theta)`), not radial distance;
  the analytic checks verify this formula.
- Batch invariance is bit-exact (0.0 diff across N=1/8/64) and 3× determinism holds.
- `run_all.sh` continues through failures and exits nonzero if any step fails; the
  `generalization` failure above is the only failing step in the canonical run.
- `run_rl_r0` logs a `torch_npu` warning about 32-byte padding on this CANN/driver version;
  it does not affect the run.
