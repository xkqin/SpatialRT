# Frozen baseline and test protocol (Ascend optimization)

Date: 2026-12-16. This file freezes the pre-optimization baseline and the exact test method
used to judge every optimization.

## Baseline identity

- Source snapshot: `verifier/baseline/csrc_baseline/` + `verifier/baseline/spatialrt_ascend_baseline.py`
- Kernel `.so` sha256: `9c244e89f4c62af27758680c2d74b70b0636ffb917570b2146c8015fe20a2e6b`
- Device/build: A3 single card `Ascend910_9382`, CANN 9.2.1, `SOC_VERSION=Ascend910_9391`
- Author capsule: `/workspace/verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz`
- Receipts: `verifier/results/baseline_perf.json`, `verifier/results/run_all_dr_kernel_smoke.json`,
  `verifier/results/run_all_dr_kernel_parity.json`, `verifier/results/author_align_p4_full_900.json`

## Frozen test protocol

### Gate A: correctness (must pass for every optimization)

```bash
python3 verifier/run_smoke.py --out verifier/results/<tag>_smoke.json
python3 verifier/run_parity.py --out verifier/results/<tag>_parity.json
python3 verifier/run_generalization.py --out verifier/results/<tag>_generalization.json
```

- `smoke`: 7/7 PASS. Baseline output hashes:
  - constant_probe `2769e43e6cde...` (depth 2.113/3.199 m exact formula)
  - mode_b_static `2a7a02958b45...`
  - mode_b_dynamic `532bd84bcc26...`
  - mode_a_static `2acfcba36146...`
  - mode_a_dynamic `b21aac75e02d...`
- `parity`: analytic + 3× determinism + batch invariance N=1/8/64 (max diff 0.0) + golden skipped
  (no CUDA golden).
- `generalization`: analytic constant probe PASS; worst-case random Mode A/B/odd-size cases;
  known upstream **ISSUE-001** failure remains for `H=98,W=130` multi-core scalar output; this
  failure is tracked separately and must not be masked. Non-odd-width cases must stay bit-identical.
- **Baseline preservation rule**: unless an optimization intentionally changes numerics
  (must be documented + thresholded), no-DR outputs must match the baseline hashes above
  (bit-identical) or stay within PSNR ≥ 62 dB / depth MAE ≤ 30 mm (Mode B) and
  PSNR ≥ 32 dB / depth MAE ≤ 0.01 mm (Mode A robot).

### Gate B: performance (`--fixture canonical`, 3 seeds, median/IQR)

```bash
python3 verifier/run_perf.py --fixture canonical --out verifier/results/<tag>_perf.json
```

Acceptance: no case regresses beyond 3% (noise), primary targets improve; same `.so`/fixture
and same A3 card; record output SHA to detect skipped work.

### Gate C: author-aligned RL (expensive; run at milestones)

```bash
bash verifier/author_align/run_all.sh verifier/results/<tag>_author_align.json
```
- 4 regimes × 3 seeds × 900 steps × 256 envs + 5 eval suites + overlap.
- Accuracy guard: `no_dr` in_domain ≈ 99%, `no_dr` ood_full ≈ 1.82±0.66%; full-DR trend
  (no_dr→full improves OOD) preserved; no NaN / no crash.
- Known baseline caveat: full-DR absolute gap / seed variance localized in
  `verifier/author_align/DIAGNOSIS.md` (convergence speed + link full-color override stability).

## Baseline performance (current `.so`, canonical fixture)

| Backend | Res | N | Dynamic | Median FPS | Median ms | IQR FPS | Output sha (prefix) |
|---|---|---:|:---:|---:|---:|---:|---|
| Mode B (360 LightField) | 80x80 | 64 | False | 22,282.6 | 2.872 | 2.0 | `2fe1a33f64a0` |
| Mode B (360 LightField) | 80x80 | 1024 | False | 34,790.7 | 29.433 | 40.0 | `8ddd748783b7` |
| Mode B (360 LightField) | 80x80 | 8192 | False | 36,093.9 | 226.964 | 0.7 | `7eb16066d42f` |
| Mode B (360 LightField) | 128x128 | 64 | False | 9,781.8 | 6.543 | 3.3 | `7cdb44006fa3` |
| Mode B (360 LightField) | 128x128 | 1024 | False | 14,920.4 | 68.631 | 1.8 | `ef8a54883184` |
| Mode B (360 LightField) | 128x128 | 4096 | False | 15,398.2 | 266.005 | 0.7 | `d7503fa692d8` |
| Mode B (360 LightField) | 80x80 | 64 | True | 15,243.3 | 4.199 | 3.6 | `80dc87172767` |
| Mode B (360 LightField) | 80x80 | 1024 | True | 23,545.6 | 43.490 | 0.6 | `19287d7a1398` |
| Mode B (360 LightField) | 128x128 | 64 | True | 7,402.0 | 8.646 | 1.1 | `4bfccf638827` |
| Mode B (360 LightField) | 128x128 | 1024 | True | 11,177.1 | 91.616 | 0.3 | `9ab62a030b74` |
| Mode B (360 LightField) | 128x128 | 4096 | True | 11,523.6 | 355.445 | 0.1 | `827814e058e0` |
| Mode A (G-Buffer) | 80x80 | 1024 | False | 1,828,623.6 | 0.560 | 2,418.7 | `b51b7abbf5c6` |
| Mode A (G-Buffer) | 128x128 | 1024 | False | 762,119.4 | 1.344 | 238.2 | `967afc2cd828` |
| Mode A (G-Buffer) | 80x80 | 1024 | True | 72,330.1 | 14.157 | 8.2 | `90be106a8604` |
| Mode A (G-Buffer) | 128x128 | 1024 | True | 58,045.5 | 17.641 | 4.4 | `448a21681062` |
| Mode A (G-Buffer) | 128x128 | 4096 | True | 59,520.7 | 68.816 | 2.6 | `55bb9686ae60` |
| Tier3 Python sensor | 128x128 | 1024 | False | 13,573.8 | 75.440 | - | - |
| Tier3 Python sensor | 128x128 | 1024 | True | 10,384.7 | 98.607 | - | - |

## Baseline author-aligned results (900 steps × 3 seeds)

| Regime | in_domain | ood_appearance | ood_camera_geom | ood_sensor_rgbd | ood_full_sim2real |
|---|---:|---:|---:|---:|---:|
| no_dr | 99.61±0.32 | 0.39±0.55 | 52.60±8.94 | 17.84±9.46 | 1.82±0.66 |
| photo_2d_only | 99.87±0.18 | 1.04±0.49 | 53.13±5.01 | 19.40±16.34 | 1.43±0.66 |
| geom_mat_3d_only | 80.73±24.50 | 76.82±29.21 | 74.74±29.94 | 4.56±2.05 | 4.17±0.81 |
| full_spatialrt_dr | 69.79±23.81 | 59.51±28.64 | 64.45±21.20 | 65.10±21.17 | 45.96±20.27 |

Training SPS baseline: no_dr 2213, photo 2126, geom 2059, full 1915 env-steps/s.
Overlap baseline: 7B GEMM∥render 90.56%; 118K policy∥render 0.55%.

## Optimization log (round 1, 2026-12-16)

Final optimized source snapshot: `verifier/opt_final_src/` (csrc + spatialrt_ascend.py).
Final device kernel libs:
- `libspatialrt_ascend910b_lf.so` sha256 `99354a20af99e8d834a6301ce5ef9fdf2605634d843f3bdb0d0a52bf5c49143c`
- `libspatialrt_ascend910b_gb.so` sha256 `3c59c325eab445a79a40aeb8bafe0e496841326a353edf08f984a4c799ca86c5`
- host wrapper `libspatialrt_ascend910b.so` unchanged `9c244e89...`

### Accepted changes

| ID | Change | Accuracy | Perf vs frozen baseline (canonical) | Decision |
|---|---|---|---|---|
| opt3 | S<=128 RGB cubemap cache packed as two-plane uint16 (`R|G<<8` + `B`), replacing 3-byte odd/even 2×Gather+shift/select unpack | **bit-identical** smoke/parity/perf hashes | Mode B static **+6.3–6.8%**, dynamic **+4.2–4.7%** | keep |
| opt5 | Split `resolve_exact_face_mask_256` into start/finish: issue mask reduction right after cubemap projection, overlap with index/weight math before the single V_S wait | **bit-identical** | adds ~+2% on top of opt3 | keep |
| opt6 | Skip `apply_oak_material_tile_256` (including its per-tile `vec_min_max_256` V_S) when the mesh has no oak vertices (`v_col.a < -1.5`) | **bit-identical** | Mode B dynamic +0.2–0.3% extra | keep |

**Combined opt6 result vs frozen baseline (canonical fixture, bit-identical outputs):**

| Case | Baseline FPS | Optimized FPS | Speedup |
|---|---:|---:|---:|
| Mode B static 80×80 | 34,791 | 37,752 | **1.085×** |
| Mode B static 80×80 N=8192 | 36,094 | 39,227 | **1.087×** |
| Mode B static 128×128 | 14,920 | 16,244 | **1.089×** |
| Mode B static 128×128 N=4096 | 15,398 | 16,767 | **1.089×** |
| Mode B dynamic 80×80 | 23,546 | 24,872 | **1.056×** |
| Mode B dynamic 128×128 | 11,177 | 11,916 | **1.066×** |
| Mode B dynamic 128×128 N=4096 | 11,524 | 12,290 | **1.066×** |
| Mode A cases | — | — | unchanged within noise (0.99–1.00×) |

Correctness gates for opt6:
- `smoke` 7/7 PASS; `parity` 6/6 PASS; **all 5 smoke output SHA256 + all 4 parity output hashes bit-identical to baseline**.
- `run_perf` canonical 16/16 row **output SHA256 bit-identical** to baseline.
- `generalization`: only the pre-existing ISSUE-001 odd-width/Mode-A scalar-output failures remain
  (H=98,W=130 and H=33,W=47; multi-face/multi-cam scalar fallback); no new failures.
- Plot/RL caveat: author-aligned RL env uses S=160 (UHD scalar fallback path, untouched by
  opt3–opt6); RL render/training numbers are unchanged. The S>128 UHD vectorization is the
  largest remaining Ascend optimization opportunity for RL SPS.

### Rejected / negative attempts (keep for ledger)

| ID | Change | Result | Reason |
|---|---|---|---|
| opt1 | Remove `PipeBarrier<PIPE_V>()` after Compare in `VCmp4/VCmpBC1_4/VCmpVar/VCmpBC1_Var` | bit-identical but **0.995–0.999×** (no gain, slight regression) | revert; barrier not the bottleneck / risk not justified |
| opt2 | Use conservative `superset_fmask` instead of exact `resolve_exact_face_mask_256` | bit-identical but **0.33–0.47× (3× slower)** | cone superset is multi-face for nearly all tiles due probe-offset expansion; extra face loads/evictions dominate |
| opt4 | Raise `batch_tile_cap` 100 → 256 | bit-identical, ~0.5% slower than opt3 | insertion-sort/batch overhead; revert |
| opt7 | RGBA8 32-bit `Gather` + shift/sub byte unpack instead of two-plane uint16 | bit-identical, ~0.5–1% slower than two-plane | extra integer unpack ops cost more than one saved Gather |


### Bugfix after optimization round 1 (2026-12-16)

- Fixed ISSUE-001 in `write_tile_output_256` scalar fallback → MTE3 `DataCopyPad` per-row
  byte DMA (both FP16 RGB-D and u8 RGB modes).
- Verification: smoke 7/7 (hashes same), parity 6/6 (hashes same), **generalization 5/5 PASS**,
  canonical perf unchanged (+8.5–9.0% static, +5–6.3% dynamic vs frozen baseline; 16/16
  output hashes bit-identical).
- Final device libs: lf `3badf9b8...a57ad44`, gb `53899b70...631f0b48`.
