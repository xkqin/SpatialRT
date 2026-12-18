# SpatialRT Ascend Validation Environment (Before/After Qualification)

Updated: 2026-12-17. Runs on the POD (`10.119.9.18`, Ascend910B2, CANN 9.3.0,
Python 3.12.13 / torch 2.10.0+cpu / torch_npu 2.10.0.post7), using the shared PVC
`/deeplink/songyzhang/spatialrt`. See `docs/ascend_analysis/08_comprehensive_validation_method.md`
for the full method and author-requirement mapping.

## 1. Environment setup (on POD)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
cd /deeplink/songyzhang/spatialrt
```

## 2. Build both variants (isolated, Release)

```bash
bash verifier/build_variant.sh baseline   # verifier/build_baseline/
bash verifier/build_variant.sh current    # verifier/build_current/
```

Each build writes `libspatialrt_ascend910b.so`, `lib/libspatialrt_ascend910b_{lf,gb}.so`,
`spatialrt_ascend.py`, `build.log`, and `build_receipt.json` (git HEAD, source/artifact
SHA256, `-O3 -DNDEBUG` flags, CANN info). The old in-repo `ascend_npu/build/` is not used
and should stay absent (root unittest scans repo sources).

Variant selection for every script is via `SPATIALRT_VARIANT=baseline|current` and
`SPATIALRT_ASCEND_SO=verifier/build_<variant>/libspatialrt_ascend910b.so` (+ `LD_LIBRARY_PATH`).
`run_all.sh` sets these automatically.

## 3. Run suites

```bash
bash verifier/run_all.sh current  verifier/results/run_current
bash verifier/run_all.sh baseline verifier/results/run_baseline
```

Individual steps (after exporting variant env as in §2):

| Script | Author requirement | Notes |
|---|---|---|
| `run_env_check.py` | L0 env/identity receipt | variant, git HEAD/diff, `.so` SHA256, kernel/soc/CANN/torch, npu-smi |
| `run_smoke.py` | functional smoke | 7 checks; strict analytic thresholds (`1e-3`, `2 mm`) |
| `run_parity.py` | determinism / batch invariance | golden skipped by agreement (`golden_skipped_by_agreement=true`) |
| `run_func_matrix.py` | L1 7-contract matrix | batch matrix + pointer reuse; B1024==concat(4×B256) bit-equal; fail-closed; multi-world isolation; async stream; shared-edge 0 crack; strict analytic sphere probe |
| `run_generalization.py` | generalization / hold-out | P=1/16/42, varied FOV/res/shadow/mesh, randomized probes/bg copy |
| `run_extended.py` | extended generalization | S=256 UHD, 160×120/320×240/130×98, oak material, near-plane crossing, pitch ±90°, camera permutation, cams_per_world>1 |
| `run_preview.py` | visualization preview | `preview_rgb/depth.png`, `_4x.png`, `preview_stats.json` |
| `run_stability.py` | 100-iter stability | B256/B1024/160×120/Mode A/B8192; p5/p95/tail ≤10%, `memory_flat`, `out_finite` |
| `run_perf.py` | canonical perf regression | 16 Tier-1 + 2 Tier-3 Python rows, output SHA guards |
| `run_pooled_bench.py` | author pooled_60 throughput | 3 independent processes × 5 warmup + 20 device-event samples; proxy P=16/S=192/12-link/128²/B=1024, rgbd FP16 & RGB u8 |
| `run_rl_r0.py` | R0 AIV∥AIC concurrency | 7B GEMM ∥ Mode B render |
| `author_align/run_ablation.py` | L3 visual-causal ablation | Blind RGB-D/RGB <2%, Shuffled drop ≥50pp (needs `--ckpt`) |
| `compare_reports.py` | before/after gate summary | `--before <dir> --after <dir>`; writes JSON+MD |

Useful env switches for `run_all.sh`: `SKIP_RL=1`, `RUN_STABILITY=0`, `RUN_POOLED=0`,
`NO_LARGE=1`, `FULL_PERF=1`, `ABLATION_CKPT=<path>`, `RUN_AUTHOR_ALIGN=1`.

## 4. Current status

- `host_acl_helpers.cpp` (current variant only) now implements fail-closed argument validation
  before any device allocation / launch: rejects `N/W/H/P/S <= 0`, `P > 42`, Mode B
  `V > 296 / T > 528`, Mode A `V/T > 1024`, invalid mode/null required pointers. Baseline
  snapshot remains unchanged and is expected to fail `out_of_range_fail_closed` (recorded as
  baseline defect). Valid-path outputs are bit-identical to baseline on all smoke/parity
  hashes.
- All scripts include `variant_metadata` in receipts (git HEAD/diff, `.so` SHA256s,
  python wrapper sha256, build receipt, `soc_name`, `kernel_version`).
- `verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz` was generated on POD for
  author-align / ablation validation.
- Root CPU unittest: `python3 -m unittest discover -s tests` → OK (skipped=29, CUDA/Metal
  tests skipped; requires `ascend_npu/build` absent).
- No CUDA golden comparison is performed (by agreement); L4 multi-card/VLA items remain
  BLOCKED on this POD.

## 5. 一键验证流水线（每次优化后必跑）

```bash
bash verifier/pipeline.sh --tag <opt_name>
```

完整 profile（默认 `complete`）执行：

1. **源码冻结**：把当前 `ascend_npu/csrc` + `spatialrt_ascend.py` 快照到
   `verifier/results/<tag>/source_snapshot/current/`，与 baseline 快照一起写 SHA256 manifest；
   构建后再次校验 live 源文件与快照一致（防止构建期间源码被改）。
2. **隔离构建**：`build_variant.sh baseline` 与 `current`，Release `-O3 -DNDEBUG`，
   保存 `build_receipt.json`。若存在 `ascend_npu/build` 会自动移入结果目录（避免根 unittest 扫描生成源码）。
3. **L0**：`env_check` + 根仓库 `unittest`（日志写入两变体目录）。
4. **逐变体（baseline → current）全量阶段**：
   `smoke`, `parity`, `func_matrix`, `functional_matrix`, `generalization`, `extended`,
   `preview`, `stability`（100 iters 含 B8192）, `perf`（canonical）, `perf_light`,
   `pooled_bench`（3×20×2 格式）, `rl_r0`（3 次中位数）,
   `author_align`（4 regimes × 3 seeds × 900 steps + overlap）,
   `ablation`（Blind RGB-D/RGB + Shuffled，使用本变体 full_dr seed0 checkpoint）。
5. **冻结 checkpoint 跨后端 parity**：用 baseline 训练出的 checkpoint 分别在 baseline/current
   渲染器上闭环评测，写 `checkpoint_parity.json`。
6. **比较与判定**：`compare_reports.py` 检查全部必需回执是否存在、L1/L2/L3 门禁与改前/改后
   位一致/性能回退（≤3%）/DAgger Δ≤2pp/消融/overlap 等，输出：
   - `verifier/results/<tag>/qualification_summary.json` / `.md`
   - `verifier/results/<tag>/pipeline_manifest.json`（逐阶段命令、rc、耗时、artifact）
   - `verifier/results/<tag>/baseline/...` 与 `current/...` 原始回执与日志。

状态语义：
- **PASS**：complete profile 且全部必需回执齐全且所有门禁通过；退出码 0。
- **INCOMPLETE**：缺少任一必需回执，或使用了非 complete profile；退出码非 0。
- **FAIL**：回执齐全但门禁失败；退出码非 0。

辅助参数：
- `--skip-build`：复用 `verifier/build_{baseline,current}`（仅在确认源码未变时用）。
- `--resume`：跳过已存在非空 artifact 的阶段（长跑中断后续跑；最终仍做完整性检查）。
- `--profile dev`：仅用于验证流水线管线本身（缩短 step/iters/batch），结果强制标记
  `INCOMPLETE`，**不能作为优化验收**。
- `--out-root DIR` / `--tag TAG` / `--device-id N` / `--max-regress-pct 3.0`。

每次优化后的标准动作：

```bash
# 1) 修改 ascend_npu/csrc 或 spatialrt_ascend.py
# 2) 跑完整流水线（baseline 自动从 verifier/baseline 重建/重测，current 取自当前工作树）
bash verifier/pipeline.sh --tag opt_<name>
# 3) 查看 verifier/results/opt_<name>/qualification_summary.md
#    只有 status=PASS 才允许合并；FAIL/INCOMPLETE 必须修复或回滚
```
