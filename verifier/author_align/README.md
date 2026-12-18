# Author-aligned Pixel-E2E DAgger on Ascend (P1-P4)

Port of the author's exact experiment `benchmarks/exp_pixel_e2e_visual_dr_ablation.py`
to `torch_npu` + SpatialRT Ascend. The method, policy, constants, schedule, DR regimes,
eval suites, metrics and JSON schema are aligned; only the device and renderer backend
are replaced. DR RNG is statistical rather than bit-identical (see Caveats).

## Files

- `ascend_env.py`
  - RH meter camera (wxyz) -> Ascend `cam_deg` (LH cm + pitch/yaw/roll) matching CUDA
    `k_prepare_isaac_cameras`; RH meter link poses -> Ascend LH cm `(tx,ty,tz,qx,qy,qz,qw)`
    matching `k_convert_rh_links`; capsule `probes_pos_m` -> cm.
  - `AscendTabletopReachingEnv`: same kinematic tabletop reaching env as author; wraps
    `SplitSpaceAscendSensor` (Mode B, 64×64, fov=60, exposure=0.98, contact_shadow=True).
  - Composes Visual DR: per-cam extrinsics/intrinsics → render; per-world link material /
    light / tabletop DR → Ascend kernel; post-DR (photo/depth) → `dr_post.py`.
- `dr_post.py`: torch-NPU port of `k_apply_sensor_dr` (blur, photometric, noise, vignette,
  depth edge/patch dropout, quadratic noise, quantization) consuming `VisualDRController`
  parameter buffers from upstream `spatialrt/ops/visual_dr.py`.
- `exp_pixel_e2e_ascend.py`: author DAgger loop on `npu:0` (same policy / replay 4096 /
  AdamW 2.5e-3 / cosine T_max=3×steps / beta schedule / metrics / JSON schema).
  Supports all 4 regimes and all 5 eval suites.
- `bench_overlap.py`: AIV render ∥ policy-update stream concurrency measurement.
- `run_all.sh`: full 4 regimes × 3 seeds × 900 steps + 5 suites + overlap receipt.

Ascend kernel additions (`ascend_npu/csrc`):
- `SpatialRTAscendCam`: `cx`, `cy`; per-camera intrinsics override in `build_camera_inline`/
  `load_cam_ub`; ray/cone/projection/oak use `cam.cx/cy`.
- `SpatialRTAscendParams`: 4 device address fields (`cam_intrinsics`, `link_mat_dr`,
  `world_light_dr`, `world_table_dr`); new C-ABI
  `spatialrt_ascend_render_lightfield_batch_dr` (old ABI unchanged).
- `project_and_shade_verts_simd`/`project_and_shade_one_vert`: per-world link material
  tint/override/roughness + world key-light dir/exposure DR; `apply_oak_material*`:
  `eval_dr_tabletop_srgb` (4 procedural tabletop styles).
- `SplitSpaceAscendSensor.render(..., cam_intrinsics=, link_mat_dr=, world_light_dr=,
  world_table_dr=)` uses the DR ABI; numpy path remains DR-free.

Build: `cd ascend_npu && SOC_VERSION=Ascend910_9391 bash build.sh` (CANN 9.2.1, A3).

## Run

Inside `spatialrt-verifier` (`/workspace`):

```bash
export LD_LIBRARY_PATH=/workspace/ascend_npu/build:/workspace/ascend_npu/build/lib:$LD_LIBRARY_PATH
export SPATIALRT_ASCEND_SO=/workspace/ascend_npu/build/libspatialrt_ascend910b.so

# Full author protocol (docs table: 3 seeds x 900 steps; script default 360)
bash verifier/author_align/run_all.sh /workspace/verifier/results/author_align_p4_full_900.json
```

The arena capsule is baked on NPU if missing
(`build_demo_arena_capsule(..., device="npu:0", face_res=160)`; ~21 s, 5.3 MB) at
`verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz`.

## Results (A3 single card `Ascend910_9382`, CANN 9.2.1)

### P4 full ablation (4 regimes × 3 seeds × 900 steps × 256 envs; eval 256 eps/seed/suite)

| Regime | Train SPS | Train wall s/seed | in_domain | ood_appearance | ood_camera_geom | ood_sensor_rgbd | ood_full_sim2real |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_dr | 2213 | 104.1 | 99.61±0.32 | 0.39±0.55 | 52.60±8.94 | 17.84±9.46 | 1.82±0.66 |
| photo_2d_only | 2126 | 108.3 | 99.87±0.18 | 1.04±0.49 | 53.13±5.01 | 19.40±16.34 | 1.43±0.66 |
| geom_mat_3d_only | 2059 | 111.9 | 80.73±24.50 | 76.82±29.21 | 74.74±29.94 | 4.56±2.05 | 4.17±0.81 |
| full_spatialrt_dr | 1915 | 120.3 | 69.79±23.81 | 59.51±28.64 | 64.45±21.20 | 65.10±21.17 | 45.96±20.27 |

Receipts: `verifier/results/author_align_p4_full_900.json` (+ `.log`),
`verifier/results/author_align_no_dr_3seeds.json`, `author_align_smoke.json`,
`author_align_p2_smoke.json`, `author_align_p3_smoke.json`.

### P1 quick no_dr (3 seeds × 360 steps) also available

`in_domain = 99.35 ± 0.18%`, `2,209 env-steps/s` (same 3-seed result at 360 steps).

### Overlap (P4)

- Existing 7B-scale AIC GEMM ∥ AIV render (`verifier/results/run_all/rl_r0_concurrency.json`):
  solo AIC 317.35 TFLOPS, solo AIV 17,327 FPS, overlap efficiency **90.56%**.
- Author-aligned 118K visuomotor policy updates ∥ AIV render
  (`verifier/results/author_align_overlap.json`): solo render 3.79 s, solo policy 0.51 s,
  serial 4.39 s, concurrent 4.39 s, **overlap efficiency 0.55%** (essentially serial).

## Comparison with the author's documented numbers

- `no_dr` unseen full-OOD: ours **1.82 ± 0.66%** vs author docs **2.60 ± 1.76%** — closely
  aligned, validating env/policy/metric alignment.
- `full_spatialrt_dr` unseen full-OOD: ours **45.96 ± 20.27%** vs author docs
  **88.28 ± 1.59%** — directionally aligned but absolute gap + high seed variance
  (seed0 63.7%, seed1 17.6%, seed2 56.6%). Also one geom seed collapsed (seed1 46.1%).
- Training throughput lower than A800 (ours 1.9–2.2K env-steps/s vs docs 10.9–12.1K).

## Caveats / open alignment gaps

1. **DR RNG not bit-identical**: per-pixel noise uses torch_npu generators, not CUDA hash;
   config distributions/params are identical.
2. **3D DR renderer is an Ascend port**: camera extrinsics/intrinsics conversion and
   link-material/light/tabletop formulas follow the CUDA code, but the underlying Ascend
   Mode-B renderer (v3.1 shading/tonemap, software TMU) differs from CUDA v4; combined with
   photo/depth DR this likely contributes to the lower full-OOD success.
3. **Clean Ascend lightfield depth has many local jumps** (~20–30% pixels above the DR edge
   threshold in the 12 m arena at 64×64), so the depth-edge dropout in DR removes more
   pixels than on the author's CUDA renderer; this is the leading hypothesis for the
   full-DR gap and needs a CUDA reference run to confirm.
4. **High seed variance** (std ~20–29 for 3D regimes): seed1 collapses under 3D DR while
   no_dr/photo seeds are stable; likely DAgger instability interacting with DR noise or
   NPU training numerics; not yet reproduced on CUDA.
5. **Overlap**: small CNN policy updates do not meaningfully overlap with AIV rendering
   (0.55%); the 90.56% overlap claim holds for the 7B-scale AIC GEMM benchmark, not for
   this small policy loop.
6. `res=64` is 4-aligned so ISSUE-001 is not triggered; the 130×98 bug remains open.
