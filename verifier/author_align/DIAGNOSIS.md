# Diagnosis: author-alignment gap on Ascend (no CUDA available)

Date: 2026-12-16. Environment: A3 single card `Ascend910_9382`, CANN 9.2.1, `.so` sha
`9c244e89...`. All experiments use the author-aligned code in this directory, `res=64`,
`P=42` arena capsule (`face_res=160`), `N=256`, 3 seeds unless noted.

## 1. Executive summary

| Symptom | Localized cause | Evidence |
|---|---|---|
| Fixed-900-step `full_spatialrt_dr` OOD gap (45.96±20.27 vs author 88.28±1.59) | **Mainly convergence speed / under-training at 900 steps**, plus ~9-point photo-DR cost and slight observation-distribution difference on Ascend | seed0 900: 63.7% → **1800: 83.2%** (loss 0.061→0.027); seed1 900: 17.6% → **1800: 74.6%** (loss 0.072→0.049) |
| High seed variance / seed1 collapse | **Optimization instability driven by link full-color override DR** (`full_color_link_names=('target_cube','distractor_cylinder')`), not a renderer bug | camera-only 98.8%, light-only 99.2%, tabletop-only 98.8%, **link tint-only 98.4%**, **full-color override-only 47.7%**; DR seed change still collapses |
| Possible DR renderer math bug | **Ruled out** (within Ascend kernel) | link DR kernel vs pre-modified `v_col` render: **max abs diff 0.0**; post-DR deterministic photo vs CPU reference: max 9.5e-4 (FP16 rounding); camera basis reconstruct 1.2e-7 |
| Possible NPU training numerics bug | **Ruled out** for optimizer/forward/backward | same policy/data on NPU vs CPU: loss after 15 updates 0.7321 vs 0.7316 (identical trajectory) |

## 2. Absolute gap: experiments

Single-seed component ablation at 900 steps (seed0; `in_domain` / `ood_full_sim2real` / end loss):

| Configuration | in_domain | ood_full | loss |
|---|---:|---:|---:|
| full_spatialrt_dr (baseline) | 89.8 | 63.7 | 0.0606 |
| full, link material DR off | 100.0 | 1.17 | 0.0045 |
| full, photo DR off | 98.8 | 73.1 | 0.0273 |
| full, depth DR off | 98.4 | 9.0 | 0.0108 |
| full, depth edge dropout off | 84.0 | 52.0 | 0.0859 |
| full, camera DR off | 98.4 | 51.6 | 0.0173 |
| **full, 1800 steps** | 93.4 | **83.2** | 0.0272 |

Interpretation:
- Every DR component is necessary for its corresponding OOD suite (removing link/photo/depth/camera
  hurts the matching OOD), so the DR port is directionally correct.
- Disabling photo improves OOD by ~9 points at fixed 900; disabling depth or link destroys
  OOD because the policy did not train for those corruptions (expected).
- Extending training from 900 → 1800 steps lifts the same seed from **63.7% → 83.2%**,
  approaching the author's 88.28% (900 steps). The dominant cause of the fixed-step gap is
  therefore **convergence speed**, not a non-functional DR operator.
- Why convergence is slower than the author's 900-step run: remaining candidates are
  (a) different RNG streams/order for env/link colors/replay minibatches (NPU vs CUDA),
  (b) Ascend Mode-B v3.1 renderer/software-TMU vs CUDA v4 clean observation distribution
  (e.g. clean lightfield depth has ~20–30% pixels above the DR edge threshold),
  (c) photo DR (~9 pts) combined with the small 118K-param policy at lr 2.5e-3.
  We cannot split (a) vs (b) without a CUDA golden/reference run.

## 3. Stability gap: experiments

Seed1 (policy/env seed 1) at 360 steps on `geom_mat_3d_only`; 3D components isolated
(only the listed component enabled, camera DR disabled unless noted):

| Variant | in_domain | end loss |
|---|---:|---:|
| camera DR only (extrinsics/FOV/principal) | 98.8 | 0.0112 |
| key-light DR only | 99.2 | 0.0104 |
| tabletop DR only | 98.8 | 0.0097 |
| link tint/roughness only (no full-color override) | 98.4 | 0.0093 |
| **link full-color override only** (tint/rough jitter 0) | **47.7** | **0.0994** |
| link material all | 65.6 | 0.1142 |
| DR seed changed 1001 → 7777 (geom) | 16.8 | 0.1755 |

Facts:
- The instability tracks **link full-color override**, not camera/light/tabletop/photo/depth/tint.
- Changing DR RNG seed still collapses on seed1, so it is not one pathological DR draw.
- Collapse pattern: loss stalls at ~0.10–0.15 then rises slightly late (e.g. geom seed1
  loss 0.103 @672 → 0.137 @900), while good seeds converge to ~0.01–0.02.
- With **1800 steps**, seed1 recovers: in_domain 36.3%→**94.5%**, ood_full 17.6%→**74.6%**,
  loss 0.072→0.049. So it is a bad local optimum / slow escape, not a broken environment.
- Link full-color override removes the target/distractor color cue; the policy must use
  shape/depth and is near the stability edge for this 900-step/3-seed budget. NPU policy
  forward/backward/AdamW matches CPU (0.7321 vs 0.7316 after 15 updates), so NPU numerics
  are unlikely the cause; RNG sequence differences (env states, override colors, replay
  minibatch order) plus the borderline optimization likely explain the variance versus
  the author's tight ±1.59 std.

## 4. Correctness checks performed (rules out implementation bugs)

1. **Link material DR kernel vs mesh edit**: rendering with `link_mat_dr` equals rendering
   with the same tint/override/roughness baked into `v_col` — **max abs diff 0.0,
   exact fraction 1.0**.
2. **Post-DR photometric deterministic path** (no noise) vs a NumPy line-by-line copy of
   `eval_sensor_pixel_dr`: max abs diff 9.5e-4, mean 1.3e-4 (FP16 output rounding).
3. **Camera extrinsics/intrinsics conversion**: RH meter quaternion → Ascend Euler basis
   reconstruction error 1.2e-7; matches CUDA `k_prepare_isaac_cameras`.
4. **DR parameter sanity**: no NaN/Inf, link_mat in expected range, fov 55.5–64.5°,
   exposure 0.90–1.12; tabletop styles 0–3; per-env mean RGB 0.36–0.76.
5. **NPU vs CPU training**: identical seed/data policy loss curve within FP noise.
6. **No-DR alignment**: no_dr OOD full 1.82±0.66% vs author 2.60±1.76% (close).

## 5. What would close the remaining uncertainty

- A CUDA reference run (same seeds/fixture) or golden observations to separate RNG-stream
  effects from Ascend renderer observation differences.
- If forced to act without CUDA:
  1. Run the author protocol with more steps (1800) → already reaches 83.2% OOD on seed0;
     or use 5+ seeds to average out the link-override instability.
  2. Stabilize link full-color override optimization without changing the method
     (e.g., avoid changing hyperparameters? The method fixes lr/beta; longer schedule is the
     least invasive).
  3. Optionally compare clean Ascend lightfield depth smoothness vs CUDA golden if ever
     available.
