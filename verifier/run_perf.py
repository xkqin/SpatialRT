#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Performance / scaling / Python-e2e benchmarks with warmup + median/IQR."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    VARIANT,
    AscendSession,
    array_sha256,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_dense_robot_mesh,
    make_random_capsule,
    make_ring_cams,
    make_robot_mesh,
    make_synthetic_capsule,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    variant_metadata,
    write_json,
)


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def bench_lf(sess, res, n_cams, dynamic, shadow, reps=3, target_s=0.3, fixture="canonical"):
    H = W = int(res)
    if fixture == "canonical":
        # Hold-out-style P=42 capsule + near-limit dense mesh + varied ring cams/poses.
        ppos, prgb, prad = make_random_capsule(P=42, S=128, seed=2026)
        mesh = make_dense_robot_mesh()
        cams = np.tile(make_ring_cams(64, seed=9), (n_cams // 64 + 1, 1))[:n_cams]
        poses = np.tile(make_varied_poses(16, 12, seed=9), (n_cams // 16 + 1, 1, 1))[:n_cams]
        fov, exp_scale = 78.0, 0.98
    else:
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
        mesh = make_robot_mesh(12)
        cams = np.tile(default_cams(1), (n_cams, 1))
        poses = np.tile(identity_poses(1, 12), (n_cams, 1, 1))
        fov, exp_scale = 78.0, 1.0
    S_val = int(prgb.shape[2])
    P_val = int(ppos.shape[0])
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_probes_rgb_for_ascend(prgb) if VARIANT == "current" else np.ascontiguousarray(prgb, dtype=np.uint8))
    d_prad = sess.buf(prad)
    if dynamic:
        V, T, L = len(mesh["v_pos"]), len(mesh["tris"]), 12
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        V = T = L = 0
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = None
        d_poses = None
    d_cams = sess.buf(cams)
    out = sess.empty((n_cams, H, W, 4), np.float16)
    pv = sess.empty((max(64, n_cams * max(V, 1) * 32),), np.uint8)

    def call():
        lf_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad,
            poses=d_poses, cams=d_cams, out=out,
            V=V, T=T, L=L, W=W, H=H, P=P_val, S=S_val, N_cams=n_cams, fov_deg=fov, exp_scale=exp_scale,
            shadow_mode=1 if shadow else 0, mode=1, cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()
    t0 = time.perf_counter()
    call()
    sess.rt.synchronize()
    est = max(time.perf_counter() - t0, 1e-6)
    iters = max(2, min(20, int(target_s / est)))

    fps_runs, step_runs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            call()
        sess.rt.synchronize()
        dt = time.perf_counter() - t0
        fps_runs.append(n_cams * iters / dt)
        step_runs.append(dt / iters * 1000.0)

    arr = out.to_numpy(shape=(n_cams, H, W, 4), dtype=np.float16)
    row = {
        "backend": "Mode B (360 LightField)",
        "fixture": fixture,
        "resolution": f"{res}x{res}",
        "num_envs": int(n_cams),
        "dynamic": bool(dynamic),
        "contact_shadow": bool(shadow),
        "warmup_calls": 2,
        "timed_iters": int(iters),
        "repeats": int(reps),
        "fps_median": round(float(np.median(fps_runs)), 1),
        "fps_min": round(float(np.min(fps_runs)), 1),
        "fps_max": round(float(np.max(fps_runs)), 1),
        "fps_iqr": round(pct(fps_runs, 75) - pct(fps_runs, 25), 1),
        "step_ms_median": round(float(np.median(step_runs)), 4),
        "step_ms_min": round(float(np.min(step_runs)), 4),
        "step_ms_max": round(float(np.max(step_runs)), 4),
        "output_mib": round(out.nbytes / (1024 ** 2), 2),
        "output_sha256": array_sha256(arr),
    }
    for b in (d_ppos, d_prgb, d_prad, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, d_cams, out, pv):
        if b is not None:
            b.free()
    return row


def bench_gb(sess, res, n_cams, dynamic, reps=3, target_s=0.3, fixture="canonical"):
    H = W = int(res)
    if fixture == "canonical":
        mesh = make_dense_robot_mesh()
        bg_rgb, bg_dep = make_bg(8, H, W)
        n_bg = 8
        cams = np.tile(make_ring_cams(64, seed=9), (n_cams // 64 + 1, 1))[:n_cams]
        poses = np.tile(make_varied_poses(16, 12, seed=9), (n_cams // 16 + 1, 1, 1))[:n_cams]
        fov, exp_scale = 78.0, 0.98
    else:
        mesh = make_robot_mesh(12)
        bg_rgb, bg_dep = make_bg(1, H, W)
        n_bg = 1
        cams = np.tile(default_cams(1), (n_cams, 1))
        poses = np.tile(identity_poses(1, 12), (n_cams, 1, 1))
        fov, exp_scale = 78.0, 1.0
    d_bg_rgb = sess.buf(bg_rgb)
    d_bg_dep = sess.buf(bg_dep)
    d_bgidx = sess.buf((np.arange(n_cams, dtype=np.int32) % n_bg))
    d_cams = sess.buf(cams)
    if dynamic:
        V, T, L = len(mesh["v_pos"]), len(mesh["tris"]), 12
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        V = T = L = 0
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None
    out = sess.empty((n_cams, H, W, 4), np.float16)
    pv = sess.empty((max(64, n_cams * max(V, 1) * 32),), np.uint8)

    def call():
        gb_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses, cams=d_cams, bg_indices=d_bgidx,
            out=out, N_cams=n_cams, V=V, T=T, L=L, W=W, H=H, fov_deg=fov, exp_scale=exp_scale,
            mode=1, cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()
    t0 = time.perf_counter()
    call()
    sess.rt.synchronize()
    est = max(time.perf_counter() - t0, 1e-6)
    iters = max(2, min(20, int(target_s / est)))

    fps_runs, step_runs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            call()
        sess.rt.synchronize()
        dt = time.perf_counter() - t0
        fps_runs.append(n_cams * iters / dt)
        step_runs.append(dt / iters * 1000.0)

    arr = out.to_numpy(shape=(n_cams, H, W, 4), dtype=np.float16)
    row = {
        "backend": "Mode A (G-Buffer)",
        "fixture": fixture,
        "resolution": f"{res}x{res}",
        "num_envs": int(n_cams),
        "dynamic": bool(dynamic),
        "contact_shadow": bool(dynamic),
        "warmup_calls": 2,
        "timed_iters": int(iters),
        "repeats": int(reps),
        "fps_median": round(float(np.median(fps_runs)), 1),
        "fps_min": round(float(np.min(fps_runs)), 1),
        "fps_max": round(float(np.max(fps_runs)), 1),
        "fps_iqr": round(pct(fps_runs, 75) - pct(fps_runs, 25), 1),
        "step_ms_median": round(float(np.median(step_runs)), 4),
        "step_ms_min": round(float(np.min(step_runs)), 4),
        "step_ms_max": round(float(np.max(step_runs)), 4),
        "output_mib": round(out.nbytes / (1024 ** 2), 2),
        "output_sha256": array_sha256(arr),
    }
    for b in (d_bg_rgb, d_bg_dep, d_bgidx, d_cams, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, out, pv):
        if b is not None:
            b.free()
    return row


def bench_python_sensor(sess, res=128, n_cams=1024, dynamic=True, samples=5, fixture="canonical"):
    H = W = int(res)
    if fixture == "canonical":
        ppos, prgb, prad = make_random_capsule(P=42, S=128, seed=2026)
        mesh = make_dense_robot_mesh() if dynamic else None
        cams = np.tile(make_ring_cams(64, seed=9), (n_cams // 64 + 1, 1))[:n_cams]
        poses = (np.tile(make_varied_poses(16, 12, seed=9), (n_cams // 16 + 1, 1, 1))[:n_cams]
                 if dynamic else None)
        fov, exp_scale = 78.0, 0.98
    else:
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
        mesh = make_robot_mesh(12) if dynamic else None
        cams = np.tile(default_cams(1), (n_cams, 1))
        poses = np.tile(identity_poses(1, 12), (n_cams, 1, 1)) if dynamic else None
        fov, exp_scale = 78.0, 1.0
    sensor = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
        mesh=mesh, width=W, height=H, fov_deg=fov, exposure_scale=exp_scale, contact_shadow=True,
    )
    sensor.render(cams, poses=poses)  # warmup
    times = []
    for _ in range(samples):
        t0 = time.perf_counter()
        out = sensor.render(cams, poses=poses)
        times.append(time.perf_counter() - t0)
    return {
        "backend": "Mode B Python SplitSpaceAscendSensor (numpy, includes D2H)",
        "fixture": fixture,
        "resolution": f"{res}x{res}",
        "num_envs": int(n_cams),
        "dynamic": bool(dynamic),
        "repeats": int(samples),
        "fps_median": round(float(n_cams / np.median(times)), 1),
        "step_ms_median": round(float(np.median(times) * 1000.0), 3),
        "step_ms_min": round(float(np.min(times) * 1000.0), 3),
        "step_ms_max": round(float(np.max(times) * 1000.0), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "perf.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--target-s", type=float, default=0.3)
    ap.add_argument("--full", action="store_true", help="Also run large/legacy scaling cases")
    ap.add_argument("--fixture", choices=["canonical", "light"], default="canonical",
                    help="canonical: P=42 + dense mesh + varied ring cams/poses; light: old P=16 repeated")
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    rows = []

    lf_cfgs = [
        (80, 64, False, False),
        (80, 1024, False, False),
        (80, 8192, False, False),
        (128, 64, False, False),
        (128, 1024, False, False),
        (128, 4096, False, False),
        (80, 64, True, True),
        (80, 1024, True, True),
        (128, 64, True, True),
        (128, 1024, True, True),
        (128, 4096, True, True),
    ]
    if args.full:
        lf_cfgs += [(128, 32768, True, True), (80, 65535, False, False), (80, 65535, True, True)]

    for res, n_cams, dyn, sh in lf_cfgs:
        row = bench_lf(sess, res, n_cams, dyn, sh, reps=args.reps, target_s=args.target_s, fixture=args.fixture)
        rows.append(row)
        print(f"ModeB {'dyn' if dyn else 'sta'} {res:3d} N={n_cams:5d} | "
              f"{row['fps_median']:12,.1f} FPS | {row['step_ms_median']:9.3f} ms | "
              f"IQR={row['fps_iqr']:,.1f} | out={row['output_mib']:7.1f} MiB", flush=True)

    gb_cfgs = [
        (80, 1024, False),
        (128, 1024, False),
        (80, 1024, True),
        (128, 1024, True),
        (128, 4096, True),
    ]
    if args.full:
        gb_cfgs += [(80, 65535, False), (80, 65535, True), (128, 32768, True)]
    for res, n_cams, dyn in gb_cfgs:
        row = bench_gb(sess, res, n_cams, dyn, reps=args.reps, target_s=args.target_s, fixture=args.fixture)
        rows.append(row)
        print(f"ModeA {'dyn' if dyn else 'sta'} {res:3d} N={n_cams:5d} | "
              f"{row['fps_median']:12,.1f} FPS | {row['step_ms_median']:9.3f} ms | "
              f"IQR={row['fps_iqr']:,.1f} | out={row['output_mib']:7.1f} MiB", flush=True)

    py_rows = []
    for dyn in (False, True):
        r = bench_python_sensor(sess, res=128, n_cams=1024, dynamic=dyn, fixture=args.fixture)
        py_rows.append(r)
        print(f"Python sensor {'dyn' if dyn else 'sta'} 128 N=1024 | {r['fps_median']:,.1f} FPS | "
              f"{r['step_ms_median']:.3f} ms", flush=True)

    summary = {
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "single_card_note": "One visible NPU device via ASCEND_RT_VISIBLE_DEVICES; device_id=0.",
        "metadata": variant_metadata(),
        "tier1_kernel_only": rows,
        "tier3_python_sensor": py_rows,
    }
    write_json(args.out, summary)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
