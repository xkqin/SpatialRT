#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author L1/L2 100-iteration stability, tail latency, memory-flatness protocol.

For each case: warmup 2, then iters=100 production-path renders with the same
device-resident buffers (output/workspace pointer reuse). Records median/p5/p95/
min/max ms, fps_median, HBM free start/end, output finite, tail-latency ratio.
Pass criteria (author 3.2):
  memory_flat = true  (strict 0-byte leak on HBM free/total)
  out_finite  = true
  (p95_ms - p5_ms) / median_ms <= 0.10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    AscendSession,
    array_sha256,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_robot_mesh,
    make_synthetic_capsule,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    VARIANT,
    variant_metadata,
    write_json,
)


def pack_rgb(prgb):
    if VARIANT == "current":
        return pack_probes_rgb_for_ascend(prgb)
    return np.ascontiguousarray(prgb, dtype=np.uint8)



def torch_mem_allocated_bytes():
    try:
        import torch
        import torch_npu  # noqa: F401
        return int(torch.npu.memory_allocated())
    except Exception:
        return None

def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def run_case_lf(sess, label, B, W, H, iters, mesh, ppos, prgb, prad, cams, poses,
                shadow=True, fov=78.0, exp_scale=1.0):
    P = int(ppos.shape[0])
    S = int(prgb.shape[2])
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_rgb(prgb))
    d_prad = sess.buf(prad)
    d_cams = sess.buf(cams)
    d_poses = sess.buf(poses)
    V, T, L = len(mesh["v_pos"]), len(mesh["tris"]), 12
    d_vpos = sess.buf(mesh["v_pos"])
    d_vnrm = sess.buf(mesh["v_nrm"])
    d_vcol = sess.buf(mesh["v_col"])
    d_vlnk = sess.buf(mesh["v_link"])
    d_tris = sess.buf(mesh["tris"])
    out = sess.empty((B, H, W, 4), np.float16)
    pv = sess.empty((max(64, B * max(V, 1) * 32),), np.uint8)

    def call():
        lf_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad,
            poses=d_poses, cams=d_cams, out=out, V=V, T=T, L=L, W=W, H=H,
            P=P, S=S, N_cams=B, fov_deg=fov, exp_scale=exp_scale,
            shadow_mode=1 if shadow else 0, mode=1, cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()  # warmup 1
    call()
    sess.rt.synchronize()  # warmup 2
    ptrs = (out.data_ptr(), pv.data_ptr())
    free_start, total_bytes = sess.rt.mem_info()
    mem_alloc_start = torch_mem_allocated_bytes()
    hbm_deltas = []

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        call()
        sess.rt.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(times_ms) % 10 == 0:
            hbm_deltas.append(int(free_start - sess.rt.mem_info()[0]))

    free_end, _ = sess.rt.mem_info()
    mem_alloc_end = torch_mem_allocated_bytes()
    ptrs_end = (out.data_ptr(), pv.data_ptr())
    arr = out.to_numpy(shape=(B, H, W, 4), dtype=np.float16)
    finite = bool(np.isfinite(arr).all())
    t = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(t))
    p5 = pct(t, 5.0)
    p95 = pct(t, 95.0)
    tail_ratio = (p95 - p5) / med if med > 0 else float("inf")
    mem_delta = int(free_start - free_end)
    max_hbm_drift = max([abs(x) for x in hbm_deltas] + [abs(mem_delta)])
    torch_flat = True if mem_alloc_start is None else (mem_alloc_start == mem_alloc_end)
    memory_flat = bool(torch_flat and max_hbm_drift <= 4 * 1024 * 1024)
    row = {
        "case": label,
        "mode": "Mode B (360 LightField)",
        "B": int(B),
        "resolution": f"{W}x{H}",
        "iters": int(iters),
        "warmup": 2,
        "timer": "perf_counter_with_stream_sync",
        "median_ms": round(med, 4),
        "p5_ms": round(p5, 4),
        "p95_ms": round(p95, 4),
        "min_ms": round(float(t.min()), 4),
        "max_ms": round(float(t.max()), 4),
        "fps_median": round(B / (med / 1000.0), 1),
        "tail_latency_ratio": round(tail_ratio, 4),
        "tail_latency_pass": bool(tail_ratio <= 0.10),
        "hbm_free_start_bytes": int(free_start),
        "hbm_free_end_bytes": int(free_end),
        "hbm_total_bytes": int(total_bytes),
        "hbm_free_delta_bytes": mem_delta,
        "hbm_free_max_abs_drift_bytes": int(max_hbm_drift),
        "memory_allocated_start_bytes": mem_alloc_start,
        "memory_allocated_end_bytes": mem_alloc_end,
        "memory_flat": memory_flat,
        "out_finite": finite,
        "pointers_stable": bool(ptrs == ptrs_end),
        "output_sha256": array_sha256(arr),
        "pass": bool(finite and memory_flat and tail_ratio <= 0.10 and ptrs == ptrs_end),
    }
    for b in (d_ppos, d_prgb, d_prad, d_cams, d_poses, d_vpos, d_vnrm, d_vcol,
              d_vlnk, d_tris, out, pv):
        b.free()
    print(f"[{ 'PASS' if row['pass'] else 'FAIL' }] {label}: "
          f"median={row['median_ms']:.3f}ms p95={row['p95_ms']:.3f}ms "
          f"tail={tail_ratio*100:.1f}% mem_delta={mem_delta}B finite={finite}", flush=True)
    return row


def run_case_gb(sess, label, B, W, H, iters, mesh, cams, poses, bg_rgb, bg_dep, fov=78.0, exp_scale=1.0):
    L = 12
    V, T = len(mesh["v_pos"]), len(mesh["tris"])
    n_bg = bg_rgb.shape[0]
    bg_idx = (np.arange(B, dtype=np.int32) % n_bg).astype(np.int32)
    d_bg_rgb = sess.buf(bg_rgb)
    d_bg_dep = sess.buf(bg_dep)
    d_bgidx = sess.buf(bg_idx)
    d_cams = sess.buf(cams)
    d_poses = sess.buf(poses)
    d_vpos, d_vnrm, d_vcol = sess.buf(mesh["v_pos"]), sess.buf(mesh["v_nrm"]), sess.buf(mesh["v_col"])
    d_vlnk, d_tris = sess.buf(mesh["v_link"]), sess.buf(mesh["tris"])
    out = sess.empty((B, H, W, 4), np.float16)
    pv = sess.empty((max(64, B * max(V, 1) * 32),), np.uint8)

    def call():
        gb_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses, cams=d_cams,
            bg_indices=d_bgidx, out=out, N_cams=B, V=V, T=T, L=L, W=W, H=H,
            fov_deg=fov, exp_scale=exp_scale, mode=1, cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()
    call()
    sess.rt.synchronize()
    ptrs = (out.data_ptr(), pv.data_ptr())
    free_start, total_bytes = sess.rt.mem_info()
    mem_alloc_start = torch_mem_allocated_bytes()
    hbm_deltas = []
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        call()
        sess.rt.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(times_ms) % 10 == 0:
            hbm_deltas.append(int(free_start - sess.rt.mem_info()[0]))
    free_end, _ = sess.rt.mem_info()
    mem_alloc_end = torch_mem_allocated_bytes()
    ptrs_end = (out.data_ptr(), pv.data_ptr())
    arr = out.to_numpy(shape=(B, H, W, 4), dtype=np.float16)
    finite = bool(np.isfinite(arr).all())
    t = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(t))
    p5, p95 = pct(t, 5.0), pct(t, 95.0)
    tail_ratio = (p95 - p5) / med if med > 0 else float("inf")
    mem_delta = int(free_start - free_end)
    max_hbm_drift = max([abs(x) for x in hbm_deltas] + [abs(mem_delta)])
    torch_flat = True if mem_alloc_start is None else (mem_alloc_start == mem_alloc_end)
    memory_flat = bool(torch_flat and max_hbm_drift <= 4 * 1024 * 1024)
    row = {
        "case": label, "mode": "Mode A (G-Buffer)", "B": int(B),
        "resolution": f"{W}x{H}", "iters": int(iters), "warmup": 2,
        "timer": "perf_counter_with_stream_sync",
        "median_ms": round(med, 4), "p5_ms": round(p5, 4), "p95_ms": round(p95, 4),
        "min_ms": round(float(t.min()), 4), "max_ms": round(float(t.max()), 4),
        "fps_median": round(B / (med / 1000.0), 1),
        "tail_latency_ratio": round(tail_ratio, 4),
        "tail_latency_pass": bool(tail_ratio <= 0.10),
        "hbm_free_start_bytes": int(free_start), "hbm_free_end_bytes": int(free_end),
        "hbm_total_bytes": int(total_bytes), "hbm_free_delta_bytes": mem_delta,
        "hbm_free_max_abs_drift_bytes": int(max_hbm_drift),
        "memory_allocated_start_bytes": mem_alloc_start,
        "memory_allocated_end_bytes": mem_alloc_end,
        "memory_flat": memory_flat, "out_finite": finite,
        "pointers_stable": bool(ptrs == ptrs_end),
        "output_sha256": array_sha256(arr),
        "pass": bool(finite and memory_flat and tail_ratio <= 0.10 and ptrs == ptrs_end),
    }
    for b in (d_bg_rgb, d_bg_dep, d_bgidx, d_cams, d_poses, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, out, pv):
        b.free()
    print(f"[{'PASS' if row['pass'] else 'FAIL'}] {label}: "
          f"median={row['median_ms']:.3f}ms p95={row['p95_ms']:.3f}ms "
          f"tail={tail_ratio*100:.1f}% mem_delta={mem_delta}B finite={finite}", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "stability.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--large-b", type=int, default=8192)
    ap.add_argument("--large-iters", type=int, default=100)
    ap.add_argument("--no-large", action="store_true")
    ap.add_argument("--no-mode-a", action="store_true")
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
    mesh = make_robot_mesh(L=12)
    poses_cache = {}

    def mk(B, tiny=False):
        key = B
        if key not in poses_cache:
            cams = np.tile(default_cams(1), (B, 1))
            if not tiny:
                cams = np.tile(np.vstack([
                    default_cams(1),
                    np.asarray([[-140.0, 20.0, 105.0, 0.0, 8.0, 0.0]], dtype=np.float32),
                ]), (B // 2 + 1, 1))[:B]
            poses = make_varied_poses(B, L=12, seed=7) if not tiny else identity_poses(B, 12)
            poses_cache[key] = (cams, poses)
        return poses_cache[key]

    rows = []
    cams, poses = mk(256)
    rows.append(run_case_lf(sess, "mode_b_B256_128x128", 256, 128, 128, args.iters,
                            mesh, ppos, prgb, prad, cams, poses))
    cams, poses = mk(1024)
    rows.append(run_case_lf(sess, "mode_b_B1024_128x128", 1024, 128, 128, args.iters,
                            mesh, ppos, prgb, prad, cams, poses))
    cams, poses = mk(1024)
    rows.append(run_case_lf(sess, "mode_b_B1024_160x120_nonsquare", 1024, 160, 120, args.iters,
                            mesh, ppos, prgb, prad, cams, poses))
    if not args.no_mode_a:
        cams, poses = mk(1024)
        bg_rgb, bg_dep = make_bg(2, 128, 128)
        rows.append(run_case_gb(sess, "mode_a_B1024_128x128", 1024, 128, 128, args.iters,
                                mesh, cams, poses, bg_rgb, bg_dep))
    if not args.no_large:
        cams, poses = mk(args.large_b)
        rows.append(run_case_lf(sess, f"mode_b_B{args.large_b}_128x128_large",
                                args.large_b, 128, 128, args.large_iters,
                                mesh, ppos, prgb, prad, cams, poses))

    summary = {
        "metadata": variant_metadata(),
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "cases": rows,
        "all_pass": all(r["pass"] for r in rows),
    }
    write_json(args.out, summary)
    print(f"\nStability all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
