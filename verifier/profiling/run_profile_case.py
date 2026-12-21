#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-case profiling harness for SpatialRT Ascend kernels (msprof target process).

Prints a one-line JSON summary (warmup + timed calls, output sha) and runs the kernel
with production-identical arguments. Designed to be launched under `msprof`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (  # noqa: E402
    VARIANT, AscendSession, array_sha256, default_cams, gb_render, identity_poses, lf_render,
    make_bg, make_dense_robot_mesh, make_random_capsule, make_ring_cams, make_robot_mesh,
    make_synthetic_capsule, make_varied_poses, pack_probes_rgb_for_ascend,
)


def build_fixture(fixture: str, B: int):
    if fixture == "canonical":
        ppos, prgb, prad = make_random_capsule(P=42, S=128, seed=2026)
        mesh = make_dense_robot_mesh()
        cams = np.tile(make_ring_cams(64, seed=9), (B // 64 + 1, 1))[:B]
        poses = np.tile(make_varied_poses(16, 12, seed=9), (B // 16 + 1, 1, 1))[:B]
        fov, exp_scale = 78.0, 0.98
    elif fixture in ("light", "p1"):
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
        if fixture == "p1":
            ppos, prgb, prad = ppos[:1], prgb[:1], prad[:1]
        mesh = make_robot_mesh(L=12)
        cams = np.tile(default_cams(1), (B, 1))
        poses = identity_poses(B, 12)
        fov, exp_scale = 78.0, 1.0
    elif fixture == "proxy":
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=192)
        mesh = make_robot_mesh(L=12)
        cams = np.tile(default_cams(1), (B, 1))
        poses = identity_poses(B, 12)
        fov, exp_scale = 78.0, 1.0
    elif fixture == "s160":
        ppos, prgb, prad = make_random_capsule(P=42, S=160, seed=2026)
        mesh = make_dense_robot_mesh()
        cams = np.tile(make_ring_cams(64, seed=9), (B // 64 + 1, 1))[:B]
        poses = np.tile(make_varied_poses(16, 12, seed=9), (B // 16 + 1, 1, 1))[:B]
        fov, exp_scale = 78.0, 0.98
    elif fixture == "s256":
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=256)
        mesh = make_robot_mesh(L=12)
        cams = np.tile(default_cams(1), (B, 1))
        poses = identity_poses(B, 12)
        fov, exp_scale = 78.0, 1.0
    else:
        raise ValueError(fixture)
    return ppos, prgb, prad, mesh, cams, poses, fov, exp_scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["b", "a"], default="b")
    ap.add_argument("--fixture", default="canonical")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--n-cams", type=int, default=1024)
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--oak", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--so", default=str(HERE.parent / "build_current" / "libspatialrt_ascend910b.so"))
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    W = args.width or args.res
    H = args.height or args.res
    B = args.n_cams
    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    ppos, prgb, prad, mesh, cams, poses, fov, exp_scale = build_fixture(args.fixture, B)
    if args.oak:
        mesh = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mesh.items()}
        mesh["v_col"][::3, 3] = -2.0
    P, S = int(ppos.shape[0]), int(prgb.shape[2])
    V, T, L = (len(mesh["v_pos"]), len(mesh["tris"]), 12) if args.dynamic else (0, 0, 0)
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_probes_rgb_for_ascend(prgb) if VARIANT == "current" else prgb)
    d_prad = sess.buf(prad)
    d_cams = sess.buf(cams)
    if args.mode == "b":
        out = sess.empty((B, H, W, 4), np.float16)
        pv = sess.empty((max(64, B * max(V, 1) * 32),), np.uint8)
        if args.dynamic:
            d_vpos = sess.buf(mesh["v_pos"])
            d_vnrm = sess.buf(mesh["v_nrm"])
            d_vcol = sess.buf(mesh["v_col"])
            d_vlnk = sess.buf(mesh["v_link"])
            d_tris = sess.buf(mesh["tris"])
            d_poses = sess.buf(poses)
        else:
            d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None

        def call():
            lf_render(sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
                      probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad, poses=d_poses,
                      cams=d_cams, out=out, V=V, T=T, L=L, W=W, H=H, P=P, S=S, N_cams=B,
                      fov_deg=fov, exp_scale=exp_scale, shadow_mode=1 if args.shadow else 0,
                      mode=1, cams_per_world=1, pv=pv)
    else:
        bg_rgb, bg_dep = make_bg(8, H, W)
        d_bg_rgb, d_bg_dep = sess.buf(bg_rgb), sess.buf(bg_dep)
        d_bgidx = sess.buf((np.arange(B, dtype=np.int32) % 8))
        out = sess.empty((B, H, W, 4), np.float16)
        pv = sess.empty((max(64, B * max(V, 1) * 32),), np.uint8)
        if args.dynamic:
            d_vpos = sess.buf(mesh["v_pos"])
            d_vnrm = sess.buf(mesh["v_nrm"])
            d_vcol = sess.buf(mesh["v_col"])
            d_vlnk = sess.buf(mesh["v_link"])
            d_tris = sess.buf(mesh["tris"])
            d_poses = sess.buf(poses)
        else:
            d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None

        def call():
            gb_render(sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
                      bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses, cams=d_cams,
                      bg_indices=d_bgidx, out=out, N_cams=B, V=V, T=T, L=L, W=W, H=H,
                      fov_deg=fov, exp_scale=exp_scale, mode=1, cams_per_world=1, pv=pv)

    for _ in range(args.warmup):
        call()
    sess.rt.synchronize()
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        call()
        sess.rt.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = out.to_numpy(shape=(B, H, W, 4), dtype=np.float16)
    med = float(np.median(times))
    res = {
        "name": args.name or f"{args.mode}_{args.fixture}_{args.res}_{B}",
        "mode": args.mode, "fixture": args.fixture, "res": f"{W}x{H}", "B": B,
        "dynamic": bool(args.dynamic), "shadow": bool(args.shadow), "oak": bool(args.oak),
        "P": P, "S": S, "V": V, "T": T,
        "median_ms": round(med, 4), "min_ms": round(float(np.min(times)), 4),
        "max_ms": round(float(np.max(times)), 4),
        "fps": round(B / (med / 1000.0), 1),
        "finite": bool(np.isfinite(arr).all()), "sha256": array_sha256(arr),
    }
    print("PROFILE_RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
