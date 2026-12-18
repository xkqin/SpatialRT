#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author 3.1 throughput protocol: 3 independent processes x (5 warmup + 20 device-event
timed samples) -> pooled_60.

Default proxy fixture: 12-link box chain (96v/144t), P=16, S=192, 128x128, B=1024,
single-stream device-resident output (rgbd=True: FP16 RGB-D 8B/px; rgbd=False: RGB u8 3B/px).
Also supports --fixture canonical (P=42 dense 276v/504t, S=128 cap) and --fixture s256.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    AscendSession,
    AclEventTimer,
    array_sha256,
    default_cams,
    identity_poses,
    lf_render,
    make_dense_robot_mesh,
    make_random_capsule,
    make_ring_cams,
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


def build_fixture(fixture: str, B: int, W: int, H: int):
    if fixture == "proxy":
        ppos, prgb, prad = make_synthetic_capsule(P=16, S=192)
        mesh = make_robot_mesh(L=12)  # 96 verts / 144 tris
        cams = np.tile(default_cams(1), (B, 1))
        poses = identity_poses(B, 12)
        fov, exp_scale = 78.0, 1.0
    elif fixture == "canonical":
        ppos, prgb, prad = make_random_capsule(P=42, S=128, seed=2026)
        mesh = make_dense_robot_mesh()  # 276v/504t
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


def worker(args) -> None:
    B, W, H = args.batch, args.width, args.height
    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    ppos, prgb, prad, mesh, cams, poses, fov, exp_scale = build_fixture(args.fixture, B, W, H)
    P, S = int(ppos.shape[0]), int(prgb.shape[2])
    V, T, L = len(mesh["v_pos"]), len(mesh["tris"]), 12
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_rgb(prgb))
    d_prad = sess.buf(prad)
    d_cams = sess.buf(cams)
    d_poses = sess.buf(poses)
    d_vpos = sess.buf(mesh["v_pos"])
    d_vnrm = sess.buf(mesh["v_nrm"])
    d_vcol = sess.buf(mesh["v_col"])
    d_vlnk = sess.buf(mesh["v_link"])
    d_tris = sess.buf(mesh["tris"])
    is_rgbd = (args.rgbd == "rgbd")
    if is_rgbd:
        out = sess.empty((B, H, W, 4), np.float16)
        mode = 1
    else:
        out = sess.empty((B, H, W, 3), np.uint8)
        mode = 0
    pv = sess.empty((max(64, B * max(V, 1) * 32),), np.uint8)

    def call():
        lf_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad, poses=d_poses,
            cams=d_cams, out=out, V=V, T=T, L=L, W=W, H=H, P=P, S=S, N_cams=B,
            fov_deg=fov, exp_scale=exp_scale, shadow_mode=1, mode=mode, cams_per_world=1, pv=pv,
        )

    timer = AclEventTimer(sess.rt)
    # 5 warmup + sync
    for _ in range(5):
        call()
    sess.rt.synchronize()
    samples_ms = []
    for _ in range(20):
        ms = timer.time_ms(call, sess.rt.stream, repeats=1)
        samples_ms.append(ms)
    timer.close()
    sess.rt.synchronize()
    if is_rgbd:
        arr = out.to_numpy(shape=(B, H, W, 4), dtype=np.float16)
        finite = bool(np.isfinite(arr).all())
    else:
        arr = out.to_numpy(shape=(B, H, W, 3), dtype=np.uint8)
        finite = True
    res = {
        "pid": __import__("os").getpid(),
        "fixture": args.fixture,
        "rgbd": bool(is_rgbd),
        "batch": B,
        "resolution": f"{W}x{H}",
        "num_envs": B,
        "P": P, "S": S, "V": V, "T": T, "L": L,
        "warmup": 5,
        "samples_ms": [round(x, 6) for x in samples_ms],
        "median_ms": round(float(np.median(samples_ms)), 6),
        "fps_median": round(B / (float(np.median(samples_ms)) / 1000.0), 1),
        "min_ms": round(float(np.min(samples_ms)), 6),
        "max_ms": round(float(np.max(samples_ms)), 6),
        "out_finite": finite,
        "output_sha256": array_sha256(arr),
        "variant": VARIANT,
    }
    if args.worker_out:
        write_json(Path(args.worker_out), res)
    else:
        print(json.dumps(res))
    for b in (d_ppos, d_prgb, d_prad, d_cams, d_poses, d_vpos, d_vnrm, d_vcol,
              d_vlnk, d_tris, out, pv):
        b.free()


def parent(args) -> None:
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    modes = [True, False] if args.rgbd == "both" else [args.rgbd == "rgbd"]
    report = {
        "metadata": variant_metadata(),
        "protocol": {
            "processes": 3, "warmup_per_process": 5, "timed_samples_per_process": 20,
            "total_samples": 60, "timer": "device event (aclrtEventElapsedTime)",
            "fixture": args.fixture, "batch": args.batch,
            "resolution": f"{args.width}x{args.height}",
        },
        "cases": [],
    }
    for rgbd in modes:
        proc_results = []
        for pi in range(3):
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "--worker",
                "--so", str(args.so), "--device-id", str(args.device_id),
                "--fixture", args.fixture, "--batch", str(args.batch),
                "--width", str(args.width), "--height", str(args.height),
                "--rgbd", "rgbd" if rgbd else "rgb",
            ]
            print(f"[pooled] rgbd={rgbd} process {pi+1}/3 ...", flush=True)
            raw = subprocess.check_output(cmd, text=True)
            # worker prints a single JSON line
            line = [ln for ln in raw.strip().splitlines() if ln.strip().startswith("{")][-1]
            proc_results.append(json.loads(line))
        pooled = [x for r in proc_results for x in r["samples_ms"]]
        med = float(np.median(pooled))
        shas = {r["output_sha256"] for r in proc_results}
        case = {
            "rgbd": rgbd,
            "pixel_format": "FP16 RGB-D (8B)" if rgbd else "RGB u8 (3B)",
            "per_process": [
                {"pid": r["pid"], "median_ms": r["median_ms"], "fps_median": r["fps_median"],
                 "min_ms": r["min_ms"], "max_ms": r["max_ms"]}
                for r in proc_results
            ],
            "pooled_60": {
                "median_ms": round(med, 6),
                "fps_median": round(args.batch / (med / 1000.0), 1),
                "min_ms": round(float(np.min(pooled)), 6),
                "max_ms": round(float(np.max(pooled)), 6),
                "n_samples": len(pooled),
            },
            "output_sha256_all_equal": len(shas) == 1,
            "output_sha256": proc_results[0]["output_sha256"],
            "out_finite": all(r["out_finite"] for r in proc_results),
            "pass": bool(len(shas) == 1 and all(r["out_finite"] for r in proc_results)),
        }
        report["cases"].append(case)
        print(f"[pooled] rgbd={rgbd} pooled_60: median={case['pooled_60']['median_ms']:.4f} ms "
              f"fps_median={case['pooled_60']['fps_median']:,.1f} "
              f"min={case['pooled_60']['min_ms']:.4f} max={case['pooled_60']['max_ms']:.4f} "
              f"sha_eq={case['output_sha256_all_equal']}", flush=True)
    report["all_pass"] = all(c["pass"] for c in report["cases"])
    write_json(out, report)
    print(f"Wrote {out}")
    if not report["all_pass"]:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "bench_b1024_pooled.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--fixture", choices=["proxy", "canonical", "s256"], default="proxy")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--rgbd", choices=["both", "rgbd", "rgb"], default="both")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-out", type=Path, default=None)
    args = ap.parse_args()
    if args.worker:
        worker(args)
    else:
        parent(args)


if __name__ == "__main__":
    main()
