#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a visual/metrics suite for one backend variant.

Outputs arrays.npz (all stills + video frame sequences) and meta.json for later
baseline-vs-current PSNR/MAE and image/video composition by compare_visual_metrics.py.
Run with SPATIALRT_VARIANT=baseline|current (and optionally SPATIALRT_ASCEND_SO).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    REPO_ROOT,
    VARIANT,
    AscendSession,
    array_sha256,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_constant_capsule,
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


def rgb_layout(prgb: np.ndarray) -> np.ndarray:
    """Match kernel RGB cache layout: baseline=3-byte, current=S<=128 two-plane."""
    if VARIANT == "current":
        return np.ascontiguousarray(pack_probes_rgb_for_ascend(prgb))
    return np.ascontiguousarray(prgb, dtype=np.uint8)


def orbit_cams(n: int, radius: float = 175.0, z: float = 95.0, target=(0.0, 0.0, 40.0)):
    cams = np.zeros((n, 6), dtype=np.float32)
    tx, ty, tz = target
    for i in range(n):
        ang = 2.0 * math.pi * i / max(n, 1)
        ex = radius * math.cos(ang)
        ey = radius * math.sin(ang)
        ez = z + 10.0 * math.sin(2.0 * ang)
        dx, dy, dz = tx - ex, ty - ey, tz - ez
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        cams[i] = [ex, ey, ez,
                   math.degrees(math.asin(max(-1.0, min(1.0, dz / d)))),
                   math.degrees(math.atan2(dy, dx)), 0.0]
    return cams




def make_showcase_capsule(P: int = 16, S: int = 128, seed: int = 2026):
    """Structured procedural environment capsule (readable colors/depth for preview)."""
    rng = np.random.default_rng(seed)
    ang = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    ppos = np.stack(
        [120.0 * np.cos(ang), 120.0 * np.sin(ang), np.full(P, 110.0)], axis=1
    ).astype(np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / max(S - 1, 1)
    v = yy / max(S - 1, 1)
    base_cols = [
        (0.92, 0.35, 0.22), (0.20, 0.72, 0.36), (0.22, 0.48, 0.92),
        (0.92, 0.78, 0.22), (0.66, 0.32, 0.88), (0.18, 0.78, 0.82),
    ]
    prgb = np.zeros((P, 6, S, S, 3), dtype=np.uint8)
    prad = np.zeros((P, 6, S, S), dtype=np.float32)
    checker = (((np.floor(u * 7.0) + np.floor(v * 7.0)) % 2.0) * 0.16 + 0.84).astype(np.float32)
    bands = (0.88 + 0.12 * np.sin(v * 12.0 * np.pi)).astype(np.float32)
    for pi in range(P):
        for f in range(6):
            c = base_cols[f]
            # subtle spatial variation + soft bright grid lines
            grid = ((np.abs(np.sin(u * 6.0 * np.pi)) < 0.06) |
                    (np.abs(np.sin(v * 6.0 * np.pi)) < 0.06)).astype(np.float32)
            for ch in range(3):
                val = c[ch] * checker * bands + 0.22 * grid * (1.0 - c[ch])
                prgb[pi, f, :, :, ch] = np.clip(val * 255.0 + 0.5, 0, 255).astype(np.uint8)
            wave = 30.0 * np.sin(2.0 * np.pi * u) * np.cos(2.0 * np.pi * v)
            prad[pi, f] = (240.0 + 45.0 * (f / 5.0) + wave).astype(np.float32)
    return ppos, prgb, prad

def load_arena_capsule():
    cap = REPO_ROOT / "verifier" / "assets" / "spatialrt_vdr_ablation_arena_fr160.npz"
    z = np.load(cap, allow_pickle=False)
    if "probes_pos_cm" in z.files:
        ppos = z["probes_pos_cm"].astype(np.float32)
    else:
        ppos = (z["probes_pos_m"].astype(np.float32) * 100.0)
    prgb = z["probes_rgb_u8" if "probes_rgb_u8" in z.files else "probes_rgb"].astype(np.uint8)
    if "probes_rad_cm" in z.files:
        prad = z["probes_rad_cm"].astype(np.float32)
    else:
        prad = z["probes_rad_m_f16"].astype(np.float32) * 100.0
    return ppos, prgb, prad


def render_lf(sess, ppos, prgb, prad, mesh_np, cams, poses, W, H,
              fov=78.0, exp_scale=1.0, shadow=0, N_cams=None):
    P = int(ppos.shape[0])
    S = int(prgb.shape[2])
    N = int(cams.shape[0] if N_cams is None else N_cams)
    V = int(len(mesh_np["v_pos"])) if mesh_np is not None else 0
    T = int(len(mesh_np["tris"])) if mesh_np is not None else 0
    L = int(mesh_np.get("L", 12)) if mesh_np is not None else 0
    bufs = [sess.buf(ppos), sess.buf(rgb_layout(prgb)), sess.buf(prad), sess.buf(cams)]
    if V > 0:
        dbufs = [sess.buf(mesh_np["v_pos"]), sess.buf(mesh_np["v_nrm"]),
                 sess.buf(mesh_np["v_col"]), sess.buf(mesh_np["v_link"]),
                 sess.buf(mesh_np["tris"]), sess.buf(poses)]
        v_pos, v_nrm, v_col, v_lnk, tris, dposes = dbufs
    else:
        dbufs = []
        v_pos = v_nrm = v_col = v_lnk = tris = dposes = None
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)
    lf_render(sess, v_pos=v_pos, v_nrm=v_nrm, v_col=v_col, v_link=v_lnk, tris=tris,
              probes_pos=bufs[0], probes_rgb=bufs[1], probes_rad=bufs[2],
              poses=dposes, cams=bufs[3], out=out, V=V, T=T, L=L,
              W=W, H=H, P=P, S=S, N_cams=N, fov_deg=fov, exp_scale=exp_scale,
              shadow_mode=shadow, mode=1, cams_per_world=1, pv=pv)
    sess.rt.synchronize()
    arr = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    return arr


def render_gb(sess, mesh_np, bg_rgb, bg_depth, cams, poses, bg_indices, W, H,
              fov=78.0, exp_scale=1.0):
    N = int(cams.shape[0])
    V = int(len(mesh_np["v_pos"])) if mesh_np is not None else 0
    T = int(len(mesh_np["tris"])) if mesh_np is not None else 0
    L = int(mesh_np.get("L", 12)) if mesh_np is not None else 0
    dcams = sess.buf(cams)
    dbg_rgb = sess.buf(bg_rgb)
    dbg_dep = sess.buf(bg_depth)
    dbg_idx = sess.buf(bg_indices)
    if V > 0:
        v_pos = sess.buf(mesh_np["v_pos"]); v_nrm = sess.buf(mesh_np["v_nrm"])
        v_col = sess.buf(mesh_np["v_col"]); v_lnk = sess.buf(mesh_np["v_link"])
        tris = sess.buf(mesh_np["tris"]); dposes = sess.buf(poses)
    else:
        v_pos = v_nrm = v_col = v_lnk = tris = dposes = None
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)
    gb_render(sess, v_pos=v_pos, v_nrm=v_nrm, v_col=v_col, v_link=v_lnk, tris=tris,
              bg_rgb=dbg_rgb, bg_depth=dbg_dep, poses=dposes, cams=dcams,
              bg_indices=dbg_idx, out=out, N_cams=N, V=V, T=T, L=L,
              W=W, H=H, fov_deg=fov, exp_scale=exp_scale, mode=1,
              cams_per_world=1, pv=pv)
    sess.rt.synchronize()
    return out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sess = AscendSession(so_path=args.so, device_id=args.device_id)

    arrays = {}
    meta = {"variant": VARIANT, "metadata": variant_metadata(), "scenes": {}}

    def rec(name, arr, kind, desc):
        arrays[name] = arr
        meta["scenes"][name] = {
            "kind": kind, "desc": desc, "shape": list(arr.shape),
            "dtype": str(arr.dtype), "sha256": array_sha256(arr),
        }
        print(f"[visual] {name}: {arr.shape} sha={array_sha256(arr)[:12]}", flush=True)

    rng_capsule = make_showcase_capsule(P=16, S=128, seed=2026)
    syn128 = make_showcase_capsule(P=16, S=128, seed=2030)
    dense = make_dense_robot_mesh()
    robot = make_robot_mesh(L=12)
    cam_ring1 = make_ring_cams(1, seed=9)
    pose1 = make_varied_poses(1, 12, seed=9)

    # 1) Mode B static synthetic / random capsule
    rec("still_mode_b_static_128",
        render_lf(sess, *rng_capsule, None, cam_ring1, identity_poses(1, 12),
                  W=128, H=128, fov=78.0, exp_scale=0.98, shadow=0),
        "still", "Mode B static, showcase capsule P16 S128, 128x128")

    # 2) Mode B dynamic + contact shadow (dense robot mesh)
    rec("still_mode_b_dynamic_shadow_128",
        render_lf(sess, *rng_capsule, dense, cam_ring1, pose1,
                  W=128, H=128, fov=78.0, exp_scale=0.98, shadow=1),
        "still", "Mode B dynamic dense robot + contact shadow, 128x128")

    # 3) Mode B non-square dynamic
    cams_ns = default_cams(1)
    rec("still_mode_b_dynamic_nonsquare_160x120",
        render_lf(sess, *syn128, robot, cams_ns, identity_poses(1, 12),
                  W=160, H=120, fov=78.0, exp_scale=1.0, shadow=1),
        "still", "Mode B dynamic robot, non-square 160x120")

    # 4) Mode A dynamic with background
    bg128_rgb, bg128_dep = make_bg(2, 128, 128)
    rec("still_mode_a_dynamic_128",
        render_gb(sess, dense, bg128_rgb, bg128_dep, cam_ring1, pose1,
                  np.zeros((1,), np.int32), W=128, H=128, fov=78.0, exp_scale=0.98),
        "still", "Mode A dynamic dense robot + bg, 128x128")

    # 5) UHD S=160 real RL arena capsule
    are_ppos, are_prgb, are_prad = load_arena_capsule()
    rec("still_mode_b_uhd_s160_arena",
        render_lf(sess, are_ppos, are_prgb, are_prad, dense, cam_ring1, pose1,
                  W=128, H=128, fov=60.0, exp_scale=0.98, shadow=1),
        "still", "Mode B UHD S=160 real RL arena capsule + dense robot")

    # 6) UHD S=192 / S=256 synthetic capsules
    syn192 = make_showcase_capsule(P=16, S=192, seed=2031)
    rec("still_mode_b_uhd_s192",
        render_lf(sess, *syn192, robot, cams_ns, identity_poses(1, 12),
                  W=128, H=128, fov=78.0, exp_scale=1.0, shadow=1),
        "still", "Mode B UHD S=192 (strip cache), robot")
    syn256 = make_showcase_capsule(P=16, S=256, seed=2032)
    rec("still_mode_b_uhd_s256",
        render_lf(sess, *syn256, robot, cams_ns, identity_poses(1, 12),
                  W=128, H=128, fov=78.0, exp_scale=1.0, shadow=1),
        "still", "Mode B UHD S=256 (strip cache), robot")

    # 7) Analytic truth scenes
    ppos_c, prgb_c, prad_c = make_constant_capsule(S=128, rgb=(128, 64, 32), depth_cm=320.0)
    rec("analytic_constant_probe_mode_b",
        render_lf(sess, ppos_c, prgb_c, prad_c, None, np.zeros((1, 6), np.float32),
                  None, W=128, H=128, fov=78.0, exp_scale=1.0, shadow=0),
        "still_analytic", "Mode B analytic constant radial sphere probe (RGB 128/64/32, r=3.2m)")
    bg4_rgb, bg4_dep = make_bg(4, 128, 128)
    rec("analytic_mode_a_bg_copy",
        render_gb(sess, None, bg4_rgb, bg4_dep, default_cams(4), None,
                  (np.arange(4, dtype=np.int32) % 4), W=128, H=128,
                  fov=78.0, exp_scale=1.0),
        "still_analytic", "Mode A analytic background copy (4 bg textures)")

    # 8) Video sequences (24 frames each)
    NF = 24
    cams_v = orbit_cams(NF, radius=175.0, z=95.0)
    poses_v = make_varied_poses(NF, 12, seed=11)
    rec("video_mode_b_dynamic_128",
        render_lf(sess, *rng_capsule, dense, cams_v, poses_v,
                  W=128, H=128, fov=78.0, exp_scale=0.98, shadow=1),
        "video", "Mode B dynamic rotating camera + articulated robot, 24x128x128")
    rec("video_mode_a_dynamic_128",
        render_gb(sess, dense, bg128_rgb, bg128_dep, cams_v, poses_v,
                  np.zeros((NF,), np.int32), W=128, H=128, fov=78.0, exp_scale=0.98),
        "video", "Mode A dynamic rotating camera + articulated robot, 24x128x128")
    cams_u = orbit_cams(NF, radius=165.0, z=90.0, target=(0.0, 0.0, 35.0))
    poses_u = make_varied_poses(NF, 12, seed=13)
    rec("video_mode_b_uhd_s160_arena",
        render_lf(sess, are_ppos, are_prgb, are_prad, dense, cams_u, poses_u,
                  W=128, H=128, fov=60.0, exp_scale=0.98, shadow=1),
        "video", "Mode B UHD S=160 real arena capsule rotating, 24x128x128")

    np.savez(args.out_dir / "arrays.npz", **arrays)
    write_json(args.out_dir / "meta.json", meta)
    print(f"[visual] wrote {args.out_dir}/arrays.npz ({len(arrays)} arrays)", flush=True)


if __name__ == "__main__":
    main()
