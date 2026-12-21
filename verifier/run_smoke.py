#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke/functional checks for the SpatialRT Ascend backend on a single card."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import (
    VARIANT,
    DEFAULT_SO,
    AscendSession,
    array_sha256,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_constant_capsule,
    constant_probe_expected_depth_m,
    make_robot_mesh,
    make_synthetic_capsule,
    variant_metadata,
    write_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "smoke.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--n-cams", type=int, default=4)
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    N = int(args.n_cams)
    H = W = int(args.res)
    tests = {}

    def record(name: str, ok: bool, **info) -> None:
        info["pass"] = bool(ok)
        tests[name] = info
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")

    # 1) Constant probe analytic test (Mode B static, probe == camera at origin)
    ppos, prgb, prad = make_constant_capsule(S=128, rgb=(128, 64, 32), depth_cm=320.0)
    sensor_c = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
        mesh=None, width=H, height=W, fov_deg=78.0, exposure_scale=1.0, contact_shadow=False,
    )
    cams0 = np.zeros((1, 6), dtype=np.float32)
    out_c = sensor_c.render(cams0)
    exp_rgb = np.asarray([128, 64, 32], dtype=np.float32) / 255.0
    got_rgb = out_c[0, ..., :3].astype(np.float32)
    rgb_err = float(np.max(np.abs(got_rgb - exp_rgb[None, None, :])))
    exp_depth = constant_probe_expected_depth_m(H, W, fov_deg=78.0, radial_depth_m=3.20)
    depth_err = float(np.max(np.abs(out_c[0, ..., 3].astype(np.float32) - exp_depth)))
    record(
        "constant_probe_mode_b",
        np.isfinite(out_c).all() and rgb_err <= 0.001 and depth_err <= 0.002,
        shape=list(out_c.shape), rgb_max_abs_err=round(rgb_err, 5),
        depth_max_abs_err_m=round(depth_err, 5),
        depth_min_m=float(out_c[..., 3].min()), depth_max_m=float(out_c[..., 3].max()),
        sha256=array_sha256(out_c),
    )

    # 1b) Small/odd cube face resolutions (padded two-plane RGB + aligned depth DMA)
    # Current-only: the frozen baseline has the unaligned depth-DMA defect and must stay untouched.
    if VARIANT == "current":
        small_info = {}
        small_ok = True
        for S_small in (1, 3, 127):
            ppos_s, prgb_s, prad_s = make_constant_capsule(S=S_small, rgb=(128, 64, 32), depth_cm=320.0)
            sensor_s = sess.Sensor(
                rt=sess.rt, probes_pos_cm=ppos_s, probes_rgb_u8=prgb_s, probes_rad_cm=prad_s,
                mesh=None, width=H, height=W, fov_deg=78.0, exposure_scale=1.0, contact_shadow=False,
            )
            out_s = sensor_s.render(cams0)
            got_rgb_s = out_s[0, ..., :3].astype(np.float32)
            rgb_err_s = float(np.max(np.abs(got_rgb_s - exp_rgb[None, None, :])))
            depth_err_s = float(np.max(np.abs(out_s[0, ..., 3].astype(np.float32) - exp_depth)))
            ok_s = bool(np.isfinite(out_s).all() and rgb_err_s <= 0.001 and depth_err_s <= 0.002)
            small_info[f"S{S_small}"] = {"rgb_max_abs_err": round(rgb_err_s, 5),
                                         "depth_max_abs_err_m": round(depth_err_s, 5), "pass": ok_s}
            small_ok = small_ok and ok_s
        record("small_odd_S_constant_probe", small_ok, **small_info)

        # Per-face unique RGB + per-face unique radial depth: exercises face indexing,
        # RG/GB plane decoding, padded face strides and unaligned face-0/1 GM offsets.
        cam_face_dirs = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 180.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 90.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, -90.0, 0.0),
            (0.0, 0.0, 0.0, 90.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, -90.0, 0.0, 0.0),
        ]
        face_rgb = [(20 + 30 * f, 70 + 25 * f, 230 - 25 * f) for f in range(6)]
        face_depth_cm = [260.0 + 13.0 * f for f in range(6)]
        face_info = {}
        face_ok = True
        for S_face in (1, 3, 127, 132):
            prgb_f = np.zeros((1, 6, S_face, S_face, 3), dtype=np.uint8)
            prad_f = np.zeros((1, 6, S_face, S_face), dtype=np.float32)
            for f in range(6):
                prgb_f[0, f, ...] = np.asarray(face_rgb[f], dtype=np.uint8)
                prad_f[0, f, ...] = face_depth_cm[f]
            sensor_f = sess.Sensor(
                rt=sess.rt, probes_pos_cm=np.zeros((1, 3), dtype=np.float32),
                probes_rgb_u8=prgb_f, probes_rad_cm=prad_f, mesh=None,
                width=W, height=H, fov_deg=20.0, exposure_scale=1.0, contact_shadow=False,
            )
            out_f = sensor_f.render(np.asarray(cam_face_dirs, dtype=np.float32))
            ok_sf = True
            for f in range(6):
                exp_rgb_f = np.asarray(face_rgb[f], dtype=np.float32) / 255.0
                rgb_err_f = float(np.max(np.abs(out_f[f, ..., :3].astype(np.float32)
                                               - exp_rgb_f[None, None, :])))
                exp_dep_f = constant_probe_expected_depth_m(
                    H, W, fov_deg=20.0, radial_depth_m=face_depth_cm[f] / 100.0)
                dep_err_f = float(np.max(np.abs(out_f[f, ..., 3].astype(np.float32) - exp_dep_f)))
                ok_sf = ok_sf and np.isfinite(out_f[f]).all() and rgb_err_f <= 0.003 and dep_err_f <= 0.003
            face_info[f"S{S_face}"] = {"pass": bool(ok_sf)}
            face_ok = face_ok and ok_sf
        record("face_unique_small_odd_S_probe", face_ok, **face_info)

    # 2) Mode B synthetic static
    ppos_s, prgb_s, prad_s = make_synthetic_capsule(P=16, S=128)
    cams = default_cams(N)
    sensor_static = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos_s, probes_rgb_u8=prgb_s, probes_rad_cm=prad_s,
        mesh=None, width=H, height=W, fov_deg=78.0, exposure_scale=1.0, contact_shadow=False,
    )
    out_static = sensor_static.render(cams)
    record(
        "mode_b_static_synthetic",
        np.isfinite(out_static).all() and out_static.shape == (N, H, W, 4),
        shape=list(out_static.shape), dtype=str(out_static.dtype),
        depth_min_m=float(out_static[..., 3].min()), depth_max_m=float(out_static[..., 3].max()),
        rgb_min=float(out_static[..., :3].min()), rgb_max=float(out_static[..., :3].max()),
        sha256=array_sha256(out_static),
    )

    # 3) Mode B synthetic dynamic robot + shadow
    mesh = make_robot_mesh(L=12)
    poses = identity_poses(N, 12)
    sensor_dyn = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos_s, probes_rgb_u8=prgb_s, probes_rad_cm=prad_s,
        mesh=mesh, width=H, height=W, fov_deg=78.0, exposure_scale=1.0, contact_shadow=True,
    )
    out_dyn = sensor_dyn.render(cams, poses=poses)
    changed = float(np.mean(np.abs(out_dyn.astype(np.float32) - out_static.astype(np.float32)) > 1e-3))
    record(
        "mode_b_dynamic_robot_shadow",
        np.isfinite(out_dyn).all() and out_dyn.shape == (N, H, W, 4) and changed > 1e-4,
        shape=list(out_dyn.shape), changed_pixel_fraction=round(changed, 5),
        depth_min_m=float(out_dyn[..., 3].min()), depth_max_m=float(out_dyn[..., 3].max()),
        sha256=array_sha256(out_dyn),
    )

    # 4) Mode A static background copy (V=T=L=0)
    N_bg = 2
    bg_rgb, bg_dep = make_bg(N_bg, H, W)
    d_bg_rgb = sess.buf(bg_rgb)
    d_bg_dep = sess.buf(bg_dep)
    d_cams = sess.buf(cams)
    bg_idx = np.arange(N, dtype=np.int32) % N_bg
    d_bgidx = sess.buf(bg_idx)
    d_out = sess.empty((N, H, W, 4), np.float16)
    gb_render(
        sess, bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=None, cams=d_cams, bg_indices=d_bgidx,
        out=d_out, N_cams=N, V=0, T=0, L=0, W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1,
    )
    sess.rt.synchronize()
    out_gb = d_out.to_numpy(shape=(N, H, W, 4), dtype=np.float16)
    ref_rgb = bg_rgb[bg_idx]
    ref_dep = bg_dep[bg_idx]
    got_rgb_u8 = np.clip(out_gb[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb_err_u8 = int(np.max(np.abs(got_rgb_u8.astype(np.int32) - ref_rgb.astype(np.int32))))
    dep_err = float(np.max(np.abs(out_gb[..., 3].astype(np.float32) - ref_dep / 100.0)))
    record(
        "mode_a_static_bg_copy",
        np.isfinite(out_gb).all() and rgb_err_u8 <= 2 and dep_err <= 0.01,
        shape=list(out_gb.shape), rgb_max_abs_err_u8=rgb_err_u8,
        depth_max_abs_err_m=round(dep_err, 6), sha256=array_sha256(out_gb),
    )

    # 5) Mode A Non-16-multiple resolution fallback copy (W=130, H=98)
    Wn, Hn = 130, 98
    bg_rgb_n, bg_dep_n = make_bg(1, Hn, Wn)
    d_bg_rgb_n = sess.buf(bg_rgb_n)
    d_bg_dep_n = sess.buf(bg_dep_n)
    cams_n = np.zeros((1, 6), dtype=np.float32)
    cams_n[:, 0] = -140.0
    cams_n[:, 2] = 95.0
    d_cams_n = sess.buf(cams_n)
    d_bgidx_n = sess.buf(np.zeros((1,), dtype=np.int32))
    d_out_n = sess.empty((1, Hn, Wn, 4), np.float16)
    gb_render(
        sess, bg_rgb=d_bg_rgb_n, bg_depth=d_bg_dep_n, poses=None, cams=d_cams_n, bg_indices=d_bgidx_n,
        out=d_out_n, N_cams=1, W=Wn, H=Hn, fov_deg=78.0, exp_scale=1.0, mode=1,
    )
    sess.rt.synchronize()
    out_n = d_out_n.to_numpy(shape=(1, Hn, Wn, 4), dtype=np.float16)
    got_n = np.clip(out_n[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb_err_n = int(np.max(np.abs(got_n.astype(np.int32) - bg_rgb_n.astype(np.int32))))
    dep_err_n = float(np.max(np.abs(out_n[..., 3].astype(np.float32) - bg_dep_n / 100.0)))
    record(
        "mode_a_odd_resolution_copy",
        np.isfinite(out_n).all() and rgb_err_n <= 2 and dep_err_n <= 0.01,
        shape=list(out_n.shape), rgb_max_abs_err_u8=rgb_err_n,
        depth_max_abs_err_m=round(dep_err_n, 6),
    )

    # 6) Mode A dynamic robot + shadow
    d_vpos = sess.buf(mesh["v_pos"])
    d_vnrm = sess.buf(mesh["v_nrm"])
    d_vcol = sess.buf(mesh["v_col"])
    d_vlnk = sess.buf(mesh["v_link"])
    d_tris = sess.buf(mesh["tris"])
    d_poses = sess.buf(poses)
    d_out_d = sess.empty((N, H, W, 4), np.float16)
    gb_render(
        sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
        bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses, cams=d_cams, bg_indices=d_bgidx,
        out=d_out_d, N_cams=N, V=len(mesh["v_pos"]), T=len(mesh["tris"]), L=12,
        W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1,
    )
    sess.rt.synchronize()
    out_gb_d = d_out_d.to_numpy(shape=(N, H, W, 4), dtype=np.float16)
    changed_gb = float(np.mean(np.abs(out_gb_d.astype(np.float32) - out_gb.astype(np.float32)) > 1e-3))
    record(
        "mode_a_dynamic_robot_shadow",
        np.isfinite(out_gb_d).all() and changed_gb > 1e-4,
        shape=list(out_gb_d.shape), changed_pixel_fraction=round(changed_gb, 5),
        sha256=array_sha256(out_gb_d),
    )

    # 7) Memory stability (repeat a cached static render, no leaks expected)
    free_before = sess.rt.mem_info()[0]
    for _ in range(50):
        _ = sensor_static.render(cams)
    free_after = sess.rt.mem_info()[0]
    delta_mb = (free_before - free_after) / (1024.0 * 1024.0)
    record(
        "memory_stability_50x",
        delta_mb < 32.0,
        free_before_mb=round(free_before / 1024 / 1024, 2),
        free_after_mb=round(free_after / 1024 / 1024, 2),
        free_delta_mb=round(delta_mb, 2),
    )

    summary = {
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "so_path": str(args.so),
        "n_cams": N,
        "resolution": f"{W}x{H}",
        "metadata": variant_metadata(),
        "tests": tests,
        "all_pass": all(v["pass"] for v in tests.values()),
    }
    write_json(args.out, summary)
    print(f"\nSmoke all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
