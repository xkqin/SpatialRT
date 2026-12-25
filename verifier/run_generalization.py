#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generalization / hold-out suite.

Covers randomized fixtures, varied cameras and joint poses, near-limit mesh/probe
counts, odd resolutions, analytic invariants, cross-batch consistency, and a
README-protocol performance comparison to detect overfitting to a single fixture.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import (
    VARIANT,
    variant_metadata,
    DEFAULT_SO,
    REPO_ROOT,
    AscendSession,
    array_sha256,
    constant_probe_expected_depth_m,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_constant_capsule,
    make_dense_robot_mesh,
    make_random_capsule,
    make_robot_mesh,
    make_ring_cams,
    make_synthetic_capsule,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    write_json,
)


def run_lf_case(sess, ppos, prgb, prad, mesh, cams, poses, W, H, fov, exp, shadow):
    N = int(cams.shape[0])
    S_val = int(prgb.shape[2])
    P_val = int(ppos.shape[0])
    V = len(mesh["v_pos"]) if mesh is not None else 0
    T = len(mesh["tris"]) if mesh is not None else 0
    L = int(mesh["L"]) if mesh is not None else 0
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_probes_rgb_for_ascend(prgb) if VARIANT == "current" else np.ascontiguousarray(prgb, dtype=np.uint8))
    d_prad = sess.buf(prad)
    if mesh is not None:
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None
    d_cams = sess.buf(cams)
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)
    lf_render(
        sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
        probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad,
        poses=d_poses, cams=d_cams, out=out, V=V, T=T, L=L, W=W, H=H,
        P=P_val, S=S_val, N_cams=N, fov_deg=fov, exp_scale=exp, shadow_mode=1 if shadow else 0, mode=1,
        cams_per_world=1, pv=pv,
    )
    sess.rt.synchronize()
    arr = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    for b in (d_ppos, d_prgb, d_prad, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, d_cams, out, pv):
        if b is not None:
            b.free()
    return arr


def run_gb_case(sess, mesh, bg_rgb, bg_dep, cams, poses, bg_idx, W, H, fov, exp):
    N = int(cams.shape[0])
    V = len(mesh["v_pos"]) if mesh is not None else 0
    T = len(mesh["tris"]) if mesh is not None else 0
    L = int(mesh["L"]) if mesh is not None else 0
    d_bgr = sess.buf(bg_rgb)
    d_bgd = sess.buf(bg_dep)
    d_cams = sess.buf(cams)
    d_bgi = sess.buf(bg_idx)
    if mesh is not None:
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)
    gb_render(
        sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
        bg_rgb=d_bgr, bg_depth=d_bgd, poses=d_poses, cams=d_cams, bg_indices=d_bgi,
        out=out, N_cams=N, V=V, T=T, L=L, W=W, H=H, fov_deg=fov, exp_scale=exp,
        mode=1, cams_per_world=1, pv=pv,
    )
    sess.rt.synchronize()
    arr = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    for b in (d_bgr, d_bgd, d_cams, d_bgi, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, out, pv):
        if b is not None:
            b.free()
    return arr


def bench_lf(sess, ppos, prgb, prad, mesh, cams, poses, W, H, fov, exp, shadow, reps=3, target_s=0.25):
    N = int(cams.shape[0])
    S_val = int(prgb.shape[2])
    P_val = int(ppos.shape[0])
    V = len(mesh["v_pos"]) if mesh is not None else 0
    T = len(mesh["tris"]) if mesh is not None else 0
    L = int(mesh["L"]) if mesh is not None else 0
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_probes_rgb_for_ascend(prgb) if VARIANT == "current" else np.ascontiguousarray(prgb, dtype=np.uint8))
    d_prad = sess.buf(prad)
    if mesh is not None:
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None
    d_cams = sess.buf(cams)
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)

    def call():
        lf_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad,
            poses=d_poses, cams=d_cams, out=out, V=V, T=T, L=L, W=W, H=H,
            P=P_val, S=S_val, N_cams=N, fov_deg=fov, exp_scale=exp, shadow_mode=1 if shadow else 0, mode=1,
            cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()
    t0 = time.perf_counter()
    call()
    sess.rt.synchronize()
    est = max(time.perf_counter() - t0, 1e-6)
    iters = max(2, min(12, int(target_s / est)))
    fps_runs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            call()
        sess.rt.synchronize()
        dt = time.perf_counter() - t0
        fps_runs.append(N * iters / dt)
    row = {
        "num_envs": N,
        "resolution": f"{W}x{H}",
        "dynamic": mesh is not None,
        "P": int(ppos.shape[0]),
        "V": V, "T": T,
        "fps_median": round(float(np.median(fps_runs)), 1),
        "repeats": reps,
        "timed_iters": iters,
    }
    for b in (d_ppos, d_prgb, d_prad, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, d_cams, out, pv):
        if b is not None:
            b.free()
    return row


def bench_gb(sess, mesh, bg_rgb, bg_dep, cams, poses, bg_idx, W, H, fov=78.0, exp=0.98, reps=3, target_s=0.25):
    N = int(cams.shape[0])
    V = len(mesh["v_pos"]) if mesh is not None else 0
    T = len(mesh["tris"]) if mesh is not None else 0
    L = int(mesh["L"]) if mesh is not None else 0
    d_bgr = sess.buf(bg_rgb)
    d_bgd = sess.buf(bg_dep)
    d_cams = sess.buf(cams)
    d_bgi = sess.buf(bg_idx)
    if mesh is not None:
        d_vpos = sess.buf(mesh["v_pos"])
        d_vnrm = sess.buf(mesh["v_nrm"])
        d_vcol = sess.buf(mesh["v_col"])
        d_vlnk = sess.buf(mesh["v_link"])
        d_tris = sess.buf(mesh["tris"])
        d_poses = sess.buf(poses)
    else:
        d_vpos = d_vnrm = d_vcol = d_vlnk = d_tris = d_poses = None
    out = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)

    def call():
        gb_render(
            sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
            bg_rgb=d_bgr, bg_depth=d_bgd, poses=d_poses, cams=d_cams, bg_indices=d_bgi,
            out=out, N_cams=N, V=V, T=T, L=L, W=W, H=H, fov_deg=fov, exp_scale=exp,
            mode=1, cams_per_world=1, pv=pv,
        )

    call()
    sess.rt.synchronize()
    t0 = time.perf_counter()
    call()
    sess.rt.synchronize()
    est = max(time.perf_counter() - t0, 1e-6)
    iters = max(2, min(12, int(target_s / est)))
    fps_runs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            call()
        sess.rt.synchronize()
        dt = time.perf_counter() - t0
        fps_runs.append(N * iters / dt)
    row = {
        "num_envs": N,
        "resolution": f"{W}x{H}",
        "dynamic": mesh is not None,
        "V": V, "T": T,
        "fps_median": round(float(np.median(fps_runs)), 1),
    }
    for b in (d_bgr, d_bgd, d_cams, d_bgi, d_vpos, d_vnrm, d_vcol, d_vlnk, d_tris, d_poses, out, pv):
        if b is not None:
            b.free()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "generalization.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    tests = {}

    def record(name, ok, **info):
        info["pass"] = bool(ok)
        tests[name] = info
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info)[:600]}", flush=True)

    # ---------- A. Analytic generalization ----------
    cp_rows = []
    for seed in (11, 23, 37, 53, 71):
        rng = np.random.default_rng(seed)
        rgb = tuple(int(x) for x in rng.integers(0, 256, size=3))
        depth_cm = float(rng.uniform(200.0, 500.0))
        fov = float(rng.choice([55.0, 78.0, 95.0]))
        pitch = float(rng.uniform(-25.0, 25.0))
        yaw = float(rng.uniform(-180.0, 180.0))
        roll = float(rng.uniform(-180.0, 180.0))
        H = W = 96
        ppos, prgb, prad = make_constant_capsule(S=128, rgb=rgb, depth_cm=depth_cm)
        sensor = sess.Sensor(
            rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
            mesh=None, width=W, height=H, fov_deg=fov, exposure_scale=1.0, contact_shadow=False,
        )
        out = sensor.render(np.array([[0.0, 0.0, 0.0, pitch, yaw, roll]], dtype=np.float32))
        exp_rgb = np.asarray(rgb, dtype=np.float32) / 255.0
        rgb_err = float(np.max(np.abs(out[0, ..., :3].astype(np.float32) - exp_rgb)))
        exp_depth = constant_probe_expected_depth_m(H, W, fov_deg=fov, radial_depth_m=depth_cm / 100.0)
        dep_err = float(np.max(np.abs(out[0, ..., 3].astype(np.float32) - exp_depth)))
        ok = np.isfinite(out).all() and rgb_err <= 0.02 and dep_err <= 0.03
        cp_rows.append({"seed": seed, "P": 1, "fov": fov, "rgb_err": round(rgb_err, 6),
                        "depth_err_m": round(dep_err, 6), "pass": bool(ok)})
    record("analytic_constant_probe_random", all(r["pass"] for r in cp_rows), cases=cp_rows)

    bg_rows = []
    for (H, W, seed, n_bg, n_cams) in [(80, 80, 1, 2, 4), (98, 130, 2, 1, 3),
                                        (64, 100, 3, 3, 2), (33, 47, 4, 4, 3), (128, 128, 5, 2, 1)]:
        rng = np.random.default_rng(1000 + seed)
        bg_rgb = rng.integers(0, 256, size=(n_bg, H, W, 3), dtype=np.uint8)
        bg_dep = rng.uniform(50.0, 800.0, size=(n_bg, H, W)).astype(np.float32)
        bg_idx = rng.integers(0, n_bg, size=(n_cams,), dtype=np.int32)
        cams = make_ring_cams(n_cams, radius=180.0, seed=seed)
        out = run_gb_case(sess, None, bg_rgb, bg_dep, cams, None, bg_idx, W, H, 78.0, 1.0)
        got_u8 = np.clip(out[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgb_err = int(np.max(np.abs(got_u8.astype(np.int32) - bg_rgb[bg_idx].astype(np.int32))))
        dep_err = float(np.max(np.abs(out[..., 3].astype(np.float32) - bg_dep[bg_idx] / 100.0)))
        ok = np.isfinite(out).all() and rgb_err <= 2 and dep_err <= 0.01
        bg_rows.append({"H": H, "W": W, "n_bg": n_bg, "rgb_err_u8": rgb_err,
                        "depth_err_m": round(dep_err, 6), "pass": bool(ok)})
    record("analytic_mode_a_bg_copy_random", all(r["pass"] for r in bg_rows), cases=bg_rows)

    # ---------- B. Randomized hold-out stress matrix ----------
    stress_rows = []
    # Deterministic coverage: P in {1,16,42}, resolutions incl. non-square odd,
    # fov in {60,78,90}, shadow on/off, box/dense mesh.
    stress_cfgs = [
        (101, 1, 128, 128, 90.0, True, "dense"),
        (202, 16, 80, 80, 60.0, True, "box"),
        (303, 42, 128, 128, 78.0, False, "dense"),
        (404, 42, 98, 130, 78.0, True, "box"),
    ]
    for seed, P, H, W, fov, shadow, mesh_kind in stress_cfgs:
        rng = np.random.default_rng(seed)
        ppos, prgb, prad = make_random_capsule(P=P, S=128, seed=seed)
        mesh = make_dense_robot_mesh() if mesh_kind == "dense" else make_robot_mesh()
        L = int(mesh["L"])
        N = 8
        cams = make_ring_cams(N, radius=180.0, seed=seed)
        poses = make_varied_poses(N, L=L, seed=seed)

        o_b_static = run_lf_case(sess, ppos, prgb, prad, None, cams, None, W, H, fov, 1.0, False)
        o_b_static2 = run_lf_case(sess, ppos, prgb, prad, None, cams, None, W, H, fov, 1.0, False)
        o_b_static_single = run_lf_case(sess, ppos, prgb, prad, None, cams[3:4], None, W, H, fov, 1.0, False)
        b_static_ok = (
            np.isfinite(o_b_static).all()
            and array_sha256(o_b_static) == array_sha256(o_b_static2)
            and array_sha256(o_b_static[3:4]) == array_sha256(o_b_static_single)
        )

        o_b_dyn = run_lf_case(sess, ppos, prgb, prad, mesh, cams, poses, W, H, fov, 1.0, shadow)
        o_b_dyn2 = run_lf_case(sess, ppos, prgb, prad, mesh, cams, poses, W, H, fov, 1.0, shadow)
        o_b_dyn_single = run_lf_case(sess, ppos, prgb, prad, mesh, cams[2:3], poses[2:3], W, H, fov, 1.0, shadow)
        changed = float(np.mean(np.abs(o_b_dyn.astype(np.float32) - o_b_static.astype(np.float32)) > 1e-3))
        b_dyn_ok = (
            np.isfinite(o_b_dyn).all()
            and array_sha256(o_b_dyn) == array_sha256(o_b_dyn2)
            and array_sha256(o_b_dyn[2:3]) == array_sha256(o_b_dyn_single)
            and changed > 1e-4
        )

        bg_rgb, bg_dep = make_bg(4, H, W)
        bg_idx = rng.integers(0, 4, size=(N,), dtype=np.int32)
        o_a_dyn = run_gb_case(sess, mesh, bg_rgb, bg_dep, cams, poses, bg_idx, W, H, fov, 1.0)
        o_a_dyn2 = run_gb_case(sess, mesh, bg_rgb, bg_dep, cams, poses, bg_idx, W, H, fov, 1.0)
        o_a_dyn_single = run_gb_case(sess, mesh, bg_rgb, bg_dep, cams[4:5], poses[4:5], bg_idx[4:5], W, H, fov, 1.0)
        a_dyn_ok = (
            np.isfinite(o_a_dyn).all()
            and array_sha256(o_a_dyn) == array_sha256(o_a_dyn2)
            and array_sha256(o_a_dyn[4:5]) == array_sha256(o_a_dyn_single)
        )

        row = {
            "seed": seed, "P": P, "res": f"{W}x{H}", "fov": fov, "shadow": shadow,
            "mesh": mesh_kind, "V": len(mesh["v_pos"]), "T": len(mesh["tris"]),
            "mode_b_static_pass": bool(b_static_ok),
            "mode_b_dynamic_pass": bool(b_dyn_ok),
            "mode_b_changed_fraction": round(changed, 5),
            "mode_a_dynamic_pass": bool(a_dyn_ok),
            "pass": bool(b_static_ok and b_dyn_ok and a_dyn_ok),
        }
        stress_rows.append(row)
        print(f"  stress seed={seed} P={P} res={W}x{H} fov={fov} mesh={row['mesh']} "
              f"Bstat={b_static_ok} Bdyn={b_dyn_ok} Adyn={a_dyn_ok}", flush=True)
    record("randomized_holdout_stress", all(r["pass"] for r in stress_rows), cases=stress_rows)

    # ---------- C. Overfitting / README-protocol performance comparison ----------
    # Targeted fixture (old perf defaults) vs varied cameras/poses vs README-like heavy fixture.
    p16_pos, p16_rgb, p16_rad = make_synthetic_capsule(P=16, S=128)
    light = make_robot_mesh(12)
    p42_pos, p42_rgb, p42_rad = make_random_capsule(P=42, S=128, seed=2026)
    dense = make_dense_robot_mesh()
    N = 1024
    cams_rep = np.tile(default_cams(1), (N, 1))
    poses_rep = np.tile(identity_poses(1, 12), (N, 1, 1))
    cams_var = np.tile(make_ring_cams(8, seed=7), (N // 8 + 1, 1))[:N]
    poses_var = np.tile(make_varied_poses(8, 12, seed=7), (N // 8 + 1, 1, 1))[:N]
    cams_ring64 = np.tile(make_ring_cams(64, seed=9), (N // 64 + 1, 1))[:N]
    poses_ring16 = np.tile(make_varied_poses(16, 12, seed=9), (N // 16 + 1, 1, 1))[:N]

    perf_rows = []
    perf_rows.append(("B_dyn_128_targeted", bench_lf(
        sess, p16_pos, p16_rgb, p16_rad, light, cams_rep, poses_rep, 128, 128, 78.0, 1.0, True)))
    perf_rows.append(("B_dyn_128_varied_light", bench_lf(
        sess, p16_pos, p16_rgb, p16_rad, light, cams_var, poses_var, 128, 128, 78.0, 1.0, True)))
    perf_rows.append(("B_dyn_128_readme_like", bench_lf(
        sess, p42_pos, p42_rgb, p42_rad, dense, cams_ring64, poses_ring16, 128, 128, 78.0, 0.98, True)))
    perf_rows.append(("B_static_80_targeted", bench_lf(
        sess, p16_pos, p16_rgb, p16_rad, None, cams_rep, None, 80, 80, 78.0, 1.0, False)))
    perf_rows.append(("B_static_80_readme_like", bench_lf(
        sess, p42_pos, p42_rgb, p42_rad, None, cams_ring64, None, 80, 80, 78.0, 0.98, False)))

    bg8_rgb, bg8_dep = make_bg(8, 128, 128)
    bg_idx_a = np.tile(np.arange(8, dtype=np.int32), N // 8 + 1)[:N]
    perf_rows.append(("A_dyn_128_targeted", bench_gb(
        sess, light, bg8_rgb, bg8_dep, cams_rep, poses_rep, bg_idx_a, 128, 128, 78.0, 1.0)))
    perf_rows.append(("A_dyn_128_readme_like", bench_gb(
        sess, dense, bg8_rgb, bg8_dep, cams_ring64, poses_ring16, bg_idx_a, 128, 128, 78.0, 0.98)))

    perf_map = dict(perf_rows)
    perf_rows_out = [dict(name=k, **v) for k, v in perf_rows]
    record(
        "perf_varied_vs_targeted",
        True,
        targeted=[r for r in perf_rows_out if "targeted" in r["name"]],
        varied=[r for r in perf_rows_out if "readme_like" in r["name"] or "varied" in r["name"]],
    )

    # Compare README-like configs to the 910B2 strict receipt where mode/res/N match.
    receipt_path = REPO_ROOT / "ascend_npu" / "results" / "h2h_ascend910b2_receipt.json"
    readme_cmp = []
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        rows = rec.get("tier1_kernel_only", [])

        def find_row(mode_prefix, res, n_envs, dyn):
            for r in rows:
                if not str(r.get("mode", "")).startswith(mode_prefix):
                    continue
                if r.get("resolution") != res or int(r.get("num_envs", -1)) != int(n_envs):
                    continue
                has_dyn = int(r.get("V", 0)) > 0 and int(r.get("T", 0)) > 0
                if has_dyn == bool(dyn):
                    return r
            return None

        ours = {
            ("Mode B", "80x80", 1024, False): perf_map["B_static_80_readme_like"],
            ("Mode B", "128x128", 1024, True): perf_map["B_dyn_128_readme_like"],
            ("Mode A", "128x128", 1024, True): perf_map["A_dyn_128_readme_like"],
        }
        for key, our in ours.items():
            mode, res, n, dyn = key
            # our bench already uses N=1024 and those resolutions; map only matching rows
            rr = find_row(mode, res, n, dyn)
            if rr is None:
                continue
            readme_cmp.append({
                "mode": mode, "resolution": res, "num_envs": n, "dynamic": dyn,
                "ascend910b2_receipt_fps_wall": rr.get("fps_wall"),
                "a3_single_card_readme_like_fps_median": our["fps_median"],
                "ratio_a3_over_910b2": round(our["fps_median"] / max(float(rr.get("fps_wall", 0)), 1e-9), 3),
                "note": "A3 single die, synthetic P=42/V=276/T=504/varied cams+poses; receipt is 910B2 P=42/V=294/T=524 real UE5 ring",
            })
    record("readme_protocol_comparison", True, rows=readme_cmp,
           perf_rows=perf_rows_out)

    summary = {
        "metadata": variant_metadata(),
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "tests": tests,
        "all_pass": all(v["pass"] for v in tests.values()),
    }
    write_json(args.out, summary)
    print(f"\nGeneralization all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
