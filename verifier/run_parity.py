#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy / determinism / batch-invariance / optional CUDA-golden parity checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    AscendSession,
    array_sha256,
    compute_rgbd_f16_metrics,
    default_cams,
    gb_render,
    identity_poses,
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
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "parity.json")
    ap.add_argument("--golden", type=Path, default=None,
                    help="Optional CUDA golden NPZ with keys mode_b_static_f16, mode_b_dynamic_f16, mode_a_static_f16, mode_a_dynamic_f16")
    ap.add_argument("--thresholds", type=Path, default=Path(__file__).resolve().parent / "thresholds.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()

    thr = json.loads(args.thresholds.read_text(encoding="utf-8"))
    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    H = W = int(args.res)
    tests = {}

    def record(name: str, ok: bool, **info) -> None:
        info["pass"] = bool(ok)
        tests[name] = info
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")

    # Shared fixture
    ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
    mesh = make_robot_mesh(L=12)
    cams4 = default_cams(4)
    poses4 = identity_poses(4, 12)
    bg_rgb, bg_dep = make_bg(2, H, W)

    sensor_static = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
        mesh=None, width=W, height=H, fov_deg=78.0, exposure_scale=1.0, contact_shadow=False,
    )
    sensor_dyn = sess.Sensor(
        rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
        mesh=mesh, width=W, height=H, fov_deg=78.0, exposure_scale=1.0, contact_shadow=True,
    )
    out_b_static = sensor_static.render(cams4)
    out_b_dyn = sensor_dyn.render(cams4, poses=poses4)

    # --- Mode A device buffers ---
    d_bg_rgb = sess.buf(bg_rgb)
    d_bg_dep = sess.buf(bg_dep)
    d_cams4 = sess.buf(cams4)
    bg_idx = np.arange(4, dtype=np.int32) % 2
    d_bgidx = sess.buf(bg_idx)
    mesh_bufs = {
        "v_pos": sess.buf(mesh["v_pos"]),
        "v_nrm": sess.buf(mesh["v_nrm"]),
        "v_col": sess.buf(mesh["v_col"]),
        "v_link": sess.buf(mesh["v_link"]),
        "tris": sess.buf(mesh["tris"]),
    }
    d_poses4 = sess.buf(poses4)
    out_a_static_buf = sess.empty((4, H, W, 4), np.float16)
    out_a_dyn_buf = sess.empty((4, H, W, 4), np.float16)

    def run_mode_a(dynamic: bool, out_buf) -> np.ndarray:
        if dynamic:
            gb_render(
                sess, v_pos=mesh_bufs["v_pos"], v_nrm=mesh_bufs["v_nrm"], v_col=mesh_bufs["v_col"],
                v_link=mesh_bufs["v_link"], tris=mesh_bufs["tris"],
                bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses4, cams=d_cams4, bg_indices=d_bgidx,
                out=out_buf, N_cams=4, V=len(mesh["v_pos"]), T=len(mesh["tris"]), L=12,
                W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1,
            )
        else:
            gb_render(
                sess, bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=None, cams=d_cams4, bg_indices=d_bgidx,
                out=out_buf, N_cams=4, V=0, T=0, L=0, W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1,
            )
        sess.rt.synchronize()
        return out_buf.to_numpy(shape=(4, H, W, 4), dtype=np.float16).copy()

    out_a_static = run_mode_a(False, out_a_static_buf)
    out_a_dyn = run_mode_a(True, out_a_dyn_buf)

    # 1) Analytic: constant probe
    cppos, cprgb, cprad = make_constant_capsule(S=128, rgb=(128, 64, 32), depth_cm=320.0)
    sensor_c = sess.Sensor(
        rt=sess.rt, probes_pos_cm=cppos, probes_rgb_u8=cprgb, probes_rad_cm=cprad,
        mesh=None, width=W, height=H, fov_deg=78.0, exposure_scale=1.0, contact_shadow=False,
    )
    out_c = sensor_c.render(np.zeros((1, 6), dtype=np.float32))
    exp_rgb = np.asarray([128, 64, 32], dtype=np.float32) / 255.0
    rgb_err = float(np.max(np.abs(out_c[0, ..., :3].astype(np.float32) - exp_rgb)))
    exp_depth = constant_probe_expected_depth_m(H, W, fov_deg=78.0, radial_depth_m=3.2)
    dep_err = float(np.max(np.abs(out_c[0, ..., 3].astype(np.float32) - exp_depth)))
    a_thr = thr["analytic"]["constant_probe"]
    record(
        "analytic_constant_probe",
        rgb_err <= a_thr["rgb_abs_err_max"] and dep_err <= a_thr["depth_abs_err_m_max"],
        rgb_max_abs_err=round(rgb_err, 6), depth_max_abs_err_m=round(dep_err, 6),
    )

    # 2) Analytic: Mode A static bg copy
    ref_rgb = bg_rgb[bg_idx]
    ref_dep = bg_dep[bg_idx]
    got_u8 = np.clip(out_a_static[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb_err_u8 = int(np.max(np.abs(got_u8.astype(np.int32) - ref_rgb.astype(np.int32))))
    dep_err_m = float(np.max(np.abs(out_a_static[..., 3].astype(np.float32) - ref_dep / 100.0)))
    a_thr2 = thr["analytic"]["mode_a_bg_copy"]
    record(
        "analytic_mode_a_bg_copy",
        rgb_err_u8 <= a_thr2["rgb_max_abs_u8"] and dep_err_m <= a_thr2["depth_abs_err_m_max"],
        rgb_max_abs_err_u8=rgb_err_u8, depth_max_abs_err_m=round(dep_err_m, 6),
    )

    # 3) Determinism (3x identical) for Mode B dynamic and Mode A dynamic
    reps = int(thr["determinism"]["repeat"])
    b_hashes = []
    for _ in range(reps):
        b_hashes.append(array_sha256(sensor_dyn.render(cams4, poses=poses4)))
    record(
        "determinism_mode_b_dynamic",
        len(set(b_hashes)) == 1,
        repeats=reps, unique_hashes=len(set(b_hashes)), sha256=b_hashes[0],
    )
    a_hashes = [array_sha256(run_mode_a(True, out_a_dyn_buf)) for _ in range(reps)]
    record(
        "determinism_mode_a_dynamic",
        len(set(a_hashes)) == 1,
        repeats=reps, unique_hashes=len(set(a_hashes)), sha256=a_hashes[0],
    )

    # 4) Batch invariance (same camera replicated N=1,8,64)
    bi_thr = thr["batch_invariance"]
    cam0 = default_cams(1)
    pose0 = identity_poses(1, 12)
    bi_results = {}
    bi_ok = True
    for n in bi_thr["repeats"]:
        n = int(n)
        cams_n = np.tile(cam0, (n, 1))
        poses_n = np.tile(pose0, (n, 1, 1))
        s_n = sess.Sensor(
            rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
            mesh=mesh, width=W, height=H, fov_deg=78.0, exposure_scale=1.0, contact_shadow=True,
        )
        o_n = s_n.render(cams_n, poses=poses_n)
        ref0 = o_n[0:1].astype(np.float32)
        max_diff = float(np.max(np.abs(o_n.astype(np.float32) - ref0)))
        ok_n = max_diff <= float(bi_thr["max_abs_diff"])
        bi_ok = bi_ok and ok_n
        bi_results[str(n)] = {
            "max_abs_diff": round(max_diff, 6),
            "sha256_row0": array_sha256(o_n[0]),
            "pass": bool(ok_n),
        }
    record("batch_invariance_mode_b_dynamic", bi_ok, results=bi_results)

    # 5) Optional CUDA golden parity
    golden_report = {"provided": False}
    golden_ok = True
    if args.golden is not None and args.golden.exists():
        g = np.load(args.golden, allow_pickle=False)
        cases = {
            "mode_b_static_f16": out_b_static,
            "mode_b_dynamic_f16": out_b_dyn,
            "mode_a_static_f16": out_a_static,
            "mode_a_dynamic_f16": out_a_dyn,
        }
        case_reports = {}
        for key, got in cases.items():
            if key not in g.files:
                case_reports[key] = {"skipped": "key not in golden"}
                continue
            m = compute_rgbd_f16_metrics(g[key], got)
            t = thr["golden"].get(key, {})
            ok = (
                m["psnr_db"] >= float(t.get("psnr_db_min", -1e9))
                and m["within_1_u8_pct"] >= float(t.get("within_1_u8_pct_min", -1e9))
                and m["depth_mae_mm"] <= float(t.get("depth_mae_mm_max", 1e9))
                and m["exact_fp16_bit_match_pct"] >= float(t.get("exact_fp16_bit_match_pct_min", -1e9))
            )
            case_reports[key] = {"metrics": m, "thresholds": t, "pass": bool(ok)}
            golden_ok = golden_ok and ok
        golden_report = {"provided": True, "path": str(args.golden), "cases": case_reports}
    record("golden_cuda_parity", golden_ok, **golden_report)

    summary = {
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "resolution": f"{W}x{H}",
        "metadata": variant_metadata(),
        "golden_skipped_by_agreement": args.golden is None,
        "tests": tests,
        "all_pass": all(v["pass"] for v in tests.values()),
        "output_hashes": {
            "mode_b_static_f16": array_sha256(out_b_static),
            "mode_b_dynamic_f16": array_sha256(out_b_dyn),
            "mode_a_static_f16": array_sha256(out_a_static),
            "mode_a_dynamic_f16": array_sha256(out_a_dyn),
        },
    }
    write_json(args.out, summary)
    print(f"\nParity all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
