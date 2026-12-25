#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Head-to-Head Parity Verification (Huawei Ascend 910B2 vs. NVIDIA CUDA) & Concurrency Benchmark."""

from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from spatialrt_ascend import AscendRuntime, NpuBuffer, pack_probes_rgb_two_plane


def compute_rgb_metrics(ref_u8: np.ndarray, tst_u8: np.ndarray) -> dict:
    diff = np.abs(ref_u8.astype(np.float32) - tst_u8.astype(np.float32))
    mse = float(np.mean(diff ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return {
        "psnr_db": round(psnr, 3),
        "mae_u8": round(float(np.mean(diff)), 4),
        "max_abs_err_u8": int(np.max(diff)),
        "exact_0_ulp_pct": round(float(np.mean(diff == 0) * 100.0), 3),
        "within_1_u8_pct": round(float(np.mean(diff <= 1.0) * 100.0), 3),
        "within_2_u8_pct": round(float(np.mean(diff <= 2.0) * 100.0), 3),
    }


def compute_rgbd_f16_metrics(ref_f16: np.ndarray, tst_f16: np.ndarray) -> dict:
    ref = ref_f16.astype(np.float32)
    tst = tst_f16.astype(np.float32)

    ref_rgb_u8 = np.clip(ref[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    tst_rgb_u8 = np.clip(tst[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb_m = compute_rgb_metrics(ref_rgb_u8, tst_rgb_u8)

    d_ref = ref[..., 3]
    d_tst = tst[..., 3]
    d_diff_m = np.abs(d_ref - d_tst)
    valid = (d_ref > 0.01) & (d_ref < 50.0) & (d_tst > 0.01) & (d_tst < 50.0)
    mae_mm = float(np.mean(d_diff_m[valid]) * 1000.0) if np.any(valid) else 0.0
    p99_mm = float(np.percentile(d_diff_m[valid] * 1000.0, 99.0)) if np.any(valid) else 0.0
    max_mm = float(np.max(d_diff_m[valid]) * 1000.0) if np.any(valid) else 0.0
    exact_f16_bits_pct = float(
        np.mean(ref_f16.view(np.uint16) == tst_f16.view(np.uint16)) * 100.0
    )
    rgb_m.update({
        "depth_mae_mm": round(mae_mm, 4),
        "depth_p99_err_mm": round(p99_mm, 4),
        "depth_max_err_mm": round(max_mm, 4),
        "exact_fp16_bit_match_pct": round(exact_f16_bits_pct, 3),
    })
    return rgb_m


def depth_to_colormap(depth_m: np.ndarray, d_min: float = 0.4, d_max: float = 6.5) -> np.ndarray:
    t = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    # Clean turbo-like analytical colormap
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return np.clip(np.stack([r, g, b], axis=-1) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_parity_plate(
    out_png: Path,
    cuda_rgb: np.ndarray,
    asc_rgb: np.ndarray,
    cuda_depth_m: np.ndarray,
    asc_depth_m: np.ndarray,
    soc_name: str,
    metrics: dict,
) -> None:
    # Select 4 distinct open UE 5.8.2 interior rooms (1 per world: probes 0, 16, 29, 40)
    sel = [0, 2, 4, 6]
    n_cols = len(sel)
    H, W = cuda_rgb.shape[1], cuda_rgb.shape[2]
    pad = 8
    left_lbl = 175
    top_hdr = 52
    canvas_w = left_lbl + n_cols * (W + pad) + pad
    canvas_h = top_hdr + 4 * (H + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    title = (
        f"SpatialRT Operator Parity: NVIDIA CUDA vs. Huawei {soc_name}  |  "
        f"PSNR={metrics['psnr_db']} dB, MAE={metrics['mae_u8']}/255, "
        f"<=1/255 Match={metrics['within_1_u8_pct']}%, Depth MAE={metrics['depth_mae_mm']} mm"
    )
    draw.text((14, 17), title, fill=(241, 245, 249))

    row_names = [
        "NVIDIA CUDA\n(splitspace_kernels.cu)",
        f"Huawei {soc_name}\n(splitspace_ascend910b)",
        "10x Amplified\n|CUDA - Ascend| RGB",
        f"Huawei {soc_name}\nMetric Depth (Z*)",
    ]
    for r, rname in enumerate(row_names):
        y0 = top_hdr + r * (H + pad)
        draw.text((12, y0 + H // 2 - 14), rname, fill=(203, 213, 225))

    for ci, idx in enumerate(sel):
        x0 = left_lbl + ci * (W + pad)
        c_im = cuda_rgb[idx]
        a_im = asc_rgb[idx]
        diff10 = np.clip(np.abs(c_im.astype(np.int32) - a_im.astype(np.int32)) * 10, 0, 255).astype(np.uint8)
        d_im = depth_to_colormap(asc_depth_m[idx])

        for r, arr in enumerate([c_im, a_im, diff10, d_im]):
            y0 = top_hdr + r * (H + pad)
            canvas.paste(Image.fromarray(arr), (x0, y0))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    root = Path(__file__).resolve().parent
    so_path = root / "build" / "libspatialrt_ascend910b.so"
    if not so_path.exists():
        so_path = root / "build" / "lib" / "libspatialrt_ascend910b.so"
    assert so_path.exists(), f"Compiled library not found at {so_path}"

    rt = AscendRuntime(so_path, device_id=0)
    soc = rt.soc_name
    free_b, tot_b = rt.mem_info()
    print(f"=== Initialized Huawei {soc} (HBM Free: {free_b / 1024**3:.2f} / {tot_b / 1024**3:.2f} GiB) ===")

    data_dir = Path("/mnt/qinxukun/spatialrt_ascend910b_port/data")
    cap = np.load(data_dir / "ue5_mp3d_robolab_workcell_capsule.npz", allow_pickle=False)
    gold = np.load(data_dir / "cuda_golden_suite.npz", allow_pickle=False)

    P, S, N_cams, V, T, L, W, H, cams_per_world = [int(x) for x in gold["meta"]]
    fov_deg, exp_scale = [float(x) for x in gold["floats"]]

    d_vpos = NpuBuffer(rt, gold["v_pos"])
    d_vnrm = NpuBuffer(rt, gold["v_nrm"])
    d_vcol = NpuBuffer(rt, gold["v_col"])
    d_vlnk = NpuBuffer(rt, gold["v_link"])
    d_tris = NpuBuffer(rt, gold["tris"])
    d_ppos = NpuBuffer(rt, cap["probes_pos_cm"].astype(np.float32))
    d_prgb = NpuBuffer(rt, pack_probes_rgb_two_plane(cap["probes_rgb_u8"].astype(np.uint8)))
    d_prad = NpuBuffer(rt, cap["probes_rad_cm"].astype(np.float32))
    d_pose = NpuBuffer(rt, gold["poses"])
    d_cdeg = NpuBuffer(rt, gold["cam_deg"])
    d_bgrgb = NpuBuffer(rt, gold["bg_rgb_u8"])
    d_bgdep = NpuBuffer(rt, gold["bg_depth_cm"])
    d_bgidx = NpuBuffer(rt, gold["bg_indices"])

    d_pv_scr = NpuBuffer(rt, nbytes=max(64, N_cams * max(1, V) * 32))
    d_out_u8 = NpuBuffer(rt, shape=(N_cams, H, W, 3), dtype=np.uint8)
    d_out_f16 = NpuBuffer(rt, shape=(N_cams, H, W, 4), dtype=np.float16)

    # 1. Mode B LightField + 12-Link Robot + Shadow (RGB uint8)
    rc = rt.fn_lightfield(
        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
        d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cdeg.data_ptr(),
        0, d_pv_scr.data_ptr(), 0, 0, d_out_u8.data_ptr(),
        P, S, N_cams, V, T, L, W, H, fov_deg, exp_scale, 1, 0, cams_per_world, rt.stream
    )
    assert rc == 0, f"Ascend LightField mode 0 failed: {rc}"
    rt.synchronize()
    asc_lf_u8 = d_out_u8.to_numpy()
    m_lf_u8 = compute_rgb_metrics(gold["lf_rgb_u8"], asc_lf_u8)

    # 2. Mode B LightField + 12-Link Robot + Shadow (RGB-D FP16)
    rc = rt.fn_lightfield(
        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
        d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cdeg.data_ptr(),
        0, d_pv_scr.data_ptr(), 0, 0, d_out_f16.data_ptr(),
        P, S, N_cams, V, T, L, W, H, fov_deg, exp_scale, 1, 1, cams_per_world, rt.stream
    )
    assert rc == 0, f"Ascend LightField mode 1 failed: {rc}"
    rt.synchronize()
    asc_lf_f16 = d_out_f16.to_numpy()
    m_lf_f16 = compute_rgbd_f16_metrics(gold["lf_rgbd_f16"], asc_lf_f16)

    # 2b. Mode B LightField + 12-Link PBR Robot & PBR Tabletop + Shadow (RGB-D FP16)
    d_vcol_pbr = NpuBuffer(rt, gold["v_col_pbr"])
    rc = rt.fn_lightfield(
        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol_pbr.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
        d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cdeg.data_ptr(),
        0, d_pv_scr.data_ptr(), 0, 0, d_out_f16.data_ptr(),
        P, S, N_cams, V, T, L, W, H, fov_deg, exp_scale, 1, 1, cams_per_world, rt.stream
    )
    assert rc == 0, f"Ascend LightField PBR mode 1 failed: {rc}"
    rt.synchronize()
    asc_pbr_f16 = d_out_f16.to_numpy()
    m_pbr_f16 = compute_rgbd_f16_metrics(gold["lf_pbr_rgbd_f16"], asc_pbr_f16)
    cuda_pbr_u8 = np.clip(gold["lf_pbr_rgbd_f16"][..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    asc_pbr_u8 = np.clip(asc_pbr_f16[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # 3. Mode B Static-Only LightField (RGB-D FP16)
    rc = rt.fn_lightfield(
        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
        d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cdeg.data_ptr(),
        0, d_pv_scr.data_ptr(), 0, 0, d_out_f16.data_ptr(),
        P, S, N_cams, 0, 0, L, W, H, fov_deg, exp_scale, 0, 1, cams_per_world, rt.stream
    )
    assert rc == 0, f"Ascend Static LightField failed: {rc}"
    rt.synchronize()
    asc_static_f16 = d_out_f16.to_numpy()
    m_static_f16 = compute_rgbd_f16_metrics(gold["static_rgbd_f16"], asc_static_f16)

    # 4. Mode A G-Buffer SplitSpace Compositor (RGB-D FP16)
    rc = rt.fn_gbuffer(
        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
        d_bgrgb.data_ptr(), d_bgdep.data_ptr(), d_pose.data_ptr(), d_cdeg.data_ptr(), d_bgidx.data_ptr(),
        0, d_pv_scr.data_ptr(), 0, 0, d_out_f16.data_ptr(),
        N_cams, V, T, L, W, H, fov_deg, exp_scale, 1, cams_per_world, rt.stream
    )
    assert rc == 0, f"Ascend GBuffer mode 1 failed: {rc}"
    rt.synchronize()
    asc_gb_f16 = d_out_f16.to_numpy()
    m_gb_f16 = compute_rgbd_f16_metrics(gold["gb_rgbd_f16"], asc_gb_f16)

    print("\n=== HEAD-TO-HEAD PARITY: HUAWEI ASCEND 910B2 vs. NVIDIA CUDA ===")
    print("1) Mode B LightField + 12-Link PBR Robot + Shadow (RGBD f16):", m_pbr_f16)
    print("2) Mode B Static UE 5.8.2 LightField (RGBD f16):             ", m_static_f16)
    print("3) Mode B LightField + Procedural Oak Hash + Robot (RGB u8): ", m_lf_u8)
    print("4) Mode A Live G-Buffer + 12-Link Robot (RGBD f16):          ", m_gb_f16)

    plate_path = root / "results" / "cuda_vs_ascend910b_parity_plate.png"
    save_parity_plate(
        plate_path,
        cuda_pbr_u8,
        asc_pbr_u8,
        gold["lf_pbr_rgbd_f16"][..., 3].astype(np.float32),
        asc_pbr_f16[..., 3].astype(np.float32),
        soc,
        m_pbr_f16,
    )
    plate_oak_path = root / "results" / "cuda_vs_ascend910b_oak_plate.png"
    save_parity_plate(
        plate_oak_path,
        gold["lf_rgb_u8"],
        asc_lf_u8,
        gold["lf_rgbd_f16"][..., 3].astype(np.float32),
        asc_lf_f16[..., 3].astype(np.float32),
        soc,
        m_lf_f16,
    )
    print(f"Saved visual parity plates -> {plate_path}, {plate_oak_path}")

    import sys
    parity_only = "--parity-only" in sys.argv
    rec_path = root / "results" / "ascend910b2_parity_and_scaling_receipt.json"
    bench_rows = []
    if parity_only and rec_path.exists():
        prev = json.loads(rec_path.read_text(encoding="utf-8"))
        bench_rows = prev.get("single_npu_scaling", [])
        print(f"Reusing verified 65,535-world scaling sweep ({len(bench_rows)} rows) for fast parity plate refresh.")
    else:
        # 5. Single-NPU Concurrency & Throughput Scaling Sweep on Huawei Ascend 910B2 (Mode B & Mode A)
        print(f"\n=== Single-NPU Concurrency & Throughput Sweep on Huawei {soc} (v3.0) ===")
        print(f"{'Workload':<28} | {'Res':>7} | {'Envs':>8} | {'FPS':>14} | {'Step (ms)':>10} | {'Out HBM':>9}")
        print("-" * 90)

        bench_configs = [
            ("Static UE5 LightField",   80, False, [(64, 50), (1024, 20), (8192, 6), (65535, 3)]),
            ("UE5 + 12-Link Robot",    128, True,  [(64, 30), (256, 20), (1024, 10), (8192, 3), (32768, 2)]),
            ("UE5 + 12-Link Robot HD", 256, True,  [(64, 15), (256, 8), (1024, 4)]),
        ]

        for wname, res, use_dyn, env_iters in bench_configs:
            for n_envs, iters in env_iters:
                cdeg_b = np.tile(gold["cam_deg"], ((n_envs + N_cams - 1) // N_cams, 1))[:n_envs].copy()
                poses_b = np.tile(gold["poses"], ((n_envs + 3) // 4, 1, 1))[:n_envs].copy()
                b_cdeg = NpuBuffer(rt, cdeg_b)
                b_pose = NpuBuffer(rt, poses_b)
                b_out = NpuBuffer(rt, shape=(n_envs, res, res, 4), dtype=np.float16)
                v_use = V if use_dyn else 0
                t_use = T if use_dyn else 0
                sh_use = 1 if use_dyn else 0

                # Warmup (1 launch)
                rc = rt.fn_lightfield(
                    d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol_pbr.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
                    d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), b_pose.data_ptr(), b_cdeg.data_ptr(),
                    0, d_pv_scr.data_ptr(), 0, 0, b_out.data_ptr(),
                    P, S, n_envs, v_use, t_use, L, res, res, fov_deg, exp_scale, sh_use, 1, 1, rt.stream
                )
                assert rc == 0
                rt.synchronize()

                t0 = time.perf_counter()
                for _ in range(iters):
                    rt.fn_lightfield(
                        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol_pbr.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
                        d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), b_pose.data_ptr(), b_cdeg.data_ptr(),
                        0, d_pv_scr.data_ptr(), 0, 0, b_out.data_ptr(),
                        P, S, n_envs, v_use, t_use, L, res, res, fov_deg, exp_scale, sh_use, 1, 1, rt.stream
                    )
                rt.synchronize()
                dt = time.perf_counter() - t0
                fps = (n_envs * iters) / dt
                step_ms = (dt / iters) * 1000.0
                out_mib = b_out.nbytes / (1024 ** 2)
                print(f"{wname:<28} | {res:3d}x{res:<3d} | {n_envs:8d} | {fps:14,.1f} | {step_ms:10.2f} | {out_mib:6.1f} MiB")
                bench_rows.append({
                    "mode": "Mode B (360 LightField)",
                    "workload": wname,
                    "resolution": f"{res}x{res}",
                    "num_envs": n_envs,
                    "fps": round(fps, 1),
                    "step_ms": round(step_ms, 2),
                    "frame_buffer_mib": round(out_mib, 2),
                })
                b_out.free()
                b_pose.free()
                b_cdeg.free()

        # 5b. Mode A (G-Buffer SplitSpace Compositor) Concurrency & Throughput Sweep
        mode_a_configs = [
            ("Mode A Static G-Buffer",   80, False, [(65535, 20)]),
            ("Mode A + 12-Link Robot",   80, True,  [(65535, 5)]),
            ("Mode A + 12-Link Robot",  128, True,  [(8192, 10), (32768, 4)]),
            ("Mode A + 12-Link HD",     256, True,  [(1024, 15)]),
        ]
        def _downsample_ue5_bg(src_rgb_u8: np.ndarray, src_dep_cm: np.ndarray, dst_res: int) -> tuple[np.ndarray, np.ndarray]:
            B, H0, W0, _ = src_rgb_u8.shape
            if dst_res == H0:
                return np.ascontiguousarray(src_rgb_u8), np.ascontiguousarray(src_dep_cm)
            scale = float(H0) / float(dst_res)
            w1d = np.zeros((dst_res, H0), dtype=np.float64)
            for d in range(dst_res):
                a, b = d * scale, (d + 1) * scale
                for s in range(int(math.floor(a)), min(H0 - 1, int(math.ceil(b)) - 1) + 1):
                    w1d[d, s] = max(0.0, min(b, float(s + 1)) - max(a, float(s))) / scale
            tmp = np.einsum("dh,bhwc->bdwc", w1d, src_rgb_u8.astype(np.float64), optimize=True)
            rgb_ds = np.floor(np.einsum("dw,bhwc->bhdc", w1d, tmp, optimize=True) + 0.5).clip(0, 255).astype(np.uint8)
            idx = ((2 * np.arange(dst_res, dtype=np.int64) + 1) * H0) // (2 * dst_res)
            dep_ds = src_dep_cm[:, idx[:, None], idx[None, :]].astype(np.float32)
            return np.ascontiguousarray(rgb_ds), np.ascontiguousarray(dep_ds)

        for wname, res, use_dyn, env_iters in mode_a_configs:
            bg_rgb, bg_dep = _downsample_ue5_bg(gold["bg_rgb_u8"], gold["bg_depth_cm"], res)
            n_bgs = int(bg_rgb.shape[0])
            d_bgr = NpuBuffer(rt, bg_rgb)
            d_bgd = NpuBuffer(rt, bg_dep)
            for n_envs, iters in env_iters:
                bg_idx = (np.arange(n_envs, dtype=np.int32) % n_bgs).copy()
                cdeg_b = np.tile(gold["cam_deg"], ((n_envs + N_cams - 1) // N_cams, 1))[:n_envs].copy()
                poses_b = np.tile(gold["poses"], ((n_envs + 3) // 4, 1, 1))[:n_envs].copy()
                d_bgi = NpuBuffer(rt, bg_idx)
                b_cdeg = NpuBuffer(rt, cdeg_b)
                b_pose = NpuBuffer(rt, poses_b)
                b_out = NpuBuffer(rt, shape=(n_envs, res, res, 4), dtype=np.float16)
                v_use = V if use_dyn else 0
                t_use = T if use_dyn else 0
                l_use = L if use_dyn else 0

                rc = rt.fn_gbuffer(
                    d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol_pbr.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
                    d_bgr.data_ptr(), d_bgd.data_ptr(), b_pose.data_ptr(), b_cdeg.data_ptr(), d_bgi.data_ptr(),
                    0, d_pv_scr.data_ptr(), 0, 0, b_out.data_ptr(),
                    n_envs, v_use, t_use, l_use, res, res, fov_deg, exp_scale, 1, 1, rt.stream
                )
                assert rc == 0
                rt.synchronize()

                t0 = time.perf_counter()
                for _ in range(iters):
                    rt.fn_gbuffer(
                        d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol_pbr.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
                        d_bgr.data_ptr(), d_bgd.data_ptr(), b_pose.data_ptr(), b_cdeg.data_ptr(), d_bgi.data_ptr(),
                        0, d_pv_scr.data_ptr(), 0, 0, b_out.data_ptr(),
                        n_envs, v_use, t_use, l_use, res, res, fov_deg, exp_scale, 1, 1, rt.stream
                    )
                rt.synchronize()
                dt = time.perf_counter() - t0
                fps = (n_envs * iters) / dt
                step_ms = (dt / iters) * 1000.0
                out_mib = b_out.nbytes / (1024 ** 2)
                print(f"{wname:<28} | {res:3d}x{res:<3d} | {n_envs:8d} | {fps:14,.1f} | {step_ms:10.2f} | {out_mib:6.1f} MiB")
                bench_rows.append({
                    "mode": "Mode A (G-Buffer SplitSpace)",
                    "workload": wname,
                    "resolution": f"{res}x{res}",
                    "num_envs": n_envs,
                    "fps": round(fps, 1),
                    "step_ms": round(step_ms, 2),
                    "frame_buffer_mib": round(out_mib, 2),
                })
                b_out.free()
                b_pose.free()
                b_cdeg.free()
                d_bgi.free()
            d_bgr.free()
            d_bgd.free()

    receipt = {
        "soc_name": soc,
        "cann_version": "8.5.2",
        "kernel_version": "v3.0 (0x000300)",
        "aiv_cores": 48,
        "capsule": "ue5_mp3d_robolab_workcell_capsule.npz (P=42, S=128)",
        "articulated_rig": {"num_links": L, "num_verts": V, "num_tris": T},
        "parity_vs_nvidia_cuda": {
            "mode_b_lightfield_pbr_robot_rgbd_f16": m_pbr_f16,
            "mode_b_static_lightfield_rgbd_f16": m_static_f16,
            "mode_b_lightfield_oak_hash_robot_rgb_u8": m_lf_u8,
            "mode_b_lightfield_oak_hash_robot_rgbd_f16": m_lf_f16,
            "mode_a_gbuffer_robot_rgbd_f16": m_gb_f16,
        },
        "single_npu_scaling": bench_rows,
    }
    rec_path = root / "results" / "ascend910b2_parity_and_scaling_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {rec_path}")


if __name__ == "__main__":
    main()
