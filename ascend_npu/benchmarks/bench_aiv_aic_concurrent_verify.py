#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Community Verification Harness: Huawei Ascend AIV (Vector Rendering) || AIC (Cube VLA/RL MatMul) Concurrency Test.

Tests SpatialRT's core Embodied RL Architectural Claim on Huawei Ascend 910B / 910C (`torch` + `torch_npu`):
  - Stream A (`stream_cube`): Runs heavy 7B-VLA-scale BF16/FP16 matrix multiplications `[4096, 4096] x [4096, 11008]`
    exclusively on the 24 DaVinci AIC (Cube) cores.
  - Stream B (`stream_aiv`): Runs `SplitSpaceAscendSensor` (`KERNEL_TYPE_AIV_ONLY`) rendering `N_envs` 360-LightField +
    dynamic robot RGB-D cameras exclusively on the 48 DaVinci AIV (Vector) cores.

Measures:
  1) Solo AIC Cube TFLOPS (training alone)
  2) Solo AIV SplitSpace Rendering FPS (rendering alone)
  3) Dual-Stream Concurrent AIC TFLOPS + AIV FPS (measuring physical core decoupling & training retention %)

Submit your JSON output via Pull Request to `ascend_npu/results/community_aiv_aic/`!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import os as _os
_REPO_ROOT = Path(__file__).resolve().parents[2]
_VARIANT_DIR = _REPO_ROOT / "verifier" / f"build_{_os.environ.get('SPATIALRT_VARIANT', 'current')}"
if (_VARIANT_DIR / "spatialrt_ascend.py").exists():
    sys.path.insert(0, str(_VARIANT_DIR))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spatialrt_ascend import AscendRuntime, SplitSpaceAscendSensor


def make_synthetic_capsule_and_robot(P: int = 16, S: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(2026)
    ang = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    ppos = np.stack([120.0 * np.cos(ang), 120.0 * np.sin(ang), np.full(P, 110.0)], axis=1).astype(np.float32)
    prgb = rng.integers(40, 220, size=(P, 6, S, S, 3), dtype=np.uint8)
    prad = np.full((P, 6, S, S), 320.0, dtype=np.float32)

    # 12-link articulated robot box chain (96 verts, 144 tris)
    vs, ns, cs, ls, ts = [], [], [], [], []
    v_off = 0
    for lid in range(12):
        hx, hy, hz = 8.0, 6.0, 14.0
        v = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32)
        f = np.array([
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5], [2, 7, 3], [2, 6, 7],
            [1, 6, 2], [1, 5, 6], [3, 4, 0], [3, 7, 4],
        ], dtype=np.int32) + v_off
        n = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        c = np.tile(np.array([[0.25, 0.62, 0.92, 0.25]], dtype=np.float32), (8, 1))
        vs.append(v)
        ns.append(n)
        cs.append(c)
        ls.append(np.full((8,), lid, dtype=np.int32))
        ts.append(f)
        v_off += 8
    mesh = {
        "v_pos": np.concatenate(vs),
        "v_nrm": np.concatenate(ns),
        "v_col": np.concatenate(cs),
        "v_link": np.concatenate(ls),
        "tris": np.concatenate(ts),
        "L": 12,
    }
    return ppos, prgb, prad, mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--cube-iters", type=int, default=160)
    ap.add_argument("--render-iters", type=int, default=24)
    ap.add_argument("--out", type=str, default="aiv_aic_concurrency_receipt.json")
    args = ap.parse_args()

    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "This verification script requires `torch` + `torch_npu` on a Huawei Ascend NPU node.\n"
            f"Import error: {exc}"
        )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    rt = AscendRuntime(device_id=0)
    ppos, prgb, prad, mesh = make_synthetic_capsule_and_robot()
    sensor = SplitSpaceAscendSensor(
        rt=rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
        mesh=mesh, width=args.res, height=args.res, contact_shadow=True,
    )

    N = args.num_envs
    cams = torch.zeros((N, 6), dtype=torch.float32, device=dev)
    cams[:, 0] = -140.0
    cams[:, 2] = 95.0
    poses = torch.zeros((N, 12, 7), dtype=torch.float32, device=dev)
    poses[:, :, 6] = 1.0
    out_rgbd = torch.empty((N, args.res, args.res, 4), dtype=torch.float16, device=dev)

    # 7B-LLM / VLA FFN projection shape: [4096, 4096] @ [4096, 11008] in BF16 on AIC Cube cores
    M_dim, K_dim, N_dim = 4096, 4096, 11008
    mat_a = torch.randn((M_dim, K_dim), dtype=torch.bfloat16, device=dev)
    mat_b = torch.randn((K_dim, N_dim), dtype=torch.bfloat16, device=dev)
    flops_per_gemm = 2.0 * M_dim * K_dim * N_dim

    s_cube = torch.npu.Stream(device=dev)
    s_aiv = torch.npu.Stream(device=dev)

    # Warmup
    with torch.npu.stream(s_cube):
        for _ in range(8):
            _ = torch.matmul(mat_a, mat_b)
    sensor.render(cams, poses=poses, out=out_rgbd, stream=s_aiv.npu_stream)
    torch.npu.synchronize()

    # 1. Solo AIC Cube MatMul
    t0 = time.perf_counter()
    with torch.npu.stream(s_cube):
        for _ in range(args.cube_iters):
            _ = torch.matmul(mat_a, mat_b)
    torch.npu.synchronize()
    dt_cube_solo = time.perf_counter() - t0
    tflops_solo = (args.cube_iters * flops_per_gemm) / dt_cube_solo / 1e12

    # 2. Solo AIV SplitSpace Rendering
    t0 = time.perf_counter()
    for _ in range(args.render_iters):
        sensor.render(cams, poses=poses, out=out_rgbd, stream=s_aiv.npu_stream)
    torch.npu.synchronize()
    dt_aiv_solo = time.perf_counter() - t0
    fps_solo = (args.render_iters * N) / dt_aiv_solo

    # 3. Concurrent Dual-Stream AIC Cube MatMul || AIV SplitSpace Rendering
    t0 = time.perf_counter()
    with torch.npu.stream(s_cube):
        for _ in range(args.cube_iters):
            _ = torch.matmul(mat_a, mat_b)
    for _ in range(args.render_iters):
        sensor.render(cams, poses=poses, out=out_rgbd, stream=s_aiv.npu_stream)
    torch.npu.synchronize()
    dt_both = time.perf_counter() - t0

    ideal_serial = dt_cube_solo + dt_aiv_solo
    ideal_parallel = max(dt_cube_solo, dt_aiv_solo)
    overlap_gain_pct = (ideal_serial - dt_both) / max(min(dt_cube_solo, dt_aiv_solo), 1e-9) * 100.0

    report = {
        "soc_name": rt.soc_name,
        "torch_version": torch.__version__,
        "num_envs": N,
        "resolution": f"{args.res}x{args.res}",
        "cube_gemm_shape": [M_dim, K_dim, N_dim],
        "solo_aic_cube_s": round(dt_cube_solo, 4),
        "solo_aic_tflops": round(tflops_solo, 2),
        "solo_aiv_render_s": round(dt_aiv_solo, 4),
        "solo_aiv_fps": round(fps_solo, 1),
        "concurrent_wall_s": round(dt_both, 4),
        "serial_sum_s": round(ideal_serial, 4),
        "ideal_max_s": round(ideal_parallel, 4),
        "hardware_overlap_efficiency_pct": round(overlap_gain_pct, 2),
    }
    raw_bytes = json.dumps(report, indent=2).encode("utf-8")
    report["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
