#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure AIV rendering || AIC policy-update concurrency inside the author-aligned pipeline.

Uses the author's `PixelE2EVisuomotorPolicy` (conv/linear on AIC) + SpatialRT Ascend
Mode-B render kernel (`KERNEL_TYPE_AIV_ONLY`) on two `torch.npu.Stream`s, with no
data dependency between the two loops (mirrors the decoupling claim / R0 harness but
with the actual 118K-param visuomotor policy compute).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ascend_npu.spatialrt_ascend import AscendRuntime  # noqa: E402
from ascend_env import (  # noqa: E402
    AscendTabletopReachingEnv,
    rh_links_to_ascend_poses,
)
from benchmarks.exp_pixel_e2e_visual_dr_ablation import PixelE2EVisuomotorPolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=40,
                    help="number of simulated DAgger steps (render calls); 3 policy updates/step")
    ap.add_argument("--capsule", default=str(REPO_ROOT / "verifier" / "assets" / "spatialrt_vdr_ablation_arena_fr160.npz"))
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "author_align_overlap.json")
    ap.add_argument("--so", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    rt = AscendRuntime(so_path=args.so, device_id=args.device_id) if args.so is not None else AscendRuntime(device_id=args.device_id)
    env = AscendTabletopReachingEnv(
        Path(args.capsule), num_envs=args.num_envs, device=dev, dr_cfg=None, res=64, seed=2000,
        device_id=args.device_id, rt=rt,
    )
    env._update_kinematics()
    poses = rh_links_to_ascend_poses(env.links)
    cams = env._cam_ascend
    out_buf = torch.empty((args.num_envs, 64, 64, 4), dtype=torch.float16, device=dev)

    policy = PixelE2EVisuomotorPolicy(in_ch=4).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)

    N = args.num_envs
    x_img = torch.randn((512, 4, 64, 64), dtype=torch.float32, device=dev)
    x_pr = torch.randn((512, 3), dtype=torch.float32, device=dev)
    y_ta = torch.randn((512, 3), dtype=torch.float32, device=dev)

    s_aiv = torch.npu.Stream(device=dev)

    def do_render(n: int, stream=None):
        for _ in range(n):
            env.sensor.render(cams, poses=poses, out=out_buf, stream=stream)

    def do_policy(n_upd: int):
        policy.train()
        for _ in range(n_upd):
            pred = policy(x_img, x_pr)
            loss = F.mse_loss(pred, y_ta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.5)
            opt.step()

    n_render = int(args.steps)
    n_upd = int(args.steps) * 3

    # Warmup
    do_render(2)
    s_aiv.synchronize()
    do_policy(3)
    torch.npu.synchronize()

    # Solo render
    torch.npu.synchronize()
    t0 = time.perf_counter()
    do_render(n_render)
    s_aiv.synchronize()
    solo_render_s = time.perf_counter() - t0

    # Solo policy updates
    torch.npu.synchronize()
    t0 = time.perf_counter()
    do_policy(n_upd)
    torch.npu.synchronize()
    solo_policy_s = time.perf_counter() - t0

    # Serial (render then policy, no overlap)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    do_render(n_render)
    s_aiv.synchronize()
    do_policy(n_upd)
    torch.npu.synchronize()
    serial_s = time.perf_counter() - t0

    # Concurrent: enqueue all render kernels on s_aiv, then run policy updates on default stream
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_render):
        env.sensor.render(cams, poses=poses, out=out_buf, stream=s_aiv.npu_stream)
    do_policy(n_upd)
    torch.npu.synchronize()
    concurrent_s = time.perf_counter() - t0

    shorter = min(solo_render_s, solo_policy_s)
    overlap_eff = (serial_s - concurrent_s) / max(shorter, 1e-9) * 100.0
    res = {
        "soc_name": rt.soc_name,
        "device": str(dev),
        "num_envs": N,
        "steps": n_render,
        "render_calls": n_render,
        "policy_updates": n_upd,
        "solo_render_s": round(solo_render_s, 4),
        "solo_policy_s": round(solo_policy_s, 4),
        "serial_s": round(serial_s, 4),
        "concurrent_s": round(concurrent_s, 4),
        "min_stream_s": round(shorter, 4),
        "max_stream_s": round(max(solo_render_s, solo_policy_s), 4),
        "overlap_efficiency_pct": round(overlap_eff, 2),
        "concurrent_render_fps_equiv": round(N * n_render / max(concurrent_s, 1e-9), 1),
        "note": "AIV Mode-B render (no_dr) vs AIC policy forward/backward/AdamW (512 batch) on two torch_npu streams.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
