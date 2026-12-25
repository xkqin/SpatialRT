#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author L3 visual-causal ablation on an existing DAgger checkpoint.

Modes:
  normal       : own observation image (RGB-D) + proprio
  blind_rgbd   : zero the entire image tensor (RGB + depth), proprio kept
  blind_rgb    : zero RGB channels only (depth kept), proprio kept
  shuffled     : image observations rolled across envs (cross-env mismatch), proprio kept

Gates (author guide 3):
  blind_rgbd success_rate < 2%;  shuffled success_rate drop >= 50 pp vs normal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ascend_env import AscendTabletopReachingEnv  # noqa: E402
from benchmarks.exp_pixel_e2e_visual_dr_ablation import (  # noqa: E402
    EPISODE_LEN,
    SUCCESS_THRESH_M,
    PixelE2EVisuomotorPolicy,
    make_eval_suite,
)
from spatialrt.baker.mesh_baker import build_demo_arena_capsule  # noqa: E402
from exp_pixel_e2e_ascend import DEFAULT_CAPSULE  # noqa: E402


@torch.no_grad()
def evaluate_mode(policy, cap_path, suite, device, mode, num_episodes=256,
                  eval_seed=7777, so_path=None, device_id=0, rt=None):
    dr_cfg, adv_swap = make_eval_suite(suite, seed=eval_seed)
    policy.eval()
    env = AscendTabletopReachingEnv(
        cap_path, num_envs=num_episodes, dr_cfg=dr_cfg, device=device, res=64,
        seed=eval_seed, so_path=so_path, device_id=device_id, rt=rt)
    env.adversarial_color_swap = adv_swap
    env.reset_envs(None)
    ever = torch.zeros((num_episodes,), dtype=torch.bool, device=device)
    last5 = torch.ones((num_episodes,), dtype=torch.bool, device=device)
    final_err = torch.zeros((num_episodes,), dtype=torch.float32, device=device)
    for step_i in range(EPISODE_LEN):
        img, proprio = env.get_obs()
        if mode == "blind_rgbd":
            img = torch.zeros_like(img)
        elif mode == "blind_rgb":
            img = img.clone()
            img[:, :3] = 0.0
        elif mode == "shuffled":
            img = torch.roll(img, shifts=1, dims=0)
        elif mode != "normal":
            raise ValueError(mode)
        pred_act = policy(img, proprio)
        err, succ = env.step(pred_act, auto_reset=False)
        ever |= succ
        if step_i >= EPISODE_LEN - 5:
            last5 &= (err < SUCCESS_THRESH_M)
        final_err = err
    final_ok = final_err < SUCCESS_THRESH_M
    return {
        "success_rate_pct": round(float(ever.float().mean().item()) * 100.0, 2),
        "final_step_success_pct": round(float(final_ok.float().mean().item()) * 100.0, 2),
        "last5_hold_success_pct": round(float(last5.float().mean().item()) * 100.0, 2),
        "mean_final_err_cm": round(float(final_err.mean().item()) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "ablation_blind_shuffled.json")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--so", default=None)
    ap.add_argument("--suite", default="in_domain")
    ap.add_argument("--num-episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["normal", "blind_rgbd", "blind_rgb", "shuffled"])
    ap.add_argument("--capsule", default=str(DEFAULT_CAPSULE))
    ap.add_argument("--face-res", type=int, default=160)
    args = ap.parse_args()

    dev = torch.device(args.device)
    cap_path = Path(args.capsule)
    if not cap_path.exists():
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        build_demo_arena_capsule(cap_path, device=str(dev), face_res=args.face_res)
    state = torch.load(args.ckpt, map_location="cpu")
    policy = PixelE2EVisuomotorPolicy(in_ch=4).to(dev)
    policy.load_state_dict(state)
    eval_seed = 9000 + args.seed * 17

    results = {}
    for mode in args.modes:
        r = evaluate_mode(policy, cap_path, args.suite, dev, mode,
                          num_episodes=args.num_episodes, eval_seed=eval_seed,
                          so_path=args.so, device_id=args.device_id)
        results[mode] = r
        print(f"[ablation] {mode}: {r}", flush=True)

    norm = results.get("normal", {})
    normal_sr = norm.get("success_rate_pct")
    gates = {}
    if "blind_rgbd" in results:
        gates["blind_rgbd_lt_2pct"] = bool(results["blind_rgbd"]["success_rate_pct"] < 2.0)
    if "blind_rgb" in results:
        gates["blind_rgb_lt_2pct"] = bool(results["blind_rgb"]["success_rate_pct"] < 2.0)
    if "shuffled" in results and normal_sr is not None:
        drop = float(normal_sr - results["shuffled"]["success_rate_pct"])
        gates["shuffled_drop_ge_50pp"] = bool(drop >= 50.0)
        results["shuffled_drop_pp"] = round(drop, 2)
    summary = {
        "ckpt": str(args.ckpt),
        "suite": args.suite,
        "num_episodes": args.num_episodes,
        "eval_seed": eval_seed,
        "results": results,
        "gates": gates,
        "all_pass": all(gates.values()) if gates else False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"gates": gates, "all_pass": summary["all_pass"]}, indent=2))
    print(f"Wrote {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
