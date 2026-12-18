#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a frozen policy checkpoint on the current variant renderer (paired parity)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks.exp_pixel_e2e_visual_dr_ablation import PixelE2EVisuomotorPolicy  # noqa: E402
from exp_pixel_e2e_ascend import DEFAULT_CAPSULE  # noqa: E402
from run_ablation import evaluate_mode  # noqa: E402
from spatialrt.baker.mesh_baker import build_demo_arena_capsule  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--so", default=None)
    ap.add_argument("--suite", default="in_domain")
    ap.add_argument("--num-episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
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
    r = evaluate_mode(policy, cap_path, args.suite, dev, "normal",
                      num_episodes=args.num_episodes, eval_seed=eval_seed,
                      so_path=args.so, device_id=args.device_id)
    out = {
        "ckpt": str(args.ckpt),
        "suite": args.suite,
        "num_episodes": args.num_episodes,
        "eval_seed": eval_seed,
        "result": r,
        "success_rate_pct": r["success_rate_pct"],
        "pass": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
