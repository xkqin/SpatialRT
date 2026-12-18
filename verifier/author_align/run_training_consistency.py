#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short, deterministic-seed RL training consistency probe.

Mirrors the training loop of exp_pixel_e2e_ascend.py (DAgger MSE + AdamW) and
records exact loss sequence, online error, observation hash and weight hash so
baseline/current training consistency can be checked under a controlled seed.

Usage:
  SPATIALRT_VARIANT=baseline python3 run_training_consistency.py \
      --so .../build_baseline/libspatialrt_ascend910b.so --out /tmp/b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ascend_env import AscendTabletopReachingEnv  # noqa: E402
from benchmarks.exp_pixel_e2e_visual_dr_ablation import (  # noqa: E402
    PixelE2EVisuomotorPolicy,
    make_training_dr_cfg,
)


def sha256_weight_state(policy: nn.Module) -> str:
    h = hashlib.sha256()
    sd = policy.state_dict()
    for k in sorted(sd.keys()):
        v = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(str(v.dtype).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def os_so_default() -> str:
    import os
    return os.environ.get("SPATIALRT_ASCEND_SO", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=os_so_default())
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--regime", default="no_dr")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--deterministic-level", type=int, default=0,
                    help="torch_npu.npu.set_deterministic_level(level); 0=off")
    ap.add_argument("--capsule", default=str(REPO_ROOT / "verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if hasattr(torch.npu, "manual_seed_all"):
        torch.npu.manual_seed_all(args.seed)
    if args.deterministic_level > 0:
        torch_npu.npu.set_deterministic_level(args.deterministic_level)
    det_enabled = bool(torch.are_deterministic_algorithms_enabled())
    det_level = None
    try:
        det_level = int(torch_npu.npu._get_deterministic_level())
    except Exception:
        pass

    dev = torch.device(args.device)
    from ascend_npu.spatialrt_ascend import AscendRuntime
    rt = AscendRuntime(so_path=args.so, device_id=args.device_id) if args.so else AscendRuntime(device_id=args.device_id)
    dr_cfg = make_training_dr_cfg(args.regime, seed=1000 + args.seed)
    env = AscendTabletopReachingEnv(
        Path(args.capsule), num_envs=args.num_envs, dr_cfg=dr_cfg, device=dev,
        res=64, seed=2000 + args.seed, so_path=args.so, device_id=args.device_id, rt=rt,
    )
    policy = PixelE2EVisuomotorPolicy(in_ch=4).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps * 3, eta_min=1.5e-4)

    buf_cap = 4096
    buf_img = torch.empty((buf_cap, 4, 64, 64), dtype=torch.float32, device=dev)
    buf_prop = torch.empty((buf_cap, 3), dtype=torch.float32, device=dev)
    buf_act = torch.empty((buf_cap, 3), dtype=torch.float32, device=dev)
    buf_ptr = 0
    buf_len = 0

    losses = []
    online_errs = []
    obs_hashes = []
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        img, proprio = env.get_obs()
        target_act = env.expert_action()
        if step in (1, args.steps):
            torch.npu.synchronize()
            h = hashlib.sha256()
            h.update(img.detach().cpu().contiguous().numpy().tobytes())
            h.update(proprio.detach().cpu().contiguous().numpy().tobytes())
            obs_hashes.append({"step": step, "sha256": h.hexdigest()})

        end_p = buf_ptr + args.num_envs
        if end_p <= buf_cap:
            buf_img[buf_ptr:end_p].copy_(img)
            buf_prop[buf_ptr:end_p].copy_(proprio)
            buf_act[buf_ptr:end_p].copy_(target_act)
        else:
            k1 = buf_cap - buf_ptr
            buf_img[buf_ptr:].copy_(img[:k1]); buf_prop[buf_ptr:].copy_(proprio[:k1]); buf_act[buf_ptr:].copy_(target_act[:k1])
            buf_img[: end_p - buf_cap].copy_(img[k1:]); buf_prop[: end_p - buf_cap].copy_(proprio[k1:]); buf_act[: end_p - buf_cap].copy_(target_act[k1:])
        buf_ptr = end_p % buf_cap
        buf_len = min(buf_cap, buf_len + args.num_envs)

        policy.train()
        n_upd = 3 if buf_len >= 512 else 1
        for _ in range(n_upd):
            if buf_len >= 512:
                b_idx = torch.randint(0, buf_len, (512,), device=dev)
                b_im, b_pr, b_ta = buf_img[b_idx], buf_prop[b_idx], buf_act[b_idx]
            else:
                b_im, b_pr, b_ta = img, proprio, target_act
            pred_b = policy(b_im, b_pr)
            loss = F.mse_loss(pred_b, b_ta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.5)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().item()))

        with torch.no_grad():
            policy.eval()
            pred_act = policy(img, proprio)
        beta = max(0.0, 0.40 * (1.0 - step / max(1.0, 0.30 * args.steps)))
        exec_act = beta * target_act + (1.0 - beta) * pred_act
        err, _ = env.step(exec_act, auto_reset=True)
        torch.npu.synchronize()
        online_errs.append(float(err.mean().item()))

    torch.npu.synchronize()
    wall = time.perf_counter() - t0
    weights_sha = sha256_weight_state(policy)
    out = {
        "regime": args.regime, "seed": args.seed, "num_envs": args.num_envs,
        "steps": args.steps, "deterministic_level_requested": args.deterministic_level,
        "deterministic_algorithms_enabled": det_enabled,
        "deterministic_level_effective": det_level,
        "wall_s": round(wall, 4), "losses": losses,
        "loss_sha256": hashlib.sha256(np.asarray(losses, dtype=np.float64).tobytes()).hexdigest(),
        "online_errs": online_errs,
        "online_err_sha256": hashlib.sha256(np.asarray(online_errs, dtype=np.float64).tobytes()).hexdigest(),
        "online_err_final_cm": round(online_errs[-1] * 100.0, 6),
        "obs_hashes": obs_hashes,
        "weights_sha256": weights_sha,
        "so_path": str(args.so),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("regime", "seed", "steps", "deterministic_level_requested",
                                          "deterministic_algorithms_enabled", "deterministic_level_effective",
                                          "wall_s", "online_err_final_cm", "loss_sha256", "weights_sha256")}, indent=2))


if __name__ == "__main__":
    main()
