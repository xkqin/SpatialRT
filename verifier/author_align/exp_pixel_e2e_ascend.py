#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author-aligned Pixel-E2E DAgger reaching on Ascend NPU.

P1 scope: exact method/schedule/metrics of
`benchmarks/exp_pixel_e2e_visual_dr_ablation.py` on `torch_npu` + SpatialRT Ascend,
with `no_dr` regime and `in_domain` evaluation. Visual DR is P2/P3.
"""
from __future__ import annotations

import argparse
import json
import math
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ascend_env import AscendTabletopReachingEnv  # noqa: E402
from benchmarks.exp_pixel_e2e_visual_dr_ablation import (  # noqa: E402
    CUBE_HALF,
    EPISODE_LEN,
    MAX_STEP_M,
    SUCCESS_THRESH_M,
    TABLE_Z,
    PixelE2EVisuomotorPolicy,
    build_manip_registry,
    make_eval_suite,
    make_training_dr_cfg,
)
from spatialrt.baker.mesh_baker import build_demo_arena_capsule  # noqa: E402

DEFAULT_CAPSULE = REPO_ROOT / "verifier" / "assets" / "spatialrt_vdr_ablation_arena_fr160.npz"


@torch.no_grad()
def evaluate_policy(
    policy: nn.Module,
    cap_path: Path,
    suite: str,
    device: torch.device,
    num_episodes: int = 256,
    eval_seed: int = 7777,
    so_path: str | None = None,
    device_id: int = 0,
    rt=None,
) -> dict[str, float]:
    dr_cfg, adv_swap = make_eval_suite(suite, seed=eval_seed)
    policy.eval()
    env = AscendTabletopReachingEnv(
        cap_path, num_envs=num_episodes, dr_cfg=dr_cfg, device=device, res=64, seed=eval_seed,
        so_path=so_path, device_id=device_id, rt=rt,
    )
    env.adversarial_color_swap = adv_swap
    env.reset_envs(None)

    ever_succeeded = torch.zeros((num_episodes,), dtype=torch.bool, device=device)
    last5_ok = torch.ones((num_episodes,), dtype=torch.bool, device=device)
    final_err = torch.zeros((num_episodes,), dtype=torch.float32, device=device)

    for step_i in range(EPISODE_LEN):
        img, proprio = env.get_obs()
        pred_act = policy(img, proprio)
        err, succ = env.step(pred_act, auto_reset=False)
        ever_succeeded |= succ
        if step_i >= EPISODE_LEN - 5:
            last5_ok &= (err < SUCCESS_THRESH_M)
        final_err = err

    final_ok = final_err < SUCCESS_THRESH_M
    return {
        "success_rate_pct": round(float(ever_succeeded.float().mean().item()) * 100.0, 2),
        "final_step_success_pct": round(float(final_ok.float().mean().item()) * 100.0, 2),
        "last5_hold_success_pct": round(float(last5_ok.float().mean().item()) * 100.0, 2),
        "mean_final_err_cm": round(float(final_err.mean().item()) * 100.0, 2),
    }


def train_and_eval_single_run(
    cap_path: Path,
    regime: str,
    seed: int,
    train_steps: int,
    num_envs: int,
    device: torch.device,
    save_ckpt_dir: Path | None = None,
    suites: tuple[str, ...] = ("in_domain",),
    so_path: str | None = None,
    device_id: int = 0,
    rt=None,
) -> dict:
    torch.manual_seed(seed)
    if hasattr(torch.npu, "manual_seed_all"):
        torch.npu.manual_seed_all(seed)

    dr_cfg = make_training_dr_cfg(regime, seed=1000 + seed)
    env = AscendTabletopReachingEnv(
        cap_path, num_envs=num_envs, dr_cfg=dr_cfg, device=device, res=64, seed=2000 + seed,
        so_path=so_path, device_id=device_id, rt=rt,
    )
    policy = PixelE2EVisuomotorPolicy(in_ch=4).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps * 3, eta_min=1.5e-4)

    buf_cap = 4096
    buf_img = torch.empty((buf_cap, 4, 64, 64), dtype=torch.float32, device=device)
    buf_prop = torch.empty((buf_cap, 3), dtype=torch.float32, device=device)
    buf_act = torch.empty((buf_cap, 3), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    curve: list[dict] = []
    torch.npu.synchronize()
    t0 = time.perf_counter()

    for step in range(1, train_steps + 1):
        img, proprio = env.get_obs()
        target_act = env.expert_action()

        end_p = buf_ptr + num_envs
        if end_p <= buf_cap:
            buf_img[buf_ptr:end_p].copy_(img)
            buf_prop[buf_ptr:end_p].copy_(proprio)
            buf_act[buf_ptr:end_p].copy_(target_act)
        else:
            k1 = buf_cap - buf_ptr
            buf_img[buf_ptr:].copy_(img[:k1])
            buf_prop[buf_ptr:].copy_(proprio[:k1])
            buf_act[buf_ptr:].copy_(target_act[:k1])
            buf_img[: end_p - buf_cap].copy_(img[k1:])
            buf_prop[: end_p - buf_cap].copy_(proprio[k1:])
            buf_act[: end_p - buf_cap].copy_(target_act[k1:])
        buf_ptr = end_p % buf_cap
        buf_len = min(buf_cap, buf_len + num_envs)

        policy.train()
        last_loss = 0.0
        n_upd = 3 if buf_len >= 512 else 1
        for _ in range(n_upd):
            if buf_len >= 512:
                b_idx = torch.randint(0, buf_len, (512,), device=device)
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
            last_loss = float(loss.detach().item())

        with torch.no_grad():
            policy.eval()
            pred_act = policy(img, proprio)
        beta = max(0.0, 0.40 * (1.0 - step / max(1.0, 0.30 * train_steps)))
        exec_act = beta * target_act + (1.0 - beta) * pred_act
        err, _ = env.step(exec_act, auto_reset=True)

        if step == 1 or step % max(1, train_steps // 8) == 0 or step == train_steps:
            torch.npu.synchronize()
            elapsed = time.perf_counter() - t0
            curve.append({
                "step": step,
                "env_steps": step * num_envs,
                "wall_s": round(elapsed, 3),
                "loss": round(last_loss, 5),
                "online_err_cm": round(float(err.mean().item()) * 100.0, 2),
            })

    torch.npu.synchronize()
    train_wall_s = time.perf_counter() - t0
    train_sps = (train_steps * num_envs) / train_wall_s

    if save_ckpt_dir is not None and seed == 0:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), save_ckpt_dir / f"policy_{regime}_seed0.pt")

    eval_metrics = {
        s: evaluate_policy(
            policy, cap_path, s, device=device, num_episodes=256,
            eval_seed=9000 + seed * 17, so_path=so_path, device_id=device_id, rt=rt,
        )
        for s in suites
    }
    return {
        "regime": regime,
        "seed": seed,
        "train_steps": train_steps,
        "num_envs": num_envs,
        "train_wall_s": round(train_wall_s, 3),
        "train_env_steps_per_sec": round(train_sps, 1),
        "curve": curve,
        "eval": eval_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Author-aligned Pixel-E2E DAgger reaching on Ascend")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--train-steps", type=int, default=360)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--regimes", nargs="+", default=["no_dr"])
    parser.add_argument("--suites", nargs="+", default=["in_domain"])
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--capsule", default=str(DEFAULT_CAPSULE))
    parser.add_argument("--face-res", type=int, default=160)
    parser.add_argument("--so", default=None)
    args = parser.parse_args()

    dev = torch.device(args.device)
    from ascend_npu.spatialrt_ascend import AscendRuntime
    shared_rt = AscendRuntime(so_path=args.so, device_id=args.device_id) if args.so is not None else AscendRuntime(device_id=args.device_id)
    cap_path = Path(args.capsule)
    if not cap_path.exists():
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Ascend-DAgger] Baking demo arena capsule -> {cap_path} (face_res={args.face_res}) ...", flush=True)
        t_bake = time.time()
        build_demo_arena_capsule(cap_path, device=str(dev), face_res=args.face_res)
        print(f"[Ascend-DAgger] Capsule baked in {time.time() - t_bake:.1f}s", flush=True)

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    regimes = tuple(args.regimes)
    suites = tuple(args.suites)
    runs: list[dict] = []
    for reg_name in regimes:
        for sd in args.seeds:
            print(f"[Ascend-DAgger] Training regime={reg_name} seed={sd} ...", flush=True)
            res = train_and_eval_single_run(
                cap_path=cap_path,
                regime=reg_name,
                seed=sd,
                train_steps=args.train_steps,
                num_envs=args.num_envs,
                device=dev,
                save_ckpt_dir=ckpt_dir,
                suites=suites,
                so_path=args.so,
                device_id=args.device_id,
                rt=shared_rt,
            )
            ev = res["eval"]
            print(
                f"  -> done in {res['train_wall_s']:.2f}s ({res['train_env_steps_per_sec']:,.0f} env-steps/s) | "
                + " | ".join(f"{s}: {ev[s]['success_rate_pct']:.1f}%" for s in suites),
                flush=True,
            )
            runs.append(res)

    summary: dict[str, dict] = {}
    for reg_name in regimes:
        sub = [r for r in runs if r["regime"] == reg_name]
        sps_vals = [r["train_env_steps_per_sec"] for r in sub]
        wall_vals = [r["train_wall_s"] for r in sub]
        suite_agg: dict[str, dict] = {}
        for s in suites:
            sr = [r["eval"][s]["success_rate_pct"] for r in sub]
            fr = [r["eval"][s]["final_step_success_pct"] for r in sub]
            l5 = [r["eval"][s]["last5_hold_success_pct"] for r in sub]
            er = [r["eval"][s]["mean_final_err_cm"] for r in sub]
            suite_agg[s] = {
                "success_mean_pct": round(float(np.mean(sr)), 2),
                "success_std_pct": round(float(np.std(sr)), 2),
                "final_step_mean_pct": round(float(np.mean(fr)), 2),
                "final_step_std_pct": round(float(np.std(fr)), 2),
                "last5_hold_mean_pct": round(float(np.mean(l5)), 2),
                "last5_hold_std_pct": round(float(np.std(l5)), 2),
                "err_mean_cm": round(float(np.mean(er)), 2),
                "err_std_cm": round(float(np.std(er)), 2),
            }
        summary[reg_name] = {
            "num_seeds": len(sub),
            "train_sps_mean": round(float(np.mean(sps_vals)), 1),
            "train_wall_s_mean": round(float(np.mean(wall_vals)), 2),
            "suites": suite_agg,
        }

    device_name = torch.npu.get_device_name(0) if hasattr(torch.npu, "get_device_name") else str(dev)
    payload = {
        "gpu": device_name,
        "device": str(dev),
        "backend": "ascend_npu",
        "stage": ("P1_no_dr" if tuple(regimes) == ("no_dr",) else "author_aligned_DAgger"),
        "num_envs": args.num_envs,
        "train_steps": args.train_steps,
        "seeds": args.seeds,
        "regimes": list(regimes),
        "suites": list(suites),
        "summary": summary,
        "runs": runs,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Ascend-DAgger] Saved complete receipt -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
