#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""L3 aligned training-consistency gate.

Runs deterministic-level RL training probe three times on the SAME card/config:
  baseline run #1, baseline run #2, current run #1
with torch_npu.npu.set_deterministic_level(1) and identical seed/regime.
Gate PASS requires:
  - baseline repeat  : loss / weight / online-error / observation hashes bit-identical
  - baseline vs cur  : loss / weight / online-error / observation hashes bit-identical
This separates renderer adaptation correctness from stochastic RL convergence.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PY = sys.executable


def run_one(variant: str, tag: str, so: Path, device: str, device_id: int,
            steps: int, num_envs: int, det_level: int, out_dir: Path) -> dict:
    out = out_dir / f"{tag}.json"
    env = os.environ.copy()
    env["SPATIALRT_VARIANT"] = variant
    env["SPATIALRT_ASCEND_SO"] = str(so)
    # keep variant wrapper first on LD_LIBRARY_PATH
    vb = so.parent
    env["LD_LIBRARY_PATH"] = f"{vb}:{vb / 'lib'}:" + env.get("LD_LIBRARY_PATH", "")
    cmd = [PY, str(HERE / "run_training_consistency.py"),
           "--so", str(so), "--device", device, "--device-id", str(device_id),
           "--regime", "no_dr", "--seed", "0",
           "--num-envs", str(num_envs), "--steps", str(steps),
           "--deterministic-level", str(det_level), "--out", str(out)]
    log = out_dir / f"{tag}.log"
    with log.open("w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc != 0 or not out.exists():
        raise RuntimeError(f"{tag} failed rc={rc}; see {log}")
    return json.loads(out.read_text())


def compare(a: dict, b: dict) -> dict:
    import numpy as np
    la = np.asarray(a["losses"], dtype=np.float64)
    lb = np.asarray(b["losses"], dtype=np.float64)
    max_diff = float(np.max(np.abs(la - lb))) if la.shape == lb.shape and la.size else None
    fields = ["loss_sha256", "weights_sha256", "online_err_sha256", "obs_hashes"]
    eq = {k: (a.get(k) == b.get(k)) for k in fields}
    return {"identical": all(eq.values()), "per_field": eq,
            "loss_len_equal": la.shape == lb.shape,
            "loss_max_abs_diff": max_diff,
            "online_err_final_cm": [a.get("online_err_final_cm"), b.get("online_err_final_cm")],
            "weights_sha256": [a.get("weights_sha256"), b.get("weights_sha256")]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-so", type=Path, default=REPO_ROOT / "verifier/build_baseline/libspatialrt_ascend910b.so")
    ap.add_argument("--cur-so", type=Path, default=REPO_ROOT / "verifier/build_current/libspatialrt_ascend910b.so")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--deterministic-level", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train-consistency] baseline x2 + current x1 on {args.device} "
          f"(steps={args.steps}, num_envs={args.num_envs}, det_level={args.deterministic_level})", flush=True)
    b1 = run_one("baseline", "baseline_run1", args.base_so, args.device, args.device_id,
                 args.steps, args.num_envs, args.deterministic_level, args.out_dir)
    b2 = run_one("baseline", "baseline_run2", args.base_so, args.device, args.device_id,
                 args.steps, args.num_envs, args.deterministic_level, args.out_dir)
    c1 = run_one("current", "current_run1", args.cur_so, args.device, args.device_id,
                 args.steps, args.num_envs, args.deterministic_level, args.out_dir)
    rep = {
        "gate": "training_consistency",
        "deterministic_level_requested": args.deterministic_level,
        "deterministic_level_effective": [b1.get("deterministic_level_effective"),
                                          c1.get("deterministic_level_effective")],
        "deterministic_algorithms_enabled": [b1.get("deterministic_algorithms_enabled"),
                                             c1.get("deterministic_algorithms_enabled")],
        "steps": args.steps, "num_envs": args.num_envs,
        "baseline_repeat": compare(b1, b2),
        "baseline_vs_current": compare(b1, c1),
        "files": {"baseline_run1": "baseline_run1.json", "baseline_run2": "baseline_run2.json",
                  "current_run1": "current_run1.json"},
    }
    rep["pass"] = bool(rep["baseline_repeat"]["identical"] and rep["baseline_vs_current"]["identical"])
    (args.out_dir / "training_consistency.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    if not rep["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
