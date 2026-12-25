#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""R0 RL-architecture gate: run the AIV render || AIC 7B-scale GEMM concurrency test."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from common import REPO_ROOT, VERIFIER_DIR, write_json


def _one_run(args, raw_out: Path) -> dict:
    script = REPO_ROOT / "ascend_npu" / "benchmarks" / "bench_aiv_aic_concurrent_verify.py"
    cmd = [
        sys.executable, str(script),
        "--num-envs", str(args.num_envs),
        "--res", str(args.res),
        "--cube-iters", str(args.cube_iters),
        "--render-iters", str(args.render_iters),
        "--out", str(raw_out),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    solo_cube = raw.get("solo_aic_cube_s")
    solo_aiv = raw.get("solo_aiv_render_s")
    wall = raw.get("concurrent_wall_s")
    row = {
        "raw_receipt": str(raw_out),
        "soc_name": raw.get("soc_name"),
        "num_envs": raw.get("num_envs"),
        "resolution": raw.get("resolution"),
        "solo_aic_tflops": raw.get("solo_aic_tflops"),
        "solo_aiv_fps": raw.get("solo_aiv_fps"),
        "concurrent_wall_s": raw.get("concurrent_wall_s"),
        "serial_sum_s": raw.get("serial_sum_s"),
        "ideal_max_s": raw.get("ideal_max_s"),
        "hardware_overlap_efficiency_pct": raw.get("hardware_overlap_efficiency_pct"),
    }
    if solo_cube and solo_aiv and wall:
        row["overlap_ratio_of_longer_pct"] = round((max(solo_cube, solo_aiv) / wall) * 100.0, 2)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=VERIFIER_DIR / "results" / "rl_r0_concurrency.json")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--cube-iters", type=int, default=160)
    ap.add_argument("--render-iters", type=int, default=24)
    ap.add_argument("--runs", type=int, default=3, help="independent runs; report median")
    args = ap.parse_args()

    script = REPO_ROOT / "ascend_npu" / "benchmarks" / "bench_aiv_aic_concurrent_verify.py"
    runs = []
    for i in range(max(1, int(args.runs))):
        raw_out = args.out.with_name(args.out.stem + f"_raw_run{i}.json")
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        runs.append(_one_run(args, raw_out))

    keys = ["solo_aic_tflops", "solo_aiv_fps", "concurrent_wall_s",
            "serial_sum_s", "ideal_max_s", "hardware_overlap_efficiency_pct",
            "overlap_ratio_of_longer_pct"]
    summary = {
        "source_script": str(script),
        "runs_count": len(runs),
        "runs": runs,
    }
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None]
        if vals:
            summary[k] = round(float(statistics.median(vals)), 4)
    summary["raw_receipt"] = runs[0]["raw_receipt"] if runs else None
    summary["soc_name"] = runs[0].get("soc_name") if runs else None
    summary["num_envs"] = runs[0].get("num_envs") if runs else None
    summary["resolution"] = runs[0].get("resolution") if runs else None
    write_json(args.out, summary)
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
