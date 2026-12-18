#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure N-scaling, job-granularity effect (row_jobs ablation), and UHD stage split."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKER = HERE / "run_profile_case.py"
BASE = ROOT / "build_current" / "libspatialrt_ascend910b.so"
ROW = HERE / "build_row_jobs" / "libspatialrt_ascend910b.so"

def run(so, args, name):
    cmd = [sys.executable, str(WORKER), "--so", str(so), "--warmup", "3", "--iters", "5", "--name", name] + args
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    line = [l for l in out.splitlines() if l.startswith("PROFILE_RESULT ")][-1]
    return json.loads(line.split(" ", 1)[1])

def main():
    rows = []
    for so_tag, so in (("base", BASE), ("row_jobs", ROW)):
        for N in (1, 8, 32, 64, 128, 1024):
            for mode in (("b",) if so_tag == "row_jobs" else ("b", "a")):
                args = ["--mode", mode, "--fixture", "canonical", "--res", "128", "--n-cams", str(N),
                        "--dynamic", "--shadow"]
                r = run(so, args, f"{so_tag}_{mode}_N{N}")
                r["variant"] = so_tag
                rows.append(r)
        # UHD breakdown only on base
        if so_tag == "base":
            for extra, nm in (([], "static"), (["--dynamic"], "dyn"), (["--dynamic", "--shadow"], "dyn_sh")):
                args = ["--mode", "b", "--fixture", "s160", "--res", "64", "--n-cams", "256"] + extra
                r = run(so, args, f"uhd_s160_{nm}")
                r["variant"] = "base"
                rows.append(r)
            for name, res, extra in (("uhd_s192_static", "128", []), ("uhd_s192_dyn_sh", "128", ["--dynamic", "--shadow"]),
                                     ("uhd_s256_dyn_sh", "128", ["--dynamic", "--shadow"])):
                n = 256 if res == "128" else 64
                fx = "proxy" if "s192" in name else "s256"
                args = ["--mode", "b", "--fixture", fx, "--res", res, "--n-cams", str(n)] + extra
                r = run(so, args, name)
                r["variant"] = "base"
                rows.append(r)
    out = ROOT / "results" / "profiling_round2" / "n_scaling_sched.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {out} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
