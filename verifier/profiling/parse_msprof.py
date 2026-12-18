#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregate msprof op_summary.csv into a compact per-case pipe-utilization table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_dir(case_dir: Path) -> dict:
    out_root = case_dir / "msprof_out"
    cands = sorted(out_root.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not cands:
        return {"error": f"no op_summary in {out_root}"}
    rows = []
    with open(cands[-1], newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    # keep rows for our kernels only
    ours = [r for r in rows if r.get("Op Name", "").startswith("k_ascend_render_")]
    if not ours:
        return {"error": "no k_ascend_render rows"}
    def fl(r, k):
        try:
            return float(str(r.get(k, "0")).strip() or 0.0)
        except Exception:
            return 0.0
    dur = [fl(r, "Task Duration(us)") for r in ours]
    aiv = [fl(r, "aiv_time(us)") for r in ours]
    rec = {
        "kernel_name": ours[-1]["Op Name"],
        "n_tasks": len(ours),
        "block_num": int(fl(ours[-1], "Block Num")),
        "duration_us_median": round(float(np.median(dur)), 2),
        "aiv_time_us_median": round(float(np.median(aiv)), 2),
        "vec_ratio": round(float(np.median([fl(r, "aiv_vec_ratio") for r in ours])), 4),
        "scalar_ratio": round(float(np.median([fl(r, "aiv_scalar_ratio") for r in ours])), 4),
        "mte2_ratio": round(float(np.median([fl(r, "aiv_mte2_ratio") for r in ours])), 4),
        "mte3_ratio": round(float(np.median([fl(r, "aiv_mte3_ratio") for r in ours])), 4),
        "vec_us": round(float(np.median([fl(r, "aiv_vec_time(us)") for r in ours])), 2),
        "scalar_us": round(float(np.median([fl(r, "aiv_scalar_time(us)") for r in ours])), 2),
        "mte2_us": round(float(np.median([fl(r, "aiv_mte2_time(us)") for r in ours])), 2),
        "mte3_us": round(float(np.median([fl(r, "aiv_mte3_time(us)") for r in ours])), 2),
    }
    res_file = case_dir / "result.json"
    if res_file.exists():
        res = json.loads(res_file.read_text())
        rec["case"] = res.get("name")
        rec["mode"] = res.get("mode")
        rec["fixture"] = res.get("fixture")
        rec["res"] = res.get("res")
        rec["B"] = res.get("B")
        rec["dynamic"] = res.get("dynamic")
        rec["shadow"] = res.get("shadow")
        rec["oak"] = res.get("oak")
        rec["P"] = res.get("P")
        rec["S"] = res.get("S")
        rec["wall_median_ms"] = res.get("median_ms")
        rec["fps"] = res.get("fps")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases_root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for d in sorted(args.cases_root.iterdir()):
        if d.is_dir() and (d / "msprof_out").exists():
            r = parse_dir(d)
            r.setdefault("case", d.name)
            rows.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    cols = ["case", "mode", "fixture", "res", "B", "dynamic", "shadow", "oak", "S",
            "block_num", "wall_median_ms", "duration_us_median", "fps",
            "vec_ratio", "scalar_ratio", "mte2_ratio", "mte3_ratio"]
    print(",".join(cols))
    for r in rows:
        print(",".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    main()
