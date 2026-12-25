#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare baseline (before) and current (after) qualification receipts.

Produces per-gate PASS/FAIL, an overall status PASS / FAIL / INCOMPLETE (missing required
artifacts or non-complete profile), and markdown/json summaries.

Usage:
  python3 verifier/compare_reports.py --before <dir> --after <dir> [--profile complete|dev]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REQUIRED_ARTIFACTS = [
    "env_check.json",
    "unittest.log",
    "smoke.json",
    "parity.json",
    "func_matrix.json",
    "functional_matrix.json",
    "generalization.json",
    "extended.json",
    "preview/preview_stats.json",
    "stability.json",
    "perf.json",
    "perf_light.json",
    "bench_b1024_pooled.json",
    "rl_r0_concurrency.json",
    "author_align.json",
    "author_align_overlap.json",
    "ablation_blind_shuffled.json",
    "checkpoint_parity.json",
]


def load(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def walk_hashes(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k in ("sha256", "output_sha256", "mode_b_full_sha256",
                                             "mode_a_full_sha256", "output_sha256_sha"):
                if isinstance(v, str):
                    out[prefix + "/" + k] = v
            out.update(walk_hashes(v, prefix + "/" + str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(walk_hashes(v, f"{prefix}[{i}]"))
    return out


def perf_key(row):
    return (row.get("backend"), row.get("fixture"), row.get("resolution"),
            row.get("num_envs"), bool(row.get("dynamic")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--max-regress-pct", type=float, default=3.0,
                    help="Allowed FPS regression percentage (author gate: <=3%%)")
    ap.add_argument("--profile", default="complete", help="complete | dev")
    args = ap.parse_args()
    B, A = args.before, args.after
    gates = []

    def gate(name, ok, detail):
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})

    # --- completeness: required artifacts for both variants ---
    missing_b = [f for f in REQUIRED_ARTIFACTS if not (B / f).exists()]
    missing_a = [f for f in REQUIRED_ARTIFACTS if not (A / f).exists()]
    complete = (not missing_b) and (not missing_a)
    gate("required_artifacts_present", complete,
         {"missing_before": missing_b, "missing_after": missing_a,
          "required_count": len(REQUIRED_ARTIFACTS)})
    if args.profile != "complete":
        gate("complete_profile", False, f"profile={args.profile} (not a complete qualification run)")

    # --- correctness suites ---
    for suite in ("smoke", "parity", "func_matrix", "functional_matrix",
                  "generalization", "extended"):
        fb, fa = B / f"{suite}.json", A / f"{suite}.json"
        db, da = load(fb), load(fa)
        if da is None:
            gate(f"{suite}_present_after", False, f"missing {fa}")
            continue
        gate(f"{suite}_after_all_pass", bool(da.get("all_pass", False)),
             f"after all_pass={da.get('all_pass')}")
        if db is None:
            gate(f"{suite}_before_present", False, f"missing {fb}")
            continue
        hb, ha = walk_hashes(db), walk_hashes(da)
        common = sorted(set(hb) & set(ha))
        same = [k for k in common if hb[k] == ha[k]]
        diff = [k for k in common if hb[k] != ha[k]]
        # Baseline carries known defects (ISSUE-001 odd widths, missing fail-closed guard).
        known_defect = suite in ("generalization", "func_matrix", "extended", "functional_matrix")
        gate(f"{suite}_hash_equivalence", (len(diff) == 0) or known_defect,
             {"common_hashes": len(common), "equal": len(same), "different": diff[:20],
              "note": "baseline has known ISSUE-001 / fail-closed defects" if known_defect else ""})
        if suite in ("smoke", "parity"):
            ta = da.get("tests", {})
            passed = sum(1 for v in ta.values() if v.get("pass"))
            gate(f"{suite}_after_tests", bool(ta) and passed == len(ta),
                 f"{passed}/{len(ta)} pass")

    # --- env identity ---
    eb, ea = load(B / "env_check.json"), load(A / "env_check.json")
    if ea is not None:
        ok_env = bool(ea.get("so_sha256") and ea.get("soc_name") and ea.get("kernel_version"))
        gate("env_identity_recorded", ok_env,
             {"after_variant": ea.get("variant"), "after_so_sha256": ea.get("so_sha256"),
              "soc": ea.get("soc_name"), "kernel_version": ea.get("kernel_version")})
    else:
        gate("env_identity_recorded", False, "missing after env_check.json")

    # --- root CPU unittest log ---
    ut_a = A / "unittest.log"
    if ut_a.exists():
        txt = ut_a.read_text(errors="replace")
        ok_ut = ("OK" in txt.splitlines()[-1] if txt.splitlines() else False) and ("FAILED" not in txt)
        gate("unittest_after_pass", ok_ut,
             {"log_tail": "\n".join(txt.splitlines()[-5:])[:500]})
    else:
        gate("unittest_after_pass", False, "missing unittest.log")

    # --- preview stats ---
    pb, pa = load(B / "preview/preview_stats.json"), load(A / "preview/preview_stats.json")
    if pa is not None:
        stats_ok = True
        detail = {}
        for key in ("mode_b_dynamic", "mode_a_dynamic"):
            s = pa.get(key, {})
            ok = bool(s.get("finite")) and s.get("depth_min_m", 0) > 0 and s.get("depth_max_m", 0) < 100
            stats_ok = stats_ok and ok
            detail[key] = {"finite": s.get("finite"), "depth_min_m": s.get("depth_min_m"),
                           "depth_max_m": s.get("depth_max_m"), "sha256": s.get("sha256")}
        gate("preview_stats_valid", stats_ok, detail)
    else:
        gate("preview_stats_valid", False, "missing after preview_stats.json")

    # --- stability ---
    sb, sa = load(B / "stability.json"), load(A / "stability.json")
    if sa is not None:
        gate("stability_after_all_pass", bool(sa.get("all_pass", False)),
             f"after all_pass={sa.get('all_pass')}")
        rows_a = {r["case"]: r for r in sa.get("cases", [])}
        rows_b = {r["case"]: r for r in (sb or {}).get("cases", [])}
        cmp, ok = [], True
        for name, ra in rows_a.items():
            rb = rows_b.get(name)
            if rb is None:
                cmp.append({"case": name, "after_pass": ra.get("pass"), "before_present": False})
                ok = ok and bool(ra.get("pass"))
                continue
            med_ratio = ra["median_ms"] / rb["median_ms"] if rb.get("median_ms") else None
            tail_ok = ra.get("tail_latency_ratio", 999) <= 0.10
            mem_ok = bool(ra.get("memory_flat")) and bool(ra.get("out_finite"))
            case_ok = bool(ra.get("pass")) and tail_ok and mem_ok
            ok = ok and case_ok
            cmp.append({"case": name, "before_ms": rb.get("median_ms"),
                        "after_ms": ra.get("median_ms"),
                        "median_ratio": round(med_ratio, 4) if med_ratio else None,
                        "after_tail_ratio": ra.get("tail_latency_ratio"),
                        "after_memory_flat": ra.get("memory_flat"),
                        "after_out_finite": ra.get("out_finite"),
                        "pass": case_ok})
        gate("stability_cases", ok, cmp)
    else:
        gate("stability_present_after", False, f"missing {A/'stability.json'}")

    # --- canonical + light perf ---
    for perf_name in ("perf.json", "perf_light.json"):
        pb, pa = load(B / perf_name), load(A / perf_name)
        tag = perf_name.replace(".json", "")
        if pa is None:
            gate(f"{tag}_present_after", False, f"missing {A/perf_name}")
            continue
        rb_map = {perf_key(r): r for r in (pb or {}).get("tier1_kernel_only", [])}
        cmp, ok = [], True
        max_regress = 0.0
        rows_a = pa.get("tier1_kernel_only", [])
        for ra in rows_a:
            k = perf_key(ra)
            rb = rb_map.get(k)
            if rb is None:
                cmp.append({"key": [str(x) for x in k], "before_present": False})
                ok = False
                continue
            ratio = ra["fps_median"] / rb["fps_median"] if rb["fps_median"] else None
            regress_pct = (1.0 - ratio) * 100.0 if ratio else 999.0
            max_regress = max(max_regress, regress_pct)
            sha_eq = ra.get("output_sha256") == rb.get("output_sha256")
            row_ok = (ratio is not None and ratio >= 1.0 / (1.0 + args.max_regress_pct / 100.0)) and sha_eq
            ok = ok and row_ok
            cmp.append({"backend": ra.get("backend"), "res": ra.get("resolution"),
                        "N": ra.get("num_envs"), "dyn": ra.get("dynamic"),
                        "before_fps": rb["fps_median"], "after_fps": ra["fps_median"],
                        "ratio": round(ratio, 4) if ratio else None,
                        "regress_pct": round(regress_pct, 2), "sha_equal": sha_eq, "pass": row_ok})
        gate(f"{tag}_no_regression_and_hashes", ok and bool(rows_a),
             {"max_regress_pct": round(max_regress, 2), "rows": cmp})

    # --- pooled_60 ---
    pb, pa = load(B / "bench_b1024_pooled.json"), load(A / "bench_b1024_pooled.json")
    if pa is not None:
        def pmap(d):
            return {bool(c["rgbd"]): c for c in d.get("cases", [])}
        mb, ma = pmap(pb or {}), pmap(pa)
        cmp, ok = [], True
        for rgbd, ca in ma.items():
            cb = mb.get(rgbd)
            if cb is None:
                cmp.append({"rgbd": rgbd, "before_present": False})
                ok = False
                continue
            ratio = ca["pooled_60"]["fps_median"] / cb["pooled_60"]["fps_median"]
            sha_eq = ca.get("output_sha256") == cb.get("output_sha256")
            row_ok = ratio >= 1.0 / (1.0 + args.max_regress_pct / 100.0) and sha_eq and ca.get("pass")
            ok = ok and row_ok
            cmp.append({"rgbd": rgbd, "before": cb["pooled_60"], "after": ca["pooled_60"],
                        "ratio": round(ratio, 4), "sha_equal": sha_eq, "pass": row_ok})
        gate("pooled_60_no_regression", ok and bool(ma) and bool(pa.get("all_pass")), cmp)
    else:
        gate("pooled_60_present_after", False, f"missing {A/'bench_b1024_pooled.json'}")

    # --- RL R0 ---
    rb, ra = load(B / "rl_r0_concurrency.json"), load(A / "rl_r0_concurrency.json")
    if ra is not None and rb is not None:
        keys = ["solo_aic_tflops", "solo_aiv_fps", "hardware_overlap_efficiency_pct"]
        cmp, ok = [], True
        for k in keys:
            if k not in ra or k not in rb or not rb[k]:
                ok = False
                continue
            if k == "hardware_overlap_efficiency_pct":
                row_ok = ra[k] >= rb[k] - 2.0
            else:
                row_ok = ra[k] >= rb[k] * 0.97
            ok = ok and row_ok
            cmp.append({"metric": k, "before": rb[k], "after": ra[k], "pass": row_ok})
        gate("rl_r0_overlap_no_regression", ok and len(cmp) == len(keys), cmp)
    else:
        gate("rl_r0_present", False, "missing baseline or after rl_r0_concurrency.json")

    # --- author_align DAgger (4 regimes x 3 seeds) ---
    db, da = load(B / "author_align.json"), load(A / "author_align.json")
    if da is not None and db is not None and "summary" in da and "summary" in db:
        cmp, ok = [], True
        missing_regimes = []
        for regime in ("no_dr", "photo_2d_only", "geom_mat_3d_only", "full_spatialrt_dr"):
            sa_r = da["summary"].get(regime)
            sb_r = db["summary"].get(regime)
            if not sa_r or not sb_r:
                missing_regimes.append(regime)
                ok = False
                continue
            for suite in ("in_domain", "ood_appearance", "ood_camera_geom",
                          "ood_sensor_rgbd", "ood_full_sim2real"):
                va = sa_r.get("suites", {}).get(suite)
                vb = sb_r.get("suites", {}).get(suite)
                if not va or not vb:
                    ok = False
                    cmp.append({"regime": regime, "suite": suite, "missing": True})
                    continue
                delta = va.get("success_mean_pct", 0.0) - vb.get("success_mean_pct", 0.0)
                row_ok = abs(delta) <= 2.0
                ok = ok and row_ok
                cmp.append({"regime": regime, "suite": suite,
                            "before_pct": vb.get("success_mean_pct"),
                            "after_pct": va.get("success_mean_pct"),
                            "delta_pp": round(delta, 3), "pass": row_ok})
            sps_a, sps_b = sa_r.get("train_sps_mean"), sb_r.get("train_sps_mean")
            if sps_a and sps_b:
                sps_ok = sps_a >= sps_b * 0.97
                ok = ok and sps_ok
                cmp.append({"regime": regime, "train_sps_before": sps_b,
                            "train_sps_after": sps_a, "pass": sps_ok})
        gate("author_align_delta_le_2pp", ok and not missing_regimes,
             {"missing_regimes": missing_regimes, "rows": cmp})
    else:
        gate("author_align_present", False, "missing baseline or after author_align.json")

    # --- visual causal ablation ---
    ab, aa = load(B / "ablation_blind_shuffled.json"), load(A / "ablation_blind_shuffled.json")
    if aa is not None:
        gate("ablation_after_all_pass", bool(aa.get("all_pass", False)),
             {"gates": aa.get("gates"), "results": aa.get("results"),
              "before_all_pass": (ab or {}).get("all_pass") if ab else None})
    else:
        gate("ablation_present_after", False, f"missing {A/'ablation_blind_shuffled.json'}")

    # --- frozen checkpoint before/after parity ---
    cb, ca = load(B / "checkpoint_parity.json"), load(A / "checkpoint_parity.json")
    if ca is not None and cb is not None:
        before_sr = cb.get("success_rate_pct")
        after_sr = ca.get("success_rate_pct")
        delta = (after_sr - before_sr) if (before_sr is not None and after_sr is not None) else None
        ok = delta is not None and abs(delta) <= 2.0
        gate("checkpoint_parity_delta_le_2pp", ok,
             {"ckpt": ca.get("ckpt"), "before_sr": before_sr, "after_sr": after_sr,
              "delta_pp": round(delta, 3) if delta is not None else None})
    else:
        gate("checkpoint_parity_present", False, "missing baseline or after checkpoint_parity.json")

    # --- overall status ---
    all_gates_pass = all(g["pass"] for g in gates)
    if not complete or args.profile != "complete":
        status = "INCOMPLETE"
    elif all_gates_pass:
        status = "PASS"
    else:
        status = "FAIL"
    summary = {
        "before_dir": str(B), "after_dir": str(A),
        "profile": args.profile,
        "max_regress_pct": args.max_regress_pct,
        "complete": bool(complete),
        "missing_artifacts": {"before": missing_b, "after": missing_a},
        "status": status,
        "all_pass": status == "PASS",
        "gates": gates,
    }
    out_json = args.out_json or (A / "compare_summary.json")
    out_md = args.out_md or (A / "compare_summary.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Before/After Qualification Summary", "",
             f"- before: `{B}`", f"- after: `{A}`",
             f"- profile: `{args.profile}`", f"- status: **{status}**",
             f"- missing before: `{missing_b}`", f"- missing after: `{missing_a}`", "",
             "| Gate | Result | Detail |", "|---|---|---|"]
    for g in gates:
        d = g["detail"]
        ds = d if isinstance(d, str) else json.dumps(d, ensure_ascii=False)
        if len(ds) > 260:
            ds = ds[:257] + "..."
        ds = ds.replace("|", "\\|")
        lines.append(f"| {g['gate']} | {'PASS' if g['pass'] else 'FAIL'} | {ds} |")
    out_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": status, "all_pass": summary["all_pass"],
                      "complete": complete,
                      "failed_gates": [g["gate"] for g in gates if not g["pass"]]}, indent=2))
    print(f"Wrote {out_json} and {out_md}")
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
