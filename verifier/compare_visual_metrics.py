#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare baseline/current visual-metrics arrays: PSNR/MAE, analytic truth,
baseline-vs-current bit-exactness, and compose PNG stills + MP4/GIF videos."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import constant_probe_expected_depth_m, make_bg, write_json


def depth_to_rgb(depth_m: np.ndarray, lo=None, hi=None) -> np.ndarray:
    d = np.asarray(depth_m, dtype=np.float32)
    if lo is None:
        lo = float(np.nanmin(d))
    if hi is None:
        hi = float(np.nanmax(d))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        norm = np.zeros_like(d, dtype=np.float32)
    else:
        norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    # turbo-like via cv2 (BGR -> RGB)
    col = cv2.applyColorMap((norm * 255.0 + 0.5).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(col, cv2.COLOR_BGR2RGB)


def rgb_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr.astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def metrics_pair(ref: np.ndarray, got: np.ndarray) -> dict:
    """ref/got shape (...,4) float16/32 RGBA (RGB 0..1, depth meters)."""
    r8, g8 = rgb_u8(ref[..., :3]), rgb_u8(got[..., :3])
    diff8 = g8.astype(np.int32) - r8.astype(np.int32)
    mse = float(np.mean((diff8.astype(np.float32)) ** 2))
    psnr = "inf" if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))
    dr = ref[..., 3].astype(np.float32)
    dg = got[..., 3].astype(np.float32)
    dd = np.abs(dg - dr)
    bits_eq = bool(np.array_equal(ref.view(np.uint16), got.view(np.uint16)))
    return {
        "bit_exact": bits_eq,
        "fp16_exact_fraction": float(np.mean(ref.view(np.uint16) == got.view(np.uint16))),
        "rgb_psnr_db_8bit": psnr,
        "rgb_mse_8bit": mse,
        "rgb_mae_u8": float(np.mean(np.abs(diff8))),
        "rgb_max_abs_u8": int(np.max(np.abs(diff8))),
        "depth_mae_mm": float(np.mean(dd) * 1000.0),
        "depth_max_abs_mm": float(np.max(dd) * 1000.0),
        "depth_mae_m": float(np.mean(dd)),
        "finite": bool(np.isfinite(ref).all() and np.isfinite(got).all()),
    }


def metrics_vs_truth(ref_rgb_u8: np.ndarray, ref_depth_m: np.ndarray,
                     got: np.ndarray) -> dict:
    g8 = rgb_u8(got[..., :3])
    r8 = np.asarray(ref_rgb_u8, dtype=np.uint8)
    diff8 = g8.astype(np.int32) - r8.astype(np.int32)
    mse = float(np.mean(diff8.astype(np.float32) ** 2))
    psnr = "inf" if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))
    gd = got[..., 3].astype(np.float32)
    rd = np.asarray(ref_depth_m, dtype=np.float32)
    dd = np.abs(gd - rd)
    return {
        "rgb_psnr_db_8bit": psnr,
        "rgb_mse_8bit": mse,
        "rgb_mae_u8": float(np.mean(np.abs(diff8))),
        "rgb_max_abs_u8": int(np.max(np.abs(diff8))),
        "depth_mae_mm": float(np.mean(dd) * 1000.0),
        "depth_max_abs_mm": float(np.max(dd) * 1000.0),
        "depth_mae_m": float(np.mean(dd)),
        "finite": bool(np.isfinite(got).all()),
    }


def label(img_rgb: np.ndarray, text: str) -> np.ndarray:
    out = np.ascontiguousarray(img_rgb.copy())
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose_frame(b: np.ndarray, c: np.ndarray, tag: str) -> np.ndarray:
    """2x2 montage: baseline RGB | current RGB / current depth | abs RGB diff."""
    H, W = c.shape[:2]
    rb, rc = rgb_u8(b[..., :3]), rgb_u8(c[..., :3])
    dep = depth_to_rgb(c[..., 3])
    dd = np.abs(c[..., :3].astype(np.float32) - b[..., :3].astype(np.float32))
    d8 = np.clip(dd * 255.0 * 64.0, 0, 255).astype(np.uint8)  # x64 amplification
    top = np.concatenate([label(rb, f"{tag} baseline RGB"), label(rc, f"{tag} current RGB")], axis=1)
    bot = np.concatenate([label(dep, "current depth"), label(d8, "|RGB diff| x64 (black=0)")], axis=1)
    return np.concatenate([top, bot], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--cur-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.out_dir / "images"
    vid_dir = args.out_dir / "videos"
    img_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    mb = json.loads((args.base_dir / "meta.json").read_text())
    mc = json.loads((args.cur_dir / "meta.json").read_text())
    ab = np.load(args.base_dir / "arrays.npz")
    ac = np.load(args.cur_dir / "arrays.npz")

    report = {
        "reference_definition": (
            "baseline-vs-current pixel comparison (no CUDA golden); synthetic analytic scenes "
            "additionally compared against analytic ground truth (constant radial probe / Mode A bg copy)"
        ),
        "metadata": {"baseline": mb.get("metadata"), "current": mc.get("metadata")},
        "cases": {},
        "videos": {},
    }

    still_rgb_tiles = []
    # ---------------- stills ----------------
    for name, meta in mb["scenes"].items():
        if meta["kind"] not in ("still", "still_analytic"):
            continue
        if name not in ac.files:
            raise KeyError(f"missing {name} in current arrays")
        b = ab[name]; c = ac[name]
        if b.shape != c.shape:
            raise ValueError(f"shape mismatch {name}: {b.shape} vs {c.shape}")
        m = metrics_pair(b, c)
        rec = {"description": meta["desc"], "shape": list(c.shape),
               "baseline_sha256": mb["scenes"][name]["sha256"],
               "current_sha256": mc["scenes"][name]["sha256"],
               "baseline_vs_current": m}
        # analytic truth
        if name == "analytic_constant_probe_mode_b":
            H, W = c.shape[1], c.shape[2]
            exp_rgb = np.broadcast_to(np.array([128, 64, 32], np.uint8), (1, H, W, 3))
            exp_dep = constant_probe_expected_depth_m(H, W, fov_deg=78.0, radial_depth_m=3.2)[None]
            rec["analytic_truth"] = {
                "current_vs_truth": metrics_vs_truth(exp_rgb, exp_dep, c),
                "baseline_vs_truth": metrics_vs_truth(exp_rgb, exp_dep, b),
            }
            # save truth pngs
            Image.fromarray(exp_rgb[0]).save(img_dir / f"{name}_truth_rgb.png")
            Image.fromarray(depth_to_rgb(exp_dep[0])).save(img_dir / f"{name}_truth_depth.png")
        elif name == "analytic_mode_a_bg_copy":
            bg_rgb, bg_dep = make_bg(4, 128, 128)
            idx = np.arange(4, dtype=np.int32) % 4
            exp_rgb = bg_rgb[idx]
            exp_dep = bg_dep[idx] / 100.0
            rec["analytic_truth"] = {
                "current_vs_truth": metrics_vs_truth(exp_rgb, exp_dep, c),
                "baseline_vs_truth": metrics_vs_truth(exp_rgb, exp_dep, b),
            }
            Image.fromarray(exp_rgb[0]).save(img_dir / f"{name}_truth_rgb.png")
            Image.fromarray(depth_to_rgb(exp_dep[0])).save(img_dir / f"{name}_truth_depth.png")
        report["cases"][name] = rec
        # save images (first frame/camera)
        rb, rc = rgb_u8(b[0, ..., :3]), rgb_u8(c[0, ..., :3])
        dep_c = depth_to_rgb(c[0, ..., 3])
        dep_b = depth_to_rgb(b[0, ..., 3])
        Image.fromarray(rb).save(img_dir / f"{name}_baseline_rgb.png")
        Image.fromarray(rc).save(img_dir / f"{name}_current_rgb.png")
        Image.fromarray(dep_c).save(img_dir / f"{name}_current_depth.png")
        Image.fromarray(dep_b).save(img_dir / f"{name}_baseline_depth.png")
        comp = compose_frame(b[0], c[0], name)
        Image.fromarray(comp).save(img_dir / f"{name}_compare.png")
        still_rgb_tiles.append((name, rc))
        print(f"[compare] {name}: bit_exact={m['bit_exact']} rgb_psnr={m['rgb_psnr_db_8bit']} "
              f"rgb_mae_u8={m['rgb_mae_u8']:.4g} depth_mae_mm={m['depth_mae_mm']:.4g}", flush=True)

    # contact sheet of current RGB stills (3 columns, padded)
    if still_rgb_tiles:
        tiles = []
        for name, img in still_rgb_tiles:
            im = img.copy()
            # resize/pad to 160x160 canvas preserving resolution
            canvas = np.zeros((160, 160, 3), np.uint8)
            h, w = im.shape[:2]
            sh, sw = min(160, h), min(160, w)
            canvas[:sh, :sw] = im[:sh, :sw]
            canvas = label(canvas, name[:24])
            tiles.append(canvas)
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(img_dir / "contact_sheet_current_rgb.png")

    # ---------------- videos ----------------
    for name, meta in mb["scenes"].items():
        if meta["kind"] != "video":
            continue
        b = ab[name]; c = ac[name]
        if b.shape != c.shape:
            raise ValueError(f"video shape mismatch {name}")
        per_frame = [metrics_pair(b[i], c[i]) for i in range(b.shape[0])]
        agg = {
            "description": meta["desc"],
            "frames": int(b.shape[0]),
            "shape": list(c.shape),
            "baseline_sha256": mb["scenes"][name]["sha256"],
            "current_sha256": mc["scenes"][name]["sha256"],
            "bit_exact_all_frames": all(x["bit_exact"] for x in per_frame),
            "min_fp16_exact_fraction": min(x["fp16_exact_fraction"] for x in per_frame),
            "rgb_psnr_db_8bit_all": "inf" if all(x["rgb_psnr_db_8bit"] == "inf" for x in per_frame)
                                     else min(float(x["rgb_psnr_db_8bit"]) for x in per_frame if x["rgb_psnr_db_8bit"] != "inf"),
            "rgb_mae_u8_max": max(x["rgb_mae_u8"] for x in per_frame),
            "depth_mae_mm_max": max(x["depth_mae_mm"] for x in per_frame),
            "depth_max_abs_mm": max(x["depth_max_abs_mm"] for x in per_frame),
        }
        report["videos"][name] = agg
        # write mp4 compare montage
        H, W = c.shape[1:3]
        mp4 = vid_dir / f"{name}_compare.mp4"
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (2 * W, 2 * H))
        gif_frames = []
        for i in range(b.shape[0]):
            mont = compose_frame(b[i], c[i], f"{name} f{i:02d}")
            vw.write(cv2.cvtColor(mont, cv2.COLOR_RGB2BGR))
            if i % 2 == 0:
                # current RGB + depth side-by-side for GIF
                rgb_i = rgb_u8(c[i, ..., :3])
                dep_i = depth_to_rgb(c[i, ..., 3])
                gif_frames.append(Image.fromarray(np.concatenate([rgb_i, dep_i], axis=1)))
        vw.release()
        if gif_frames:
            gif_frames[0].save(vid_dir / f"{name}_current.gif", save_all=True,
                               append_images=gif_frames[1:], duration=125, loop=0)
        print(f"[compare] video {name}: frames={b.shape[0]} exact={agg['bit_exact_all_frames']} "
              f"rgb_mae_u8_max={agg['rgb_mae_u8_max']} depth_mae_mm_max={agg['depth_mae_mm_max']}", flush=True)

    write_json(args.out_dir / "visual_metrics.json", report)
    # compact markdown report
    lines = ["# Visual / PSNR / MAE 对拍报告", "",
             f"- Reference: {report['reference_definition']}", "",
             "## Stills", "",
             "| Case | Shape | Baseline==Current | RGB PSNR (8-bit) | RGB MAE (u8) | Depth MAE (mm) | Depth max err (mm) | Analytic truth RGB PSNR / Depth MAE |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for name, rec in report["cases"].items():
        m = rec["baseline_vs_current"]
        tr = ""
        if "analytic_truth" in rec:
            t = rec["analytic_truth"]["current_vs_truth"]
            tr = f"{t['rgb_psnr_db_8bit']} dB / {t['depth_mae_mm']:.4f} mm"
        lines.append(f"| {name} | {rec['shape']} | {m['bit_exact']} | {m['rgb_psnr_db_8bit']} | "
                     f"{m['rgb_mae_u8']:.4g} | {m['depth_mae_mm']:.4g} | {m['depth_max_abs_mm']:.4g} | {tr} |")
    lines += ["", "## Videos", "",
              "| Video | Frames | Bit-exact all frames | RGB PSNR | RGB MAE max | Depth MAE max (mm) | Depth max err (mm) |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for name, rec in report["videos"].items():
        lines.append(f"| {name} | {rec['frames']} | {rec['bit_exact_all_frames']} | {rec['rgb_psnr_db_8bit_all']} | "
                     f"{rec['rgb_mae_u8_max']:.4g} | {rec['depth_mae_mm_max']:.4g} | {rec['depth_max_abs_mm']:.4g} |")
    lines += ["", "## Artifacts", "",
              f"- Stills: `{img_dir}`", f"- Videos: `{vid_dir}`",
              f"- JSON: `{args.out_dir / 'visual_metrics.json'}`", ""]
    (args.out_dir / "VISUAL_VALIDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[compare] wrote {args.out_dir}/visual_metrics.json and VISUAL_VALIDATION_REPORT.md", flush=True)


if __name__ == "__main__":
    main()
