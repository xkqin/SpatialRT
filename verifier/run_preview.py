#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author L1/L2 visualization preview: preview_rgb.png, preview_depth.png (and 4x nearest),
preview_stats.json for Mode B dynamic and Mode A dynamic scenes."""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    VARIANT,
    AscendSession,
    array_sha256,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_dense_robot_mesh,
    make_random_capsule,
    make_ring_cams,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    variant_metadata,
    write_json,
)


def write_png(path: Path, rgb_u8: np.ndarray) -> None:
    """Minimal dependency-free RGB8 PNG writer."""
    rgb_u8 = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, c = rgb_u8.shape
    assert c == 3
    raw = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def depth_to_rgb(depth_m: np.ndarray) -> np.ndarray:
    d = np.asarray(depth_m, dtype=np.float32)
    lo, hi = float(np.nanmin(d)), float(np.nanmax(d))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        norm = np.zeros_like(d, dtype=np.float32)
    else:
        norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    # simple blue->cyan->yellow->red gradient
    r = np.clip(1.5 - np.abs(4 * norm - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * norm - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * norm - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255.0 + 0.5).astype(np.uint8)


def save_preview(prefix: Path, arr: np.ndarray):
    rgb = np.clip(arr[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    depth_m = arr[..., 3].astype(np.float32)
    write_png(Path(str(prefix) + "_rgb.png"), rgb)
    write_png(Path(str(prefix) + "_depth.png"), depth_to_rgb(depth_m))
    write_png(Path(str(prefix) + "_rgb_4x.png"), np.repeat(np.repeat(rgb, 4, axis=0), 4, axis=1))
    write_png(Path(str(prefix) + "_depth_4x.png"), np.repeat(np.repeat(depth_to_rgb(depth_m), 4, axis=0), 4, axis=1))
    return {
        "rgb_min": int(rgb.min()), "rgb_mean": round(float(rgb.mean()), 3), "rgb_max": int(rgb.max()),
        "depth_min_m": round(float(np.nanmin(depth_m)), 5),
        "depth_mean_m": round(float(np.nanmean(depth_m)), 5),
        "depth_max_m": round(float(np.nanmax(depth_m)), 5),
        "finite": bool(np.isfinite(arr).all()),
        "shape": list(arr.shape),
        "sha256": array_sha256(arr),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--n-cams", type=int, default=4)
    args = ap.parse_args()
    out_dir = args.out_dir or (Path(__file__).resolve().parent / "results" / f"preview_{VARIANT}")
    out_dir.mkdir(parents=True, exist_ok=True)

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    H = W = int(args.res)
    N = int(args.n_cams)
    ppos, prgb, prad = make_random_capsule(P=42, S=128, seed=2026)
    mesh = make_dense_robot_mesh()
    cams = np.tile(make_ring_cams(8, seed=9), (N // 8 + 1, 1))[:N]
    poses = np.tile(make_varied_poses(8, 12, seed=9), (N // 8 + 1, 1, 1))[:N]
    L = 12
    V, T = len(mesh["v_pos"]), len(mesh["tris"])
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_probes_rgb_for_ascend(prgb) if VARIANT == "current" else prgb)
    d_prad = sess.buf(prad)
    d_cams = sess.buf(cams)
    d_poses = sess.buf(poses)
    d_vpos, d_vnrm, d_vcol = sess.buf(mesh["v_pos"]), sess.buf(mesh["v_nrm"]), sess.buf(mesh["v_col"])
    d_vlnk, d_tris = sess.buf(mesh["v_link"]), sess.buf(mesh["tris"])
    out_b = sess.empty((N, H, W, 4), np.float16)
    pv = sess.empty((max(64, N * V * 32),), np.uint8)
    lf_render(sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
              probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad, poses=d_poses, cams=d_cams,
              out=out_b, V=V, T=T, L=L, W=W, H=H, P=42, S=128, N_cams=N, fov_deg=78.0,
              exp_scale=0.98, shadow_mode=1, mode=1, cams_per_world=1, pv=pv)
    sess.rt.synchronize()
    b = out_b.to_numpy(shape=(N, H, W, 4), dtype=np.float16)
    stats = {"variant": VARIANT, "metadata": variant_metadata(),
             "mode_b_dynamic": save_preview(out_dir / "preview_mode_b", b[0])}

    bg_rgb, bg_dep = make_bg(2, H, W)
    d_bg_rgb, d_bg_dep = sess.buf(bg_rgb), sess.buf(bg_dep)
    d_bgidx = sess.buf(np.arange(N, dtype=np.int32) % 2)
    out_a = sess.empty((N, H, W, 4), np.float16)
    gb_render(sess, v_pos=d_vpos, v_nrm=d_vnrm, v_col=d_vcol, v_link=d_vlnk, tris=d_tris,
              bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=d_poses, cams=d_cams, bg_indices=d_bgidx,
              out=out_a, N_cams=N, V=V, T=T, L=L, W=W, H=H, fov_deg=78.0, exp_scale=0.98,
              mode=1, cams_per_world=1, pv=pv)
    sess.rt.synchronize()
    a = out_a.to_numpy(shape=(N, H, W, 4), dtype=np.float16)
    stats["mode_a_dynamic"] = save_preview(out_dir / "preview_mode_a", a[0])
    write_json(out_dir / "preview_stats.json", stats)
    print(json.dumps(stats, indent=2))
    print(f"Wrote previews -> {out_dir}")


if __name__ == "__main__":
    main()
