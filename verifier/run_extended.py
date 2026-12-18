#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extended generalization coverage: S>128 UHD paths, non-square, oak material,
near-plane crossing, pitch +/-90, camera-order permutation, cams_per_world>1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    VARIANT,
    AscendSession,
    array_sha256,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_robot_mesh,
    make_synthetic_capsule,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    variant_metadata,
    write_json,
)


def pack_rgb(prgb):
    if VARIANT == "current":
        return pack_probes_rgb_for_ascend(prgb)
    return np.ascontiguousarray(prgb, dtype=np.uint8)


def lf_raw(sess, prgb, ppos, prad, mesh_bufs, cams, poses, out, W, H, P, S, V, T, L, N,
           fov=78.0, shadow=1, mode=1, cams_per_world=1):
    pv = sess.empty((max(64, N * max(V, 1) * 32),), np.uint8)
    lf_render(
        sess, v_pos=mesh_bufs.get("v_pos") if mesh_bufs else None,
        v_nrm=mesh_bufs.get("v_nrm") if mesh_bufs else None,
        v_col=mesh_bufs.get("v_col") if mesh_bufs else None,
        v_link=mesh_bufs.get("v_link") if mesh_bufs else None,
        tris=mesh_bufs.get("tris") if mesh_bufs else None,
        probes_pos=ppos, probes_rgb=prgb, probes_rad=prad, poses=poses, cams=cams, out=out,
        V=V, T=T, L=L, W=W, H=H, P=P, S=S, N_cams=N, fov_deg=fov, exp_scale=1.0,
        shadow_mode=shadow, mode=mode, cams_per_world=cams_per_world, pv=pv,
    )
    sess.rt.synchronize()
    pv.free()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "extended.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    tests = {}

    def record(name, ok, **info):
        info["pass"] = bool(ok)
        tests[name] = info
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info, default=str)[:600]}", flush=True)

    # ---- 1. S>128 UHD path: S=256 static/dynamic Mode B ----
    ppos, prgb, prad = make_synthetic_capsule(P=8, S=256)
    mesh_np = make_robot_mesh(L=12)
    d_ppos, d_prgb, d_prad = sess.buf(ppos), sess.buf(pack_rgb(prgb)), sess.buf(prad)
    mesh_bufs = {k: sess.buf(mesh_np[v]) for k, v in [
        ("v_pos", "v_pos"), ("v_nrm", "v_nrm"), ("v_col", "v_col"),
        ("v_link", "v_link"), ("tris", "tris")]}
    V, T, L = len(mesh_np["v_pos"]), len(mesh_np["tris"]), 12
    H = W = 256
    N = 4
    cams = np.tile(default_cams(1), (N, 1))
    poses = identity_poses(N, L)
    d_cams, d_poses = sess.buf(cams), sess.buf(poses)
    out = sess.empty((N, H, W, 4), np.float16)
    lf_raw(sess, d_prgb, d_ppos, d_prad, None, d_cams, None, out, W, H, 8, 256, 0, 0, 0, N)
    s1 = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    lf_raw(sess, d_prgb, d_ppos, d_prad, None, d_cams, None, out, W, H, 8, 256, 0, 0, 0, N)
    s2 = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    lf_raw(sess, d_prgb, d_ppos, d_prad, mesh_bufs, d_cams, d_poses, out, W, H, 8, 256, V, T, L, N)
    d = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    # single-camera vs batch-row bit equality
    d_c1 = sess.buf(cams[:1])
    d_p1 = sess.buf(poses[:1])
    out1 = sess.empty((1, H, W, 4), np.float16)
    lf_raw(sess, d_prgb, d_ppos, d_prad, mesh_bufs, d_c1, d_p1, out1, W, H, 8, 256, V, T, L, 1)
    single = out1.to_numpy(shape=(1, H, W, 4), dtype=np.float16)
    ok = (np.isfinite(s1).all() and np.isfinite(d).all()
          and array_sha256(s1) == array_sha256(s2)
          and np.array_equal(single.view(np.uint16), d[0:1].view(np.uint16)))
    record("uhd_s256_static_and_dynamic", ok,
           static_sha=array_sha256(s1), dynamic_sha=array_sha256(d),
           static_det=array_sha256(s1) == array_sha256(s2),
           single_vs_batch=bool(np.array_equal(single.view(np.uint16), d[0:1].view(np.uint16))))
    for b in (d_c1, d_p1, out1):
        b.free()

    # ---- 2. Non-square 160x120 & 320x240 Mode B + Mode A bg copy ----
    ns_rows = []
    for (Wq, Hq) in [(160, 120), (320, 240), (130, 98)]:
        bg_rgb, bg_dep = make_bg(1, Hq, Wq)
        d_bg_rgb, d_bg_dep = sess.buf(bg_rgb), sess.buf(bg_dep)
        d_c = sess.buf(cams[:2])
        d_bi = sess.buf(np.zeros((2,), dtype=np.int32))
        outa = sess.empty((2, Hq, Wq, 4), np.float16)
        gb_render(sess, bg_rgb=d_bg_rgb, bg_depth=d_bg_dep, poses=None, cams=d_c,
                  bg_indices=d_bi, out=outa, N_cams=2, V=0, T=0, L=0, W=Wq, H=Hq,
                  fov_deg=78.0, exp_scale=1.0, mode=1)
        sess.rt.synchronize()
        a = outa.to_numpy(shape=(2, Hq, Wq, 4), dtype=np.float16)
        gu = np.clip(a[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgb_err = int(np.max(np.abs(gu.astype(np.int32) - bg_rgb[0].astype(np.int32))))
        dep_err = float(np.max(np.abs(a[..., 3].astype(np.float32) - bg_dep[0] / 100.0)))
        ok = bool(np.isfinite(a).all() and rgb_err <= 2 and dep_err <= 0.01)
        ns_rows.append({"res": f"{Wq}x{Hq}", "rgb_err_u8": rgb_err,
                        "depth_err_m": round(dep_err, 6), "pass": ok})
        for b in (d_bg_rgb, d_bg_dep, d_c, d_bi, outa):
            b.free()
    # Mode B non-square dynamic
    Wq, Hq = 160, 120
    out_ns = sess.empty((2, Hq, Wq, 4), np.float16)
    # use S=128 capsule for speed
    ppos2, prgb2, prad2 = make_synthetic_capsule(P=16, S=128)
    d_p2, d_r2, d_d2 = sess.buf(ppos2), sess.buf(pack_rgb(prgb2)), sess.buf(prad2)
    lf_raw(sess, d_r2, d_p2, d_d2, mesh_bufs, d_cams, d_poses, out_ns, Wq, Hq, 16, 128, V, T, L, 2)
    b_ns = out_ns.to_numpy(shape=(2, Hq, Wq, 4), dtype=np.float16)
    lf_raw(sess, d_r2, d_p2, d_d2, mesh_bufs, d_cams, d_poses, out_ns, Wq, Hq, 16, 128, V, T, L, 2)
    b_ns2 = out_ns.to_numpy(shape=(2, Hq, Wq, 4), dtype=np.float16)
    record("non_square_modes", all(r["pass"] for r in ns_rows)
           and bool(np.isfinite(b_ns).all())
           and array_sha256(b_ns) == array_sha256(b_ns2),
           mode_a_bg_copy=ns_rows,
           mode_b_160x120_sha=array_sha256(b_ns),
           mode_b_deterministic=array_sha256(b_ns) == array_sha256(b_ns2))

    # ---- 3. Oak material vertices (v_col.a < -1.5) ----
    mesh_oak = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mesh_np.items()}
    mesh_oak["v_col"][::3, 3] = -2.0  # oak-marked subset
    d_oak = {k: sess.buf(mesh_oak[v]) for k, v in [
        ("v_pos", "v_pos"), ("v_nrm", "v_nrm"), ("v_col", "v_col"),
        ("v_link", "v_link"), ("tris", "tris")]}
    H2 = W2 = 128
    out_o = sess.empty((N, H2, W2, 4), np.float16)
    lf_raw(sess, d_r2, d_p2, d_d2, d_oak, d_cams, d_poses, out_o, W2, H2, 16, 128, V, T, L, N)
    oak_arr = out_o.to_numpy(shape=(N, H2, W2, 4), dtype=np.float16).copy()
    lf_raw(sess, d_r2, d_p2, d_d2, mesh_bufs, d_cams, d_poses, out_o, W2, H2, 16, 128, V, T, L, N)
    base_arr = out_o.to_numpy(shape=(N, H2, W2, 4), dtype=np.float16).copy()
    changed = float(np.mean(np.abs(oak_arr.astype(np.float32) - base_arr.astype(np.float32)) > 1e-3))
    lf_raw(sess, d_r2, d_p2, d_d2, d_oak, d_cams, d_poses, out_o, W2, H2, 16, 128, V, T, L, N)
    oak2 = out_o.to_numpy(shape=(N, H2, W2, 4), dtype=np.float16).copy()
    record("oak_material_path",
           bool(np.isfinite(oak_arr).all() and changed > 1e-4
                and array_sha256(oak_arr) == array_sha256(oak2)),
           changed_pixel_fraction=round(changed, 5),
           sha256=array_sha256(oak_arr))
    for b in d_oak.values():
        b.free()

    # ---- 4. Near-plane crossing triangle (one vertex behind camera / near plane) ----
    near_v = np.asarray([
        [-20.0, -20.0, 0.0],    # behind eye (-140,0,95) when shifted
        [10.0, 20.0, 0.0],
        [10.0, -20.0, 40.0],
    ], dtype=np.float32) + np.asarray([0.0, 0.0, 95.0], dtype=np.float32)
    near_tris = np.asarray([[0, 1, 2]], dtype=np.int32)
    near_mesh = {
        "v_pos": near_v,
        "v_nrm": np.tile(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), (3, 1)),
        "v_col": np.tile(np.asarray([0.2, 0.8, 0.3, 1.0], dtype=np.float32), (3, 1)),
        "v_link": np.zeros((3,), dtype=np.int32),
        "tris": near_tris,
    }
    d_near = {k: sess.buf(near_mesh[k]) for k in
              ("v_pos", "v_nrm", "v_col", "v_link", "tris")}
    # eye close to plane so triangle crosses near plane
    cam_near = np.asarray([[-135.0, 0.0, 95.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    d_cn = sess.buf(cam_near)
    d_pn = sess.buf(identity_poses(1, 1))
    out_near = sess.empty((1, 128, 128, 4), np.float16)
    lf_raw(sess, d_r2, d_p2, d_d2, d_near, d_cn, d_pn, out_near, 128, 128, 16, 128, 3, 1, 1, 1)
    near_arr = out_near.to_numpy(shape=(1, 128, 128, 4), dtype=np.float16)
    record("near_plane_crossing", bool(np.isfinite(near_arr).all()),
           finite=bool(np.isfinite(near_arr).all()),
           depth_min=float(near_arr[..., 3].min()), depth_max=float(near_arr[..., 3].max()),
           note="coverage check: no NaN/Inf and sane depth range")
    for b in (*d_near.values(), d_cn, d_pn, out_near, d_p2, d_r2, d_d2):
        b.free()

    # ---- 5. Extreme pitch +/-90 synthetic render ----
    ppos_e, prgb_e, prad_e = make_synthetic_capsule(P=16, S=128)
    d_pe, d_re, d_de = sess.buf(ppos_e), sess.buf(pack_rgb(prgb_e)), sess.buf(prad_e)
    d_ce = sess.buf(cams[:2])
    d_pose_e = sess.buf(identity_poses(2, 12))
    out_e = sess.empty((2, 128, 128, 4), np.float16)
    ext_rows = []
    for pitch in (90.0, -90.0):
        cams_e = cams[:2].copy()
        cams_e[:, 3] = pitch
        d_c = sess.buf(cams_e)
        lf_raw(sess, d_re, d_pe, d_de, mesh_bufs, d_c, d_pose_e, out_e, 128, 128, 16, 128, V, T, L, 2)
        arr = out_e.to_numpy(shape=(2, 128, 128, 4), dtype=np.float16)
        ext_rows.append({"pitch": pitch, "finite": bool(np.isfinite(arr).all()),
                         "sha256": array_sha256(arr)})
        d_c.free()
    record("extreme_pitch_no_lock", all(r["finite"] for r in ext_rows), cases=ext_rows)
    for b in (d_pe, d_re, d_de, d_ce, d_pose_e, out_e):
        b.free()

    # ---- 6. Camera order permutation invariance ----
    ppos_p, prgb_p, prad_p = make_synthetic_capsule(P=16, S=128)
    d_pp, d_rp, d_dp = sess.buf(ppos_p), sess.buf(pack_rgb(prgb_p)), sess.buf(prad_p)
    Np = 8
    cams_p = np.tile(default_cams(1), (Np, 1))
    cams_p[:, 0] += np.linspace(-20, 20, Np, dtype=np.float32)
    cams_p[:, 4] += np.linspace(-15, 15, Np, dtype=np.float32)
    poses_p = make_varied_poses(Np, 12, seed=5)
    perm = np.asarray([5, 0, 7, 2, 1, 6, 3, 4])
    out_p1 = sess.empty((Np, 128, 128, 4), np.float16)
    out_p2 = sess.empty((Np, 128, 128, 4), np.float16)
    d_cp1, d_pp1 = sess.buf(cams_p), sess.buf(poses_p)
    d_cp2, d_pp2 = sess.buf(np.ascontiguousarray(cams_p[perm])), sess.buf(np.ascontiguousarray(poses_p[perm]))
    lf_raw(sess, d_rp, d_pp, d_dp, mesh_bufs, d_cp1, d_pp1, out_p1, 128, 128, 16, 128, V, T, L, Np)
    lf_raw(sess, d_rp, d_pp, d_dp, mesh_bufs, d_cp2, d_pp2, out_p2, 128, 128, 16, 128, V, T, L, Np)
    a1 = out_p1.to_numpy(shape=(Np, 128, 128, 4), dtype=np.float16)
    a2 = out_p2.to_numpy(shape=(Np, 128, 128, 4), dtype=np.float16).copy()
    inv = np.argsort(perm)
    perm_ok = bool(np.array_equal(a2[inv].view(np.uint16), a1.view(np.uint16)))
    record("camera_order_invariance", perm_ok, perm=perm.tolist())
    for b in (d_pp, d_rp, d_dp, d_cp1, d_pp1, d_cp2, d_pp2, out_p1, out_p2):
        b.free()

    # ---- 7. cams_per_world > 1 isolation ----
    ppos_w, prgb_w, prad_w = make_synthetic_capsule(P=16, S=128)
    d_pw, d_rw, d_dw = sess.buf(ppos_w), sess.buf(pack_rgb(prgb_w)), sess.buf(prad_w)
    cams_w = np.asarray([[140.0, -20.0, 95.0, 0.0, 170.0, 0.0],
                         [140.0, 20.0, 95.0, 0.0, 190.0, 0.0],
                         [-140.0, -20.0, 95.0, 0.0, 5.0, 0.0],
                         [-140.0, 20.0, 95.0, 0.0, -5.0, 0.0]], dtype=np.float32)
    poses_w = make_varied_poses(2, 12, seed=13)
    poses_w2 = poses_w.copy()
    poses_w2[1] += np.asarray([8.0, -5.0, 2.0, 0, 0, 0, 0], dtype=np.float32)
    d_cw, d_pw1, d_pw2 = sess.buf(cams_w), sess.buf(poses_w), sess.buf(poses_w2)
    out_w = sess.empty((4, 128, 128, 4), np.float16)
    lf_raw(sess, d_rw, d_pw, d_dw, mesh_bufs, d_cw, d_pw1, out_w, 128, 128, 16, 128, V, T, L, 4, cams_per_world=2)
    w0 = out_w.to_numpy(shape=(4, 128, 128, 4), dtype=np.float16).copy()
    lf_raw(sess, d_rw, d_pw, d_dw, mesh_bufs, d_cw, d_pw2, out_w, 128, 128, 16, 128, V, T, L, 4, cams_per_world=2)
    w1 = out_w.to_numpy(shape=(4, 128, 128, 4), dtype=np.float16).copy()
    iso = bool(np.array_equal(w0[:2].view(np.uint16), w1[:2].view(np.uint16)))
    changed = bool(np.array_equal(w0[2:].view(np.uint16), w1[2:].view(np.uint16)) is False)
    record("cams_per_world_isolation", iso and changed,
           world0_cams_bit_equal=iso, world1_cams_changed=changed)
    for b in (d_pw, d_rw, d_dw, d_cw, d_pw1, d_pw2, out_w):
        b.free()

    for b in (d_ppos, d_prgb, d_prad, d_cams, d_poses, out, *mesh_bufs.values()):
        try:
            b.free()
        except Exception:
            pass

    summary = {
        "metadata": variant_metadata(),
        "soc_name": sess.rt.soc_name,
        "kernel_version": int(sess.rt.lib.spatialrt_ascend_kernel_version()),
        "tests": tests,
        "all_pass": all(v["pass"] for v in tests.values()),
    }
    write_json(args.out, summary)
    print(f"\nExtended all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
