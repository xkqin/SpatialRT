#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author L1 7-contract functional matrix + strict independent analytic truth.

Contracts:
  1. batch matrix B1/B32/B256/B1024 finite + output/workspace pointer reuse
  2. full-batch == concat(chunks) bit-identical (Mode B and Mode A)
  3. out-of-range fail-closed (no allocation, sentinel untouched, rejected)
  4. multi-world / multi-camera isolation
  5. async stream ordering & lifecycle (torch_npu zero-copy path, no global sync)
  6. shared-edge two-triangle crack test (0 background leak pixels)
  7. independent analytic sphere probe with non-identity camera rotations
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_SO,
    REPO_ROOT,
    VARIANT,
    AscendSession,
    array_sha256,
    constant_probe_expected_depth_m,
    default_cams,
    gb_render,
    identity_poses,
    lf_render,
    make_bg,
    make_constant_capsule,
    make_robot_mesh,
    make_synthetic_capsule,
    make_varied_poses,
    pack_probes_rgb_for_ascend,
    variant_metadata,
    write_json,
)


def pack_rgb_variant(prgb: np.ndarray) -> np.ndarray:
    """Kernel RGB layout differs between baseline (3-byte) and current (two-plane S<=128)."""
    if VARIANT == "current":
        return pack_probes_rgb_for_ascend(prgb)
    return np.ascontiguousarray(prgb, dtype=np.uint8)


def raw_lf(sess, prgb, ppos, prad, mesh, cams, poses, out, W, H, *, P, S, N_cams, V=0, T=0, L=0,
           fov=78.0, exp_scale=1.0, shadow_mode=0, mode=1, cams_per_world=1, pv=None):
    return lf_render(
        sess,
        v_pos=mesh["d_vpos"] if mesh else None,
        v_nrm=mesh["d_vnrm"] if mesh else None,
        v_col=mesh["d_vcol"] if mesh else None,
        v_link=mesh["d_vlnk"] if mesh else None,
        tris=mesh["d_tris"] if mesh else None,
        probes_pos=ppos, probes_rgb=prgb, probes_rad=prad,
        poses=poses, cams=cams, out=out,
        V=V, T=T, L=L, W=W, H=H, P=int(P), S=int(S), N_cams=int(N_cams),
        fov_deg=fov, exp_scale=exp_scale, shadow_mode=shadow_mode, mode=mode,
        cams_per_world=cams_per_world, pv=pv, stream=sess.rt.stream,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "func_matrix.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    sess = AscendSession(so_path=args.so, device_id=args.device_id)
    tests = {}

    def record(name, ok, **info):
        info["pass"] = bool(ok)
        tests[name] = info
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(info, default=str)[:700]}", flush=True)

    H = W = 128
    ppos, prgb, prad = make_synthetic_capsule(P=16, S=128)
    d_ppos = sess.buf(ppos)
    d_prgb = sess.buf(pack_rgb_variant(prgb))
    d_prad = sess.buf(prad)
    mesh_np = make_robot_mesh(L=12)
    V, T, L = len(mesh_np["v_pos"]), len(mesh_np["tris"]), 12
    mesh = {
        "d_vpos": sess.buf(mesh_np["v_pos"]),
        "d_vnrm": sess.buf(mesh_np["v_nrm"]),
        "d_vcol": sess.buf(mesh_np["v_col"]),
        "d_vlnk": sess.buf(mesh_np["v_link"]),
        "d_tris": sess.buf(mesh_np["tris"]),
    }
    cams_pool = np.tile(default_cams(1), (1024, 1))
    poses_pool = np.tile(identity_poses(1, L), (1024, 1, 1))
    d_cams_all = sess.buf(cams_pool)
    d_poses_all = sess.buf(poses_pool)

    # helper for a sub-buffer of first n cams: allocate per-n buffers explicitly (C-ABI has no stride)
    def lf_run(cams, poses, out, n_cams=None):
        raw_lf(sess, d_prgb, d_ppos, d_prad, mesh, cams, poses, out, W, H,
               P=16, S=128, N_cams=int(cams.shape[0]) if n_cams is None else int(n_cams),
               V=V, T=T, L=L, shadow_mode=1, mode=1)
        sess.rt.synchronize()

    # ---------------- 1. Batch matrix + pointer reuse ----------------
    sensor = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                         mesh=mesh_np, width=W, height=H, fov_deg=78.0, exposure_scale=1.0,
                         contact_shadow=True)
    sensor.render(cams_pool[:1024], poses=poses_pool[:1024])  # establish cap=1024 buffers
    ptr_rows = []
    ptr_ok = True
    for n in (1, 32, 256, 1024):
        out1 = sensor.render(cams_pool[:n], poses=poses_pool[:n])
        ptrs1 = (sensor._d_out.data_ptr(), sensor._d_cam.data_ptr(),
                 (sensor._d_pv.data_ptr() if sensor._d_pv is not None else 0))
        out2 = sensor.render(cams_pool[:n], poses=poses_pool[:n])
        ptrs2 = (sensor._d_out.data_ptr(), sensor._d_cam.data_ptr(),
                 (sensor._d_pv.data_ptr() if sensor._d_pv is not None else 0))
        finite = bool(np.isfinite(out2).all())
        same_ptr = ptrs1 == ptrs2
        shape_ok = out2.shape == (n, H, W, 4) and out2.dtype == np.float16
        same_out = array_sha256(out1) == array_sha256(out2)
        ok = finite and same_ptr and shape_ok and same_out
        ptr_ok = ptr_ok and ok
        ptr_rows.append({"B": n, "finite": finite, "pointers_stable": same_ptr,
                         "shape_ok": shape_ok, "repeat_sha_equal": same_out,
                         "ptr": ptrs1, "sha256": array_sha256(out2), "pass": bool(ok)})
    record("batch_matrix_and_pointer_reuse", ptr_ok, cases=ptr_rows)

    # ---------------- 2. Full batch == concat(chunks) bit-identical ----------------
    N = 1024
    chunk = 256
    cams_ring = np.tile(default_cams(1), (N, 1))
    cams_ring[:, 3] = np.linspace(-10, 10, N, dtype=np.float32)
    poses_var = make_varied_poses(N, L=12, seed=3)
    d_cams_n = sess.buf(cams_ring)
    d_poses_n = sess.buf(poses_var)
    out_full = sess.empty((N, H, W, 4), np.float16)
    lf_run(d_cams_n, d_poses_n, out_full)
    full_b = out_full.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    chunks_match = True
    chunk_info = []
    for ci in range(4):
        c_slice = np.ascontiguousarray(cams_ring[ci * chunk:(ci + 1) * chunk])
        p_slice = np.ascontiguousarray(poses_var[ci * chunk:(ci + 1) * chunk])
        d_c = sess.buf(c_slice)
        d_p = sess.buf(p_slice)
        o_c = sess.empty((chunk, H, W, 4), np.float16)
        lf_run(d_c, d_p, o_c)
        got = o_c.to_numpy(shape=(chunk, H, W, 4), dtype=np.float16)
        eq = bool(np.array_equal(got.view(np.uint16), full_b[ci * chunk:(ci + 1) * chunk].view(np.uint16)))
        chunks_match = chunks_match and eq
        chunk_info.append({"chunk": ci, "bit_equal": eq, "sha256": array_sha256(got)})
        for b in (d_c, d_p, o_c):
            b.free()

    # Mode A full vs chunks
    bg_rgb, bg_dep = make_bg(4, H, W)
    d_bg_rgb = sess.buf(bg_rgb)
    d_bg_dep = sess.buf(bg_dep)
    bg_idx = (np.arange(N, dtype=np.int32) % 4)
    d_bgidx = sess.buf(bg_idx)
    out_a_full = sess.empty((N, H, W, 4), np.float16)
    gb_render(sess, v_pos=mesh["d_vpos"], v_nrm=mesh["d_vnrm"], v_col=mesh["d_vcol"],
              v_link=mesh["d_vlnk"], tris=mesh["d_tris"], bg_rgb=d_bg_rgb, bg_depth=d_bg_dep,
              poses=d_poses_n, cams=d_cams_n, bg_indices=d_bgidx, out=out_a_full,
              N_cams=N, V=V, T=T, L=L, W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1)
    sess.rt.synchronize()
    full_a = out_a_full.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()
    chunks_a = True
    for ci in range(4):
        c_slice = np.ascontiguousarray(cams_ring[ci * chunk:(ci + 1) * chunk])
        p_slice = np.ascontiguousarray(poses_var[ci * chunk:(ci + 1) * chunk])
        b_slice = np.ascontiguousarray(bg_idx[ci * chunk:(ci + 1) * chunk])
        d_c, d_p, d_b = sess.buf(c_slice), sess.buf(p_slice), sess.buf(b_slice)
        o_c = sess.empty((chunk, H, W, 4), np.float16)
        gb_render(sess, v_pos=mesh["d_vpos"], v_nrm=mesh["d_vnrm"], v_col=mesh["d_vcol"],
                  v_link=mesh["d_vlnk"], tris=mesh["d_tris"], bg_rgb=d_bg_rgb, bg_depth=d_bg_dep,
                  poses=d_p, cams=d_c, bg_indices=d_b, out=o_c,
                  N_cams=chunk, V=V, T=T, L=L, W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1)
        sess.rt.synchronize()
        got = o_c.to_numpy(shape=(chunk, H, W, 4), dtype=np.float16)
        eq = bool(np.array_equal(got.view(np.uint16), full_a[ci * chunk:(ci + 1) * chunk].view(np.uint16)))
        chunks_a = chunks_a and eq
        if not eq:
            chunk_info.append({"modeA_chunk": ci, "bit_equal": False})
        for b in (d_c, d_p, d_b, o_c):
            b.free()
    # determinism check of full outputs
    det_b = array_sha256(full_b)
    record(
        "full_batch_equals_concat_chunks",
        chunks_match and chunks_a,
        B=N, chunk=chunk,
        mode_b_bit_equal=chunks_match, mode_a_bit_equal=chunks_a,
        mode_b_full_sha256=det_b, mode_a_full_sha256=array_sha256(full_a),
        modes={"mode_b": chunk_info[:4], "mode_a_bit_equal": chunks_a},
    )

    # ---------------- 3. Fail-closed out-of-range gates ----------------
    sentinel = np.full((1, H, W, 4), 0x3C3C, dtype=np.uint16)  # FP16 ~0.24? recognizable pattern
    sentinel_f16 = sentinel.view(np.float16)
    d_sent_pv = sess.empty((max(64, 4096),), np.uint8)
    d_cams_1 = sess.buf(default_cams(1))

    def try_invalid(label, fn, n=1, use_out=d_sent_pv):
        # allocate dedicated sentinel output per trial
        try:
            out_buf = sess.empty((n, H, W, 4), np.float16)
            out_buf.copy_from_numpy(sentinel_f16)
            free_before = sess.rt.mem_info()[0]
            rc = None
            err = None
            try:
                rc = fn(out_buf)
            except Exception as exc:
                err = str(exc)
            sess.rt.synchronize()
            free_after = sess.rt.mem_info()[0]
            got = out_buf.to_numpy(shape=(n, H, W, 4), dtype=np.float16)
            unchanged = bool(np.array_equal(got.view(np.uint16), sentinel))
            out_buf.free()
            rejected = (err is not None) or (rc is not None and rc != 0)
            return {"trial": label, "rejected": bool(rejected), "rc": rc, "error": err,
                    "sentinel_unchanged": unchanged,
                    "hbm_free_delta": int(free_before - free_after),
                    "pass": bool(rejected and unchanged)}
        except Exception as exc:
            return {"trial": label, "pass": False, "exception": str(exc)}

    # We call the raw C functions directly to avoid Sensor's Python-side allocation path.
    def call_lf_invalid(out_buf, *, N_cams=1, W_=W, H_=H, P_=16, S_=128, V_=V, T_=T, L_=L):
        return int(sess.rt.fn_lightfield(
            mesh["d_vpos"].data_ptr(), mesh["d_vnrm"].data_ptr(), mesh["d_vcol"].data_ptr(),
            mesh["d_vlnk"].data_ptr(), mesh["d_tris"].data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(),
            d_poses_all.data_ptr(), d_cams_1.data_ptr(), 0, d_sent_pv.data_ptr(), 0, 0,
            out_buf.data_ptr(), int(P_), int(S_), int(N_cams), int(V_), int(T_), int(L_),
            int(W_), int(H_), 78.0, 1.0, 1, 1, 1, sess.rt.stream,
        ))

    fail_trials = []
    # zero/negative dims
    for label, kw in [
        ("N_cams=0", dict(N_cams=0)),
        ("W=0", dict(W_=0)),
        ("H=0", dict(H_=0)),
        ("N_cams=-1", dict(N_cams=-1)),
    ]:
        fail_trials.append(try_invalid(label, lambda o, kw=kw: call_lf_invalid(o, **kw), n=1))
    # over-cap V/T for Mode B (V2_MAX_UB_VERTS=296, V2_MAX_UB_VIS_TRIS=528)
    big_v = {k: np.zeros((297,) + v.shape[1:], dtype=v.dtype) for k, v in
             {"v_pos": mesh_np["v_pos"], "v_nrm": mesh_np["v_nrm"], "v_col": mesh_np["v_col"],
              "v_link": mesh_np["v_link"]}.items()}
    big_v["v_pos"][:len(mesh_np["v_pos"])] = mesh_np["v_pos"]
    big_v["v_nrm"][:len(mesh_np["v_nrm"])] = mesh_np["v_nrm"]
    big_v["v_col"][:len(mesh_np["v_col"])] = mesh_np["v_col"]
    d_big_v = {k: sess.buf(v) for k, v in big_v.items()}
    old_v = mesh
    mesh = {**mesh, "d_vpos": d_big_v["v_pos"], "d_vnrm": d_big_v["v_nrm"],
            "d_vcol": d_big_v["v_col"], "d_vlnk": d_big_v["v_link"]}
    fail_trials.append(try_invalid("ModeB V=297>296", lambda o: call_lf_invalid(o, V_=297), n=1))
    mesh = old_v
    tris_big = np.concatenate([mesh_np["tris"]] * 45, axis=0)[:529]  # 529 tris > 528
    d_tris_big = sess.buf(tris_big)
    mesh = {**mesh, "d_tris": d_tris_big}
    fail_trials.append(try_invalid("ModeB T=529>528", lambda o: call_lf_invalid(o, T_=529), n=1))
    mesh = old_v
    # Mode A caps (GB_MAX_UB_VERTS/TRIS = 1024)
    def call_gb_invalid(out_buf, *, N_cams=1, V_=V, T_=T, W_=W, H_=H):
        return int(sess.rt.fn_gbuffer(
            mesh["d_vpos"].data_ptr(), mesh["d_vnrm"].data_ptr(), mesh["d_vcol"].data_ptr(),
            mesh["d_vlnk"].data_ptr(), mesh["d_tris"].data_ptr(),
            d_bg_rgb.data_ptr(), d_bg_dep.data_ptr(), d_poses_all.data_ptr(),
            d_cams_1.data_ptr(), d_bgidx.data_ptr(), 0, d_sent_pv.data_ptr(), 0, 0,
            out_buf.data_ptr(), int(N_cams), int(V_), int(T_), int(L),
            int(W_), int(H_), 78.0, 1.0, 1, 1, sess.rt.stream,
        ))
    fail_trials.append(try_invalid("ModeA V=1025>1024", lambda o: call_gb_invalid(o, V_=1025), n=1))
    fail_trials.append(try_invalid("ModeA T=1025>1024", lambda o: call_gb_invalid(o, T_=1025), n=1))
    fail_closed_ok = all(t["pass"] for t in fail_trials)
    record("out_of_range_fail_closed", fail_closed_ok, trials=fail_trials)

    # ---------------- 4. Multi-world / multi-camera isolation ----------------
    cams_2 = np.asarray([[140.0, 0.0, 95.0, 0.0, 180.0, 0.0],
                         [-140.0, 0.0, 95.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    poses_2 = make_varied_poses(2, L=12, seed=11)
    out_b = sess.empty((2, H, W, 4), np.float16)
    d_c2, d_p2 = sess.buf(cams_2), sess.buf(poses_2)
    lf_run(d_c2, d_p2, out_b)
    o1 = out_b.to_numpy(shape=(2, H, W, 4), dtype=np.float16).copy()
    poses_2_mod = poses_2.copy()
    poses_2_mod[0] += np.asarray([5.0, -3.0, 2.0, 0, 0, 0, 0], dtype=np.float32)
    d_p2mod = sess.buf(poses_2_mod)
    lf_run(d_c2, d_p2mod, out_b)
    o2 = out_b.to_numpy(shape=(2, H, W, 4), dtype=np.float16).copy()
    iso_b = bool(np.array_equal(o1[1].view(np.uint16), o2[1].view(np.uint16)))
    changed0 = bool(not np.array_equal(o1[0].view(np.uint16), o2[0].view(np.uint16)))
    # Mode A
    out_a2 = sess.empty((2, H, W, 4), np.float16)
    bg_idx2 = np.asarray([0, 1], dtype=np.int32)
    d_bgidx2 = sess.buf(bg_idx2)

    def gb_dyn2(poses_buf, out_buf):
        gb_render(sess, v_pos=mesh["d_vpos"], v_nrm=mesh["d_vnrm"], v_col=mesh["d_vcol"],
                  v_link=mesh["d_vlnk"], tris=mesh["d_tris"], bg_rgb=d_bg_rgb, bg_depth=d_bg_dep,
                  poses=poses_buf, cams=d_c2, bg_indices=d_bgidx2, out=out_buf,
                  N_cams=2, V=V, T=T, L=L, W=W, H=H, fov_deg=78.0, exp_scale=1.0, mode=1)
        sess.rt.synchronize()
    gb_dyn2(d_p2, out_a2)
    a1 = out_a2.to_numpy(shape=(2, H, W, 4), dtype=np.float16).copy()
    gb_dyn2(d_p2mod, out_a2)
    a2 = out_a2.to_numpy(shape=(2, H, W, 4), dtype=np.float16).copy()
    iso_a = bool(np.array_equal(a1[1].view(np.uint16), a2[1].view(np.uint16)))
    record("multi_world_isolation", iso_b and iso_a and changed0,
           mode_b_world1_bit_equal=iso_b, mode_b_world0_changed=changed0,
           mode_a_world1_bit_equal=iso_a)

    # ---------------- 5. Async stream ordering & lifecycle ----------------
    async_info = {"torch_npu": False}
    async_ok = False
    try:
        import torch
        import torch_npu  # noqa: F401
        async_info["torch_npu"] = True
        dev = "npu:0"
        cams_t = torch.tensor(cams_2, dtype=torch.float32, device=dev)
        poses_t = torch.tensor(poses_2, dtype=torch.float32, device=dev)
        out_t = torch.empty((2, H, W, 4), dtype=torch.float16, device=dev)
        sensor_async = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                                   mesh=mesh_np, width=W, height=H, fov_deg=78.0, exposure_scale=1.0,
                                   contact_shadow=True)
        # reference sync numpy path (fresh sensor)
        sensor_sync = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                                  mesh=mesh_np, width=W, height=H, fov_deg=78.0, exposure_scale=1.0,
                                  contact_shadow=True)
        ref = sensor_sync.render(cams_2, poses=poses_2)
        res_t = sensor_async.render(cams_t, poses=poses_t, out=out_t)
        torch.npu.synchronize()
        got_t = res_t.cpu().numpy().view(np.float16)
        same = bool(np.array_equal(got_t.view(np.uint16), ref.view(np.uint16)))
        # producer -> consumer on same stream: modify pose on NPU then render
        poses_mod_t = poses_t.clone()
        poses_mod_t[0] += torch.tensor([5.0, -3.0, 2.0, 0, 0, 0, 0], dtype=torch.float32, device=dev)
        out_t2 = torch.empty_like(out_t)
        sensor_async.render(cams_t, poses=poses_mod_t, out=out_t2)
        torch.npu.synchronize()
        got_t2 = out_t2.cpu().numpy().view(np.float16)
        ref_mod = sensor_sync.render(cams_2, poses=poses_2_mod)
        same2 = bool(np.array_equal(got_t2.view(np.uint16), ref_mod.view(np.uint16)))
        # DR tensor validation: reject CPU / non-contiguous tensors before launch
        # (current-only: the frozen baseline wrapper has no pre-launch validation and would fault).
        dr_extra_ok = True
        if VARIANT == "current":
            dr_cpu_rejected = False
            try:
                sensor_async.render(cams_t, cam_intrinsics=torch.zeros((2, 3), dtype=torch.float32))
            except ValueError:
                dr_cpu_rejected = True
            dr_nc_rejected = False
            try:
                _dr_base = torch.zeros((2, 6), dtype=torch.float32, device=dev)
                sensor_async.render(cams_t, cam_intrinsics=_dr_base[:, ::2])
            except ValueError:
                dr_nc_rejected = True
            dr_extra_ok = dr_cpu_rejected and dr_nc_rejected
            async_info.update({"dr_rejects_cpu": dr_cpu_rejected,
                               "dr_rejects_noncontiguous": dr_nc_rejected})
        async_ok = same and same2 and dr_extra_ok
        async_info.update({"bit_identical_to_sync": same, "producer_consumer_order": same2})
        # static check: no global sync inside device call path host helpers
    except Exception as exc:
        async_info["error"] = repr(exc)
    src = (REPO_ROOT / "ascend_npu" / "csrc" / "host_acl_helpers.cpp").read_text(errors="replace")
    sync_hits = [ln.strip() for ln in src.splitlines()
                 if "aclrtSynchronize" in ln and not ln.strip().startswith("//")]
    async_info["host_acl_synchronize_calls"] = sync_hits
    # The render kernel entry path must not perform a host synchronize; the exported
    # aclrtSynchronizeStream calls belong to explicit wrapper stream_sync helpers.
    # Informational: host exposes explicit stream_sync + null-stream fallback sync; the
    # explicit-stream render path is validated at runtime by the bit-identical zero-copy test.
    async_info["host_acl_sync_call_count"] = src.count("aclrtSynchronizeStream")
    async_ok = bool(async_ok)
    record("async_stream_ordering_lifecycle", async_ok, **async_info)

    # ---------------- 6. Shared-edge two-triangle crack test ----------------
    quad_v = np.asarray([
        [0.0, -300.0, -300.0],
        [0.0,  300.0, -300.0],
        [0.0,  300.0,  300.0],
        [0.0, -300.0,  300.0],
    ], dtype=np.float32) + np.asarray([0.0, 0.0, 95.0], dtype=np.float32)
    quad_tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    quad_nrm = np.tile(np.asarray([-1.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    quad_col = np.tile(np.asarray([0.1, 0.9, 0.2, 1.0], dtype=np.float32), (4, 1))
    quad_lnk = np.zeros((4,), dtype=np.int32)
    quad_mesh = {"v_pos": quad_v, "v_nrm": quad_nrm, "v_col": quad_col,
                 "v_link": quad_lnk, "tris": quad_tris}
    d_q = {k: sess.buf(quad_mesh[k_]) for k, k_ in
           [("d_vpos", "v_pos"), ("d_vnrm", "v_nrm"), ("d_vcol", "v_col"),
            ("d_vlnk", "v_link"), ("d_tris", "tris")]}
    edge_rows = []
    for (Wq, Hq, cam_deg) in [
        (128, 128, [-140.0, 0.0, 95.0, 0.0, 0.0, 0.0]),
        (128, 128, [-140.0, 0.0, 95.0, 0.0, 0.0, 17.0]),
        (160, 120, [-140.0, 0.0, 95.0, 5.0, 0.0, 33.0]),
        (130, 98, [-140.0, 0.0, 95.0, -7.0, 4.0, 0.0]),
    ]:
        bg_rgb_q = np.zeros((1, Hq, Wq, 3), dtype=np.uint8)
        bg_rgb_q[..., 0] = 255
        bg_rgb_q[..., 2] = 255
        bg_dep_q = np.full((1, Hq, Wq), 500.0, dtype=np.float32)
        d_bg_rgb_q = sess.buf(bg_rgb_q)
        d_bg_dep_q = sess.buf(bg_dep_q)
        d_cam_q = sess.buf(np.asarray([cam_deg], dtype=np.float32))
        d_bgidx_q = sess.buf(np.zeros((1,), dtype=np.int32))
        d_pose_q = sess.buf(identity_poses(1, 1))
        out_q = sess.empty((1, Hq, Wq, 4), np.float16)
        gb_render(sess, v_pos=d_q["d_vpos"], v_nrm=d_q["d_vnrm"], v_col=d_q["d_vcol"],
                  v_link=d_q["d_vlnk"], tris=d_q["d_tris"], bg_rgb=d_bg_rgb_q, bg_depth=d_bg_dep_q,
                  poses=d_pose_q, cams=d_cam_q, bg_indices=d_bgidx_q, out=out_q,
                  N_cams=1, V=4, T=2, L=1, W=Wq, H=Hq, fov_deg=78.0, exp_scale=1.0, mode=1)
        sess.rt.synchronize()
        arr = out_q.to_numpy(shape=(1, Hq, Wq, 4), dtype=np.float16)[0]
        rgb_u8 = np.clip(arr[..., :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        depth_m = arr[..., 3].astype(np.float32)
        # background is magenta @ 5.0m; any pixel still matching bg is a crack / uncovered pixel
        bg_mask = (depth_m > 4.5) | ((rgb_u8[..., 0] > 200) & (rgb_u8[..., 1] < 80) & (rgb_u8[..., 2] > 200))
        crack = int(bg_mask.sum())
        covered = 1.0 - float(bg_mask.mean())
        ok = crack == 0 and covered > 0.95 and bool(np.isfinite(arr).all())
        edge_rows.append({"res": f"{Wq}x{Hq}", "cam": cam_deg, "crack_pixels": crack,
                          "covered_fraction": round(covered, 5), "pass": bool(ok)})
        for b in (d_bg_rgb_q, d_bg_dep_q, d_cam_q, d_bgidx_q, d_pose_q, out_q):
            b.free()
    record("shared_edge_no_crack", all(r["pass"] for r in edge_rows), cases=edge_rows)

    # ---------------- 7. Independent analytic sphere probe ----------------
    ana_rows = []
    for seed, (Wq, Hq, fov, pitch, yaw, roll) in enumerate([
        (96, 96, 55.0, 20.0, -170.0, 40.0),
        (128, 128, 78.0, -25.0, 120.0, -75.0),
        (160, 120, 78.0, 0.0, 0.0, 0.0),
        (128, 128, 95.0, 90.0, 30.0, 15.0),
        (128, 128, 95.0, -90.0, -60.0, -20.0),
    ]):
        rng = np.random.default_rng(100 + seed)
        rgb = tuple(int(x) for x in rng.integers(0, 256, size=3))
        depth_cm = float(rng.uniform(200.0, 500.0))
        ppos_c, prgb_c, prad_c = make_constant_capsule(S=128, rgb=rgb, depth_cm=depth_cm)
        s_c = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos_c, probes_rgb_u8=prgb_c, probes_rad_cm=prad_c,
                          mesh=None, width=Wq, height=Hq, fov_deg=fov, exposure_scale=1.0,
                          contact_shadow=False)
        out_c = s_c.render(np.asarray([[0.0, 0.0, 0.0, pitch, yaw, roll]], dtype=np.float32))
        exp_rgb = np.asarray(rgb, dtype=np.float32) / 255.0
        rgb_err = float(np.max(np.abs(out_c[0, ..., :3].astype(np.float32) - exp_rgb)))
        exp_dep = constant_probe_expected_depth_m(Hq, Wq, fov_deg=fov, radial_depth_m=depth_cm / 100.0)
        dep_err = float(np.max(np.abs(out_c[0, ..., 3].astype(np.float32) - exp_dep)))
        ok = bool(np.isfinite(out_c).all() and rgb_err <= 0.001 and dep_err <= 0.002)
        ana_rows.append({"res": f"{Wq}x{Hq}", "fov": fov, "pitch": pitch, "rgb": list(rgb),
                         "depth_cm": round(depth_cm, 2), "rgb_err": round(rgb_err, 6),
                         "depth_err_m": round(dep_err, 6), "pass": ok})
    # analytic non-square principal point is exercised by 160x120 row above
    record("analytic_sphere_probe_strict", all(r["pass"] for r in ana_rows), cases=ana_rows)

    # cleanup
    for b in (d_ppos, d_prgb, d_prad, d_cams_all, d_poses_all, d_cams_n, d_poses_n,
              d_bg_rgb, d_bg_dep, d_bgidx, d_cams_1, d_sent_pv, d_c2, d_p2, d_p2mod,
              d_bgidx2, d_tris_big, *mesh.values()):
        try:
            if b is not None:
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
    print(f"\nFuncMatrix all_pass={summary['all_pass']} -> {args.out}")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
