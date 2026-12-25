#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Custom adapter for the author RTX4090 Render Golden suite (render_golden_suite)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER = REPO_ROOT / "verifier"
if str(VERIFIER) not in sys.path:
    sys.path.insert(0, str(VERIFIER))

from common import AscendSession, gb_render, lf_render, pack_probes_rgb_for_ascend  # noqa: E402


class AscendGoldenAdapter:
    name = "ascend_npu"
    supports_mode_a = True

    def __init__(self, device: str = "npu:0") -> None:
        self.device = str(device)
        dev_id = 0
        if ":" in self.device:
            try:
                dev_id = int(self.device.rsplit(":", 1)[1])
            except Exception:
                dev_id = 0
        self.device_id = dev_id
        self.so_path = Path(
            os.environ.get(
                "SPATIALRT_GOLDEN_SO",
                REPO_ROOT / "verifier" / "build_current" / "libspatialrt_ascend910b.so",
            )
        )
        self.sess = AscendSession(so_path=self.so_path, device_id=dev_id)
        self._cap_cache = {}
        self._mesh_cache = {}

    def device_info(self) -> dict:
        return {
            "backend": "ascend_npu",
            "device_name": "Ascend910B2",
            "driver_or_sdk": "CANN 9.3.0.P257",
            "device": self.device,
            "so_path": str(self.so_path),
        }

    def _cap_bufs(self, cap: dict):
        P = int(cap["probes_pos_cm"].shape[0])
        S = int(cap["probes_rad_cm"].shape[2])
        key = (id(cap), P, S)
        ent = self._cap_cache.get(key)
        if ent is None:
            pos = np.ascontiguousarray(cap["probes_pos_cm"], dtype=np.float32)
            rgb = np.ascontiguousarray(cap["probes_rgb_u8"], dtype=np.uint8)
            rad = np.ascontiguousarray(cap["probes_rad_cm"], dtype=np.float32)
            packed = pack_probes_rgb_for_ascend(rgb) if S <= 128 else rgb
            ent = (
                pos, packed, rad,
                self.sess.buf(pos), self.sess.buf(packed), self.sess.buf(rad),
            )
            self._cap_cache[key] = ent
        return S, ent

    def _mesh_bufs(self, mesh: dict | None):
        if mesh is None:
            return 0, 0, 0, None
        V = int(mesh.get("V", len(mesh.get("v_pos", []))))
        T = int(mesh.get("T", len(mesh.get("tris", []))))
        if V == 0 or T == 0:
            return 0, 0, 0, None
        L = int(mesh.get("L", 12))
        key = (id(mesh), V, T, L)
        ent = self._mesh_cache.get(key)
        if ent is None:
            vp = np.ascontiguousarray(mesh["v_pos"], dtype=np.float32)
            vn = np.ascontiguousarray(mesh["v_nrm"], dtype=np.float32)
            vc = np.ascontiguousarray(mesh["v_col"], dtype=np.float32)
            vl = np.ascontiguousarray(mesh["v_link"], dtype=np.int32)
            tr = np.ascontiguousarray(mesh["tris"], dtype=np.int32)
            ent = {
                "V": V, "T": T, "L": L,
                "arrs": (vp, vn, vc, vl, tr),
                "bufs": (self.sess.buf(vp), self.sess.buf(vn), self.sess.buf(vc),
                         self.sess.buf(vl), self.sess.buf(tr)),
            }
            self._mesh_cache[key] = ent
        return V, T, L, ent

    def _alloc_pv(self, N: int, V: int):
        need = max(64, int(N) * max(int(V), 1) * 32)
        return self.sess.empty((need,), np.uint8)

    def render_mode_b(self, cap, mesh, poses_lh_cm_xyzw, cams_lh_cm_deg, W, H,
                      fov_deg=78.0, exp_scale=0.98, shadow_mode=1, cams_per_world=1):
        sess = self.sess
        S, cap_ent = self._cap_bufs(cap)
        P = int(cap["probes_pos_cm"].shape[0])
        N = int(cams_lh_cm_deg.shape[0])
        V, T, L, mesh_ent = self._mesh_bufs(mesh)
        cams = sess.buf(np.ascontiguousarray(cams_lh_cm_deg, dtype=np.float32))
        poses_arr = np.ascontiguousarray(poses_lh_cm_xyzw, dtype=np.float32) if V > 0 else None
        poses = sess.buf(poses_arr) if poses_arr is not None else None
        out = sess.empty((N, H, W, 4), np.float16)
        pv = self._alloc_pv(N, V)
        if mesh_ent is not None:
            vp, vn, vc, vl, tr = mesh_ent["bufs"]
        else:
            vp = vn = vc = vl = tr = None
        lf_render(
            sess, v_pos=vp, v_nrm=vn, v_col=vc, v_link=vl, tris=tr,
            probes_pos=cap_ent[3], probes_rgb=cap_ent[4], probes_rad=cap_ent[5],
            poses=poses, cams=cams, out=out, V=V, T=T, L=L,
            W=int(W), H=int(H), P=P, S=S, N_cams=N,
            fov_deg=float(fov_deg), exp_scale=float(exp_scale),
            shadow_mode=int(shadow_mode), mode=1, cams_per_world=int(cams_per_world), pv=pv,
        )
        sess.rt.synchronize()
        return out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()

    def render_mode_a(self, bg_rgb_u8, bg_dep_cm, bg_indices, mesh,
                      poses_lh_cm_xyzw, cams_lh_cm_deg,
                      fov_deg=78.0, exp_scale=0.98, cams_per_world=1):
        sess = self.sess
        N = int(cams_lh_cm_deg.shape[0])
        V, T, L, mesh_ent = self._mesh_bufs(mesh)
        bg_rgb = sess.buf(np.ascontiguousarray(bg_rgb_u8, dtype=np.uint8))
        bg_dep = sess.buf(np.ascontiguousarray(bg_dep_cm, dtype=np.float32))
        bg_idx = sess.buf(np.ascontiguousarray(bg_indices, dtype=np.int32))
        cams = sess.buf(np.ascontiguousarray(cams_lh_cm_deg, dtype=np.float32))
        poses_arr = np.ascontiguousarray(poses_lh_cm_xyzw, dtype=np.float32) if V > 0 else None
        poses = sess.buf(poses_arr) if poses_arr is not None else None
        H, W = int(bg_rgb_u8.shape[1]), int(bg_rgb_u8.shape[2])
        out = sess.empty((N, H, W, 4), np.float16)
        pv = self._alloc_pv(N, V)
        if mesh_ent is not None:
            vp, vn, vc, vl, tr = mesh_ent["bufs"]
        else:
            vp = vn = vc = vl = tr = None
        gb_render(
            sess, v_pos=vp, v_nrm=vn, v_col=vc, v_link=vl, tris=tr,
            bg_rgb=bg_rgb, bg_depth=bg_dep, poses=poses, cams=cams,
            bg_indices=bg_idx, out=out, N_cams=N, V=V, T=T, L=L,
            W=W, H=H, fov_deg=float(fov_deg), exp_scale=float(exp_scale),
            mode=1, cams_per_world=int(cams_per_world), pv=pv,
        )
        sess.rt.synchronize()
        return out.to_numpy(shape=(N, H, W, 4), dtype=np.float16).copy()

    def bench_mode_b(self, cap, mesh, poses_lh_cm_xyzw, cams_lh_cm_deg,
                     W, H, warmup, iters, fov_deg=78.0, exp_scale=0.98, shadow_mode=1):
        sess = self.sess
        S, cap_ent = self._cap_bufs(cap)
        P = int(cap["probes_pos_cm"].shape[0])
        N = int(cams_lh_cm_deg.shape[0])
        V, T, L, mesh_ent = self._mesh_bufs(mesh)
        cams = sess.buf(np.ascontiguousarray(cams_lh_cm_deg, dtype=np.float32))
        poses_arr = np.ascontiguousarray(poses_lh_cm_xyzw, dtype=np.float32) if V > 0 else None
        poses = sess.buf(poses_arr) if poses_arr is not None else None
        out = sess.empty((N, H, W, 4), np.float16)
        pv = self._alloc_pv(N, V)
        if mesh_ent is not None:
            vp, vn, vc, vl, tr = mesh_ent["bufs"]
        else:
            vp = vn = vc = vl = tr = None

        def call():
            lf_render(sess, v_pos=vp, v_nrm=vn, v_col=vc, v_link=vl, tris=tr,
                      probes_pos=cap_ent[3], probes_rgb=cap_ent[4], probes_rad=cap_ent[5],
                      poses=poses, cams=cams, out=out, V=V, T=T, L=L,
                      W=int(W), H=int(H), P=P, S=S, N_cams=N,
                      fov_deg=float(fov_deg), exp_scale=float(exp_scale),
                      shadow_mode=int(shadow_mode), mode=1, cams_per_world=1, pv=pv)
            sess.rt.synchronize()

        for _ in range(int(warmup)):
            call()
        try:
            free0, _ = sess.rt.mem_info()
        except Exception:
            free0 = None
        times = []
        for _ in range(int(iters)):
            t0 = time.perf_counter()
            call()
            times.append((time.perf_counter() - t0) * 1000.0)
        try:
            free1, _ = sess.rt.mem_info()
        except Exception:
            free1 = None
        last = out.to_numpy(shape=(N, H, W, 4), dtype=np.float16)
        arr = np.asarray(times, dtype=np.float64)
        med = float(np.median(arr))
        return {
            "num_envs": N, "resolution": f"{W}x{H}", "iters": int(iters),
            "median_ms": round(med, 4),
            "p5_ms": round(float(np.percentile(arr, 5)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "min_ms": round(float(np.min(arr)), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "fps_median": round(N / (med * 1e-3), 1) if med > 0 else 0.0,
            "memory_allocated_start": free0,
            "memory_allocated_end": free1,
            "memory_flat": bool(free0 == free1),
            "out_finite": bool(np.isfinite(last).all()),
        }
