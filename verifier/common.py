# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the SpatialRT Ascend verifier (fixtures, metrics, C-ABI wrappers)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VERIFIER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFIER_DIR.parent
ASCEND_DIR = REPO_ROOT / "ascend_npu"
BUILD_DIR = ASCEND_DIR / "build"

# Variant selection: SPATIALRT_VARIANT=baseline|current picks verifier/build_<variant>/
# produced by verifier/build_variant.sh. Falls back to inherit ascend_npu/build.
VARIANT = os.environ.get("SPATIALRT_VARIANT", "current").strip().lower()
if VARIANT not in ("baseline", "current"):
    VARIANT = "current"
VARIANT_DIR = VERIFIER_DIR / f"build_{VARIANT}"
VARIANT_PY_DIR = (
    VARIANT_DIR if (VARIANT_DIR / "spatialrt_ascend.py").exists() else ASCEND_DIR
)
_env_so = os.environ.get("SPATIALRT_ASCEND_SO")
if _env_so and Path(_env_so).exists():
    DEFAULT_SO = Path(_env_so)
elif (VARIANT_DIR / "libspatialrt_ascend910b.so").exists():
    DEFAULT_SO = VARIANT_DIR / "libspatialrt_ascend910b.so"
else:
    DEFAULT_SO = BUILD_DIR / "libspatialrt_ascend910b.so"


def ensure_paths() -> None:
    # Insert base paths first, then variant wrapper dir last (so it ends up at sys.path[0]).
    for p in (str(ASCEND_DIR), str(ASCEND_DIR / "benchmarks"), str(VERIFIER_DIR), str(VARIANT_PY_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def git_info() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(
                ["git", "-c", "safe.directory=*", *args],
                cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception as exc:
            return f"<error: {exc}>"
    return {
        "git_head": _run(["rev-parse", "HEAD"]),
        "git_branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_status_porcelain": _run(["status", "--porcelain"]).splitlines()[:200],
        "git_diff_stat": _run(["diff", "--stat", "HEAD"]),
    }


def build_receipt(variant: str | None = None) -> dict | None:
    v = variant or VARIANT
    p = VERIFIER_DIR / f"build_{v}" / "build_receipt.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def variant_metadata() -> dict:
    so = Path(DEFAULT_SO)
    lib_dir = so.parent / "lib"
    py = VARIANT_PY_DIR / "spatialrt_ascend.py"
    return {
        "variant": VARIANT,
        "so_path": str(so),
        "so_sha256": sha256_file(so) if so.exists() else None,
        "device_lib_sha256": {
            name: (sha256_file(lib_dir / name) if (lib_dir / name).exists() else None)
            for name in ("libspatialrt_ascend910b_lf.so", "libspatialrt_ascend910b_gb.so")
        },
        "python_wrapper": str(py),
        "python_wrapper_sha256": sha256_file(py) if py.exists() else None,
        "build_receipt": build_receipt(),
        **git_info(),
    }


class AclEventTimer:
    """Device-event timing via libascendcl (no host sync inside the timed region)."""

    def __init__(self, rt):
        import ctypes

        self._ct = ctypes
        self.acl = rt.acl
        self.acl.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.acl.aclrtCreateEvent.restype = ctypes.c_int
        self.acl.aclrtDestroyEvent.argtypes = [ctypes.c_void_p]
        self.acl.aclrtDestroyEvent.restype = ctypes.c_int
        self.acl.aclrtRecordEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.acl.aclrtRecordEvent.restype = ctypes.c_int
        self.acl.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        self.acl.aclrtSynchronizeEvent.restype = ctypes.c_int
        self.acl.aclrtEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.acl.aclrtEventElapsedTime.restype = ctypes.c_int
        self._events = []

    def _new_event(self):
        ev = self._ct.c_void_p()
        rc = self.acl.aclrtCreateEvent(self._ct.byref(ev))
        if rc != 0:
            raise RuntimeError(f"aclrtCreateEvent failed rc={rc}")
        self._events.append(ev)
        return ev

    def time_ms(self, fn, stream_ptr, repeats=1, warmup=0) -> float:
        """Run fn() `warmup` times, then time `repeats` sequential launches; return total ms."""
        for _ in range(warmup):
            fn()
        start = self._new_event()
        end = self._new_event()
        rc = self.acl.aclrtRecordEvent(start, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"aclrtRecordEvent(start) rc={rc}")
        for _ in range(repeats):
            fn()
        rc = self.acl.aclrtRecordEvent(end, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"aclrtRecordEvent(end) rc={rc}")
        rc = self.acl.aclrtSynchronizeEvent(end)
        if rc != 0:
            raise RuntimeError(f"aclrtSynchronizeEvent rc={rc}")
        ms = self._ct.c_float()
        rc = self.acl.aclrtEventElapsedTime(self._ct.byref(ms), start, end)
        if rc != 0:
            raise RuntimeError(f"aclrtEventElapsedTime rc={rc}")
        return float(ms.value)

    def close(self):
        for ev in self._events:
            try:
                self.acl.aclrtDestroyEvent(ev)
            except Exception:
                pass
        self._events.clear()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


def compute_rgb_metrics(ref_u8: np.ndarray, tst_u8: np.ndarray) -> dict:
    diff = np.abs(ref_u8.astype(np.float32) - tst_u8.astype(np.float32))
    mse = float(np.mean(diff ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return {
        "psnr_db": round(psnr, 3),
        "mae_u8": round(float(np.mean(diff)), 4),
        "max_abs_err_u8": int(np.max(diff)),
        "exact_0_ulp_pct": round(float(np.mean(diff == 0) * 100.0), 3),
        "within_1_u8_pct": round(float(np.mean(diff <= 1.0) * 100.0), 3),
        "within_2_u8_pct": round(float(np.mean(diff <= 2.0) * 100.0), 3),
    }


def compute_rgbd_f16_metrics(ref_f16: np.ndarray, tst_f16: np.ndarray) -> dict:
    ref = ref_f16.astype(np.float32)
    tst = tst_f16.astype(np.float32)
    ref_rgb_u8 = np.clip(ref[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    tst_rgb_u8 = np.clip(tst[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    m = compute_rgb_metrics(ref_rgb_u8, tst_rgb_u8)

    d_ref = ref[..., 3]
    d_tst = tst[..., 3]
    d_diff_m = np.abs(d_ref - d_tst)
    valid = (d_ref > 0.01) & (d_ref < 50.0) & (d_tst > 0.01) & (d_tst < 50.0)
    mae_mm = float(np.mean(d_diff_m[valid]) * 1000.0) if np.any(valid) else 0.0
    p99_mm = float(np.percentile(d_diff_m[valid] * 1000.0, 99.0)) if np.any(valid) else 0.0
    max_mm = float(np.max(d_diff_m[valid]) * 1000.0) if np.any(valid) else 0.0
    exact_f16_bits_pct = float(
        np.mean(ref_f16.view(np.uint16) == tst_f16.view(np.uint16)) * 100.0
    )
    m.update({
        "depth_mae_mm": round(mae_mm, 4),
        "depth_p99_err_mm": round(p99_mm, 4),
        "depth_max_err_mm": round(max_mm, 4),
        "exact_fp16_bit_match_pct": round(exact_f16_bits_pct, 3),
    })
    return m


# ---------------------------------------------------------------------------
# Deterministic fixtures
# ---------------------------------------------------------------------------

def make_synthetic_capsule(P: int = 16, S: int = 128, seed: int = 2026):
    rng = np.random.default_rng(seed)
    ang = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    ppos = np.stack(
        [120.0 * np.cos(ang), 120.0 * np.sin(ang), np.full(P, 110.0)], axis=1
    ).astype(np.float32)
    prgb = rng.integers(40, 220, size=(P, 6, S, S, 3), dtype=np.uint8)
    prad = np.full((P, 6, S, S), 320.0, dtype=np.float32)
    return ppos, prgb, prad


def make_constant_capsule(S: int = 128, rgb=(128, 64, 32), depth_cm: float = 320.0):
    """Single probe at the world origin with constant radiance/depth.

    With the camera also at the origin, every output pixel must equal the
    constant RGB and depth (after cm->m and u8->f16 conversion).
    """
    ppos = np.zeros((1, 3), dtype=np.float32)
    prgb = np.zeros((1, 6, S, S, 3), dtype=np.uint8)
    prgb[...] = np.asarray(rgb, dtype=np.uint8)
    prad = np.full((1, 6, S, S), float(depth_cm), dtype=np.float32)
    return ppos, prgb, prad


def constant_probe_expected_depth_m(H: int, W: int, fov_deg: float = 78.0, radial_depth_m: float = 3.2):
    """Metric Z-depth (ray distance * cos angle) for a constant radial sphere around the eye."""
    focal = 0.5 * float(W) / math.tan(0.5 * math.radians(fov_deg))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rx = (xx + 0.5 - 0.5 * W) / focal
    ry = (0.5 * H - (yy + 0.5)) / focal
    cos = 1.0 / np.sqrt(1.0 + rx * rx + ry * ry)
    return radial_depth_m * cos


def make_robot_mesh(L: int = 12, seed: int = 2026) -> dict:
    """12-link box-chain articulated robot matching the Ascend benchmark fixture."""
    rng = np.random.default_rng(seed)
    vs, ns, cs, ls, ts = [], [], [], [], []
    v_off = 0
    for lid in range(L):
        hx, hy, hz = 8.0, 6.0, 14.0
        v = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32)
        f = np.array([
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5], [2, 7, 3], [2, 6, 7],
            [1, 6, 2], [1, 5, 6], [3, 4, 0], [3, 7, 4],
        ], dtype=np.int32) + v_off
        n = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        col_base = np.array(
            [[0.25 + 0.02 * (lid % 4), 0.62 - 0.03 * (lid % 3), 0.92 - 0.02 * (lid % 5), 0.25]],
            dtype=np.float32,
        )
        c = np.tile(col_base, (8, 1))
        vs.append(v)
        ns.append(n)
        cs.append(c)
        ls.append(np.full((8,), lid, dtype=np.int32))
        ts.append(f)
        v_off += 8
    return {
        "v_pos": np.concatenate(vs).astype(np.float32),
        "v_nrm": np.concatenate(ns).astype(np.float32),
        "v_col": np.concatenate(cs).astype(np.float32),
        "v_link": np.concatenate(ls).astype(np.int32),
        "tris": np.concatenate(ts).astype(np.int32),
        "L": L,
    }


def make_ring_cams(n: int, radius: float = 180.0, seed: int = 0) -> np.ndarray:
    """Varied look-at cameras on a ring around the scene (tests camera generality)."""
    rng = np.random.default_rng(seed)
    cams = np.zeros((n, 6), dtype=np.float32)
    target = np.array([0.0, 0.0, 40.0], dtype=np.float64)
    for i in range(n):
        ang = 2.0 * np.pi * i / max(n, 1)
        eye = np.array([
            radius * np.cos(ang),
            radius * np.sin(ang),
            90.0 + 35.0 * np.sin(2.0 * ang) + 8.0 * rng.uniform(-1, 1),
        ])
        d = target - eye
        d /= np.linalg.norm(d)
        yaw = float(np.degrees(np.arctan2(d[1], d[0])))
        pitch = float(np.degrees(np.arcsin(np.clip(d[2], -1.0, 1.0))))
        cams[i] = [eye[0], eye[1], eye[2], pitch, yaw, 0.0]
    return cams


def make_varied_poses(n_worlds: int, L: int = 12, seed: int = 0) -> np.ndarray:
    """Varied per-world joint poses (small rotations + translations)."""
    rng = np.random.default_rng(seed)
    poses = np.zeros((n_worlds, L, 7), dtype=np.float32)
    for w in range(n_worlds):
        for l in range(L):
            a = 0.15 * np.sin(0.5 * w + 0.3 * l) + 0.05 * rng.uniform(-1, 1)
            poses[w, l, 0] = 6.0 * np.sin(0.7 * w + 0.4 * l) + 2.0 * rng.uniform(-1, 1)
            poses[w, l, 1] = 6.0 * np.cos(0.5 * w + 0.3 * l) + 2.0 * rng.uniform(-1, 1)
            poses[w, l, 2] = 3.0 * np.sin(0.3 * w + 0.5 * l)
            poses[w, l, 3] = 0.0
            poses[w, l, 4] = 0.0
            poses[w, l, 5] = float(np.sin(a / 2.0))
            poses[w, l, 6] = float(np.cos(a / 2.0))
    return poses


def make_dense_robot_mesh(L: int = 12, seg: int = 7, rings: int = 4, seed: int = 2026) -> dict:
    """Near-limit articulated mesh (276 verts / 504 tris with seg=7, rings=4 x 12 links)."""
    rng = np.random.default_rng(seed)
    vs, ns, cs, ls, ts = [], [], [], [], []
    v_off = 0
    for lid in range(L):
        center = np.array([0.0, 0.0, 15.0 + 7.0 * lid], dtype=np.float32)
        verts = []
        # top pole
        verts.append([0.0, 0.0, 5.0])
        for r in range(1, rings):
            phi = np.pi * r / rings
            for s in range(seg):
                th = 2.0 * np.pi * s / seg
                verts.append([
                    5.0 * np.sin(phi) * np.cos(th),
                    5.0 * np.sin(phi) * np.sin(th),
                    5.0 * np.cos(phi),
                ])
        verts.append([0.0, 0.0, -5.0])
        v = np.asarray(verts, dtype=np.float32) + center[None, :]
        tris = []
        # top fan
        for s in range(seg):
            tris.append([0, 1 + s, 1 + (s + 1) % seg])
        # middle quads
        for r in range(rings - 2):
            base0 = 1 + r * seg
            base1 = 1 + (r + 1) * seg
            for s in range(seg):
                a = base0 + s
                b = base0 + (s + 1) % seg
                c = base1 + s
                d = base1 + (s + 1) % seg
                tris.append([a, c, b])
                tris.append([b, c, d])
        # bottom fan
        last = 1 + (rings - 2) * seg
        for s in range(seg):
            tris.append([len(verts) - 1, last + (s + 1) % seg, last + s])
        f = np.asarray(tris, dtype=np.int32) + v_off
        n = (v - center[None, :]) / np.maximum(np.linalg.norm(v - center[None, :], axis=1, keepdims=True), 1e-6)
        col = np.array([[0.3 + 0.03 * (lid % 4), 0.55, 0.85 - 0.02 * (lid % 5), 0.3]], dtype=np.float32)
        c = np.tile(col, (len(v), 1))
        vs.append(v)
        ns.append(n)
        cs.append(c)
        ls.append(np.full((len(v),), lid, dtype=np.int32))
        ts.append(f)
        v_off += len(v)
    return {
        "v_pos": np.concatenate(vs).astype(np.float32),
        "v_nrm": np.concatenate(ns).astype(np.float32),
        "v_col": np.concatenate(cs).astype(np.float32),
        "v_link": np.concatenate(ls).astype(np.int32),
        "tris": np.concatenate(ts).astype(np.int32),
        "L": L,
    }


def make_random_capsule(P: int, S: int = 128, seed: int = 0):
    """Randomized capsule with spatially varying (not constant) radial depth."""
    rng = np.random.default_rng(seed)
    if P == 1:
        ppos = np.zeros((1, 3), dtype=np.float32)
    else:
        ang = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
        ppos = np.stack(
            [120.0 * np.cos(ang), 120.0 * np.sin(ang), np.full(P, 110.0) + 10.0 * np.sin(3 * ang)],
            axis=1,
        ).astype(np.float32)
    prgb = rng.integers(20, 240, size=(P, 6, S, S, 3), dtype=np.uint8)
    base = rng.uniform(220.0, 520.0, size=(P, 6, 1, 1)).astype(np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    wave = 18.0 * np.sin(xx / max(S - 1, 1) * 2.0 * np.pi) * np.cos(yy / max(S - 1, 1) * 2.0 * np.pi)
    prad = np.clip(base + wave[None, None, :, :], 120.0, 800.0).astype(np.float32)
    return ppos, prgb, prad


def pack_probes_rgb_for_ascend(prgb: np.ndarray) -> np.ndarray:
    """Match SplitSpaceAscendSensor S<=128 padded two-plane uint16 RGB layout for raw C-ABI calls.

    Keep the padding formula in sync with `pack_probes_rgb_two_plane` in
    ascend_npu/spatialrt_ascend.py and `rgb_two_plane_plane_elems` in the kernel.
    """
    if prgb.ndim == 5 and prgb.shape[-1] == 3 and prgb.shape[2] <= 128:
        P, faces, S = int(prgb.shape[0]), int(prgb.shape[1]), int(prgb.shape[2])
        s2 = S * S
        plane = (s2 + 15) & ~15
        u = np.asarray(prgb, dtype=np.uint16)
        lo = (u[..., 0] | (u[..., 1] << 8)).astype(np.uint16)
        hi = u[..., 2].astype(np.uint16)
        out = np.zeros((P, faces, 2 * plane), dtype=np.uint16)
        out[:, :, :s2] = lo.reshape(P, faces, s2)
        out[:, :, plane:plane + s2] = hi.reshape(P, faces, s2)
        return out
    return prgb


def make_quad_two_triangles_mesh(
    half_extent_cm: float = 60.0,
    x_cm: float = 100.0,
    color=(0.0, 1.0, 0.0),
):
    """Two triangles sharing a diagonal, facing a camera at the origin looking +X."""
    h = float(half_extent_cm)
    x = float(x_cm)
    v_pos = np.asarray([
        [x, -h, -h],
        [x,  h, -h],
        [x,  h,  h],
        [x, -h,  h],
    ], dtype=np.float32)
    v_nrm = np.tile(np.asarray([-1.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    v_col = np.tile(np.asarray([float(color[0]), float(color[1]), float(color[2]), 1.0], dtype=np.float32), (4, 1))
    v_link = np.zeros((4,), dtype=np.int32)
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return {
        "v_pos": v_pos, "v_nrm": v_nrm, "v_col": v_col,
        "v_link": v_link, "tris": tris, "L": 1,
    }


def make_bg(N_bg: int, H: int, W: int):
    """Deterministic G-buffer background for Mode A (RGB u8 + depth cm)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.stack(
        [xx * 255.0 / max(W - 1, 1), yy * 255.0 / max(H - 1, 1), (xx + yy) % 256],
        axis=-1,
    )
    rgb = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    rgb = np.tile(rgb[None], (N_bg, 1, 1, 1))
    dep = 200.0 + 100.0 * ((xx + yy) % 8) / 7.0
    dep = np.tile(dep[None].astype(np.float32), (N_bg, 1, 1))
    return rgb, dep


# ---------------------------------------------------------------------------
# Ascend session and C-ABI wrappers
# ---------------------------------------------------------------------------

class AscendSession:
    def __init__(self, so_path: Path | None = None, device_id: int = 0):
        ensure_paths()
        from spatialrt_ascend import AscendRuntime, NpuBuffer, SplitSpaceAscendSensor

        self.so_path = Path(so_path) if so_path is not None else DEFAULT_SO
        self.rt = AscendRuntime(so_path=self.so_path, device_id=int(device_id))
        self.NpuBuffer = NpuBuffer
        self.Sensor = SplitSpaceAscendSensor

    def buf(self, arr: np.ndarray):
        return self.NpuBuffer(self.rt, np.ascontiguousarray(arr))

    def empty(self, shape: tuple, dtype):
        return self.NpuBuffer(self.rt, shape=shape, dtype=dtype)


def _ptr(b):
    return 0 if b is None else int(b.data_ptr())


def lf_render(
    sess: AscendSession,
    *,
    v_pos=None, v_nrm=None, v_col=None, v_link=None, tris=None,
    probes_pos, probes_rgb, probes_rad,
    poses, cams,
    out,
    V=0, T=0, L=0,
    W, H, P=None, S=None, N_cams=None,
    fov_deg=78.0, exp_scale=1.0, shadow_mode=0, mode=1, cams_per_world=1,
    pv=None, stream=None,
):
    rt = sess.rt
    P = int(probes_pos.shape[0] if P is None else P)
    S = int(probes_rgb.shape[2] if S is None else S)
    N_cams = int(cams.shape[0] if N_cams is None else N_cams)
    rc = rt.fn_lightfield(
        _ptr(v_pos), _ptr(v_nrm), _ptr(v_col), _ptr(v_link), _ptr(tris),
        _ptr(probes_pos), _ptr(probes_rgb), _ptr(probes_rad),
        _ptr(poses), _ptr(cams),
        0, _ptr(pv), 0, 0, _ptr(out),
        P, S, N_cams, int(V), int(T), int(L), int(W), int(H),
        float(fov_deg), float(exp_scale),
        int(shadow_mode), int(mode), int(cams_per_world),
        stream if stream is not None else rt.stream,
    )
    if rc != 0:
        raise RuntimeError(f"spatialrt_ascend_render_lightfield_batch failed rc={rc}")


def gb_render(
    sess: AscendSession,
    *,
    v_pos=None, v_nrm=None, v_col=None, v_link=None, tris=None,
    bg_rgb, bg_depth, poses, cams, bg_indices,
    out,
    N_cams, V=0, T=0, L=0, W, H,
    fov_deg=78.0, exp_scale=1.0, mode=1, cams_per_world=1,
    pv=None, stream=None,
):
    rt = sess.rt
    rc = rt.fn_gbuffer(
        _ptr(v_pos), _ptr(v_nrm), _ptr(v_col), _ptr(v_link), _ptr(tris),
        _ptr(bg_rgb), _ptr(bg_depth), _ptr(poses), _ptr(cams), _ptr(bg_indices),
        0, _ptr(pv), 0, 0, _ptr(out),
        int(N_cams), int(V), int(T), int(L), int(W), int(H),
        float(fov_deg), float(exp_scale),
        int(mode), int(cams_per_world),
        stream if stream is not None else rt.stream,
    )
    if rc != 0:
        raise RuntimeError(f"spatialrt_ascend_render_gbuffer_batch failed rc={rc}")


def default_cams(n_worlds: int = 4) -> np.ndarray:
    cams = np.zeros((n_worlds, 6), dtype=np.float32)
    cams[:, 0] = -140.0
    cams[:, 2] = 95.0
    return cams


def identity_poses(n_worlds: int = 4, L: int = 12) -> np.ndarray:
    poses = np.zeros((n_worlds, L, 7), dtype=np.float32)
    poses[:, :, 6] = 1.0
    return poses


def diag_envelope() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
