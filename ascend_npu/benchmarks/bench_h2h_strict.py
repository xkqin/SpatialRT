#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Auditor-Proof (Codex-Proof) Byte-Identical Head-to-Head Benchmark Suite.

Executes identical workloads, frozen SHA-256-verified real UE 5.8.2 inputs, 16-step dynamic pose/camera
ring buffers, dual-clock (host steady wall-clock + hardware stream events) timing, and separated
Tier-1 (Device-Resident Kernel-Only) & Tier-2 (Pinned Async H2D + Render + Stream Sync) benchmarks
symmetrically across:
  - `--backend ascend`: Huawei Ascend 910B2 (`libspatialrt_ascend910b.so` + `libascendcl.so`)
  - `--backend cuda`:   NVIDIA CUDA GPUs (`libspatialrt_cuda*.so` / `.dll` + `cudart`)
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spatialrt_ascend import pack_probes_rgb_two_plane  # noqa: E402

TILE_SZ = 16
MAX_TILE_TRIS = 4096
CUDA_MAX_GRID_Y = 65535

EXPECTED_SHA256 = {
    "capsule": "2dae5a36201878c7be9c437c7cfb40892b008221134197080b0ac602578f31f8",
    "golden": "bb4b06123ad829c8db77c0fc47592815e1db33d0c9b86df5c56fb6813c69285e",
    "canonical": "61a9dee39cc229a00f3d35df8ad8ef94b3f0bd97a4b2dbc5238860404f8e5e68",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def compute_rgb_metrics(ref_u8: np.ndarray, tst_u8: np.ndarray) -> dict[str, Any]:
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


def compute_rgbd_f16_metrics(ref_f16: np.ndarray, tst_f16: np.ndarray) -> dict[str, Any]:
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
    exact_bits = float(np.mean(ref_f16.view(np.uint16) == tst_f16.view(np.uint16)) * 100.0)
    m.update({
        "depth_mae_mm": round(mae_mm, 4),
        "depth_p99_err_mm": round(p99_mm, 4),
        "depth_max_err_mm": round(max_mm, 4),
        "exact_fp16_bit_match_pct": round(exact_bits, 3),
    })
    return m


def run_cmd_text(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return (p.stdout + ("\n" + p.stderr if p.stderr else "")).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


# =============================================================================
# Backend Abstraction (Pure ctypes over AscendCL or CUDA Runtime)
# =============================================================================

class DeviceBuffer:
    def __init__(self, backend: Any, nbytes: int, shape: tuple[int, ...] = (0,), dtype: Any = np.uint8):
        self.backend = backend
        self.nbytes = max(64, int(nbytes))
        self.logical_nbytes = int(nbytes)
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.ptr = self.backend.malloc_device(self.nbytes)

    def data_ptr(self) -> int:
        return int(self.ptr.value or 0)

    def copy_from_numpy_sync(self, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr)
        assert arr_c.nbytes <= self.nbytes
        self.backend.memcpy_h2d_sync(self.ptr, arr_c.ctypes.data_as(ctypes.c_void_p), arr_c.nbytes)

    def to_numpy_sync(self, shape: tuple[int, ...] | None = None, dtype: Any = None) -> np.ndarray:
        shp = shape if shape is not None else self.shape
        dt = np.dtype(dtype) if dtype is not None else self.dtype
        out = np.empty(shp, dtype=dt)
        assert out.nbytes <= self.nbytes
        self.backend.memcpy_d2h_sync(out.ctypes.data_as(ctypes.c_void_p), self.ptr, out.nbytes)
        return out

    def free(self) -> None:
        if self.ptr and self.ptr.value:
            self.backend.free_device(self.ptr)
            self.ptr = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class PinnedHostBuffer:
    def __init__(self, backend: Any, arr: np.ndarray):
        self.backend = backend
        arr_c = np.ascontiguousarray(arr)
        self.nbytes = int(arr_c.nbytes)
        self.ptr = self.backend.malloc_host_pinned(max(64, self.nbytes))
        ctypes.memmove(self.ptr, arr_c.ctypes.data_as(ctypes.c_void_p), self.nbytes)

    def free(self) -> None:
        if self.ptr and self.ptr.value:
            self.backend.free_host_pinned(self.ptr)
            self.ptr = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class AscendBackend:
    name = "ascend"

    def __init__(self, lib_path: Path, device_id: int = 0) -> None:
        self.acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        self.acl.aclInit.argtypes = [ctypes.c_char_p]
        self.acl.aclInit.restype = ctypes.c_int
        self.acl.aclrtSetDevice.argtypes = [ctypes.c_int]
        self.acl.aclrtSetDevice.restype = ctypes.c_int
        rc = self.acl.aclInit(None)
        if rc not in (0, 100002):
            raise RuntimeError(f"aclInit failed: {rc}")
        rc = self.acl.aclrtSetDevice(int(device_id))
        if rc != 0:
            raise RuntimeError(f"aclrtSetDevice failed: {rc}")

        self.acl.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.acl.aclrtMallocHost.restype = ctypes.c_int
        self.acl.aclrtFreeHost.argtypes = [ctypes.c_void_p]
        self.acl.aclrtFreeHost.restype = ctypes.c_int
        self.acl.aclrtMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        self.acl.aclrtMemcpyAsync.restype = ctypes.c_int
        self.acl.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.acl.aclrtCreateEvent.restype = ctypes.c_int
        self.acl.aclrtDestroyEvent.argtypes = [ctypes.c_void_p]
        self.acl.aclrtDestroyEvent.restype = ctypes.c_int
        self.acl.aclrtRecordEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.acl.aclrtRecordEvent.restype = ctypes.c_int
        self.acl.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        self.acl.aclrtSynchronizeEvent.restype = ctypes.c_int
        self.acl.aclrtEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        self.acl.aclrtEventElapsedTime.restype = ctypes.c_int

        self.lib_path = lib_path.resolve()
        self.lib = ctypes.CDLL(str(self.lib_path), mode=ctypes.RTLD_GLOBAL)
        self.lib.spatialrt_ascend_init.argtypes = [ctypes.c_int]
        self.lib.spatialrt_ascend_init.restype = ctypes.c_int
        self.lib.spatialrt_ascend_kernel_version.argtypes = []
        self.lib.spatialrt_ascend_kernel_version.restype = ctypes.c_int
        self.lib.spatialrt_ascend_soc_name.argtypes = []
        self.lib.spatialrt_ascend_soc_name.restype = ctypes.c_char_p
        self.lib.spatialrt_ascend_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.spatialrt_ascend_malloc.restype = ctypes.c_int
        self.lib.spatialrt_ascend_free.argtypes = [ctypes.c_void_p]
        self.lib.spatialrt_ascend_free.restype = ctypes.c_int
        self.lib.spatialrt_ascend_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.spatialrt_ascend_memcpy_h2d.restype = ctypes.c_int
        self.lib.spatialrt_ascend_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.spatialrt_ascend_memcpy_d2h.restype = ctypes.c_int
        self.lib.spatialrt_ascend_stream_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.spatialrt_ascend_stream_create.restype = ctypes.c_int
        self.lib.spatialrt_ascend_stream_sync.argtypes = [ctypes.c_void_p]
        self.lib.spatialrt_ascend_stream_sync.restype = ctypes.c_int
        self.lib.spatialrt_ascend_mem_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.spatialrt_ascend_mem_info.restype = ctypes.c_int

        self.fn_lf = self.lib.spatialrt_ascend_render_lightfield_batch
        self.fn_lf.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_lf.restype = ctypes.c_int

        self.fn_gb = self.lib.spatialrt_ascend_render_gbuffer_batch
        self.fn_gb.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_gb.restype = ctypes.c_int

        rc = self.lib.spatialrt_ascend_init(int(device_id))
        assert rc == 0, f"spatialrt_ascend_init failed: {rc}"
        self.stream = ctypes.c_void_p()
        rc = self.lib.spatialrt_ascend_stream_create(ctypes.byref(self.stream))
        assert rc == 0, f"stream_create failed: {rc}"

        raw_soc = self.lib.spatialrt_ascend_soc_name()
        self.device_name = f"Huawei {raw_soc.decode('utf-8', 'replace') if raw_soc else 'Ascend910B'}"
        self.kernel_version = hex(int(self.lib.spatialrt_ascend_kernel_version()))

    def mem_info(self) -> tuple[int, int]:
        f_b, t_b = ctypes.c_size_t(), ctypes.c_size_t()
        self.lib.spatialrt_ascend_mem_info(ctypes.byref(f_b), ctypes.byref(t_b))
        return int(f_b.value), int(t_b.value)

    def malloc_device(self, nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        rc = self.lib.spatialrt_ascend_malloc(ctypes.byref(p), nbytes)
        if rc != 0:
            raise RuntimeError(f"aclrtMalloc({nbytes}) failed: {rc}")
        return p

    def free_device(self, ptr: ctypes.c_void_p) -> None:
        self.lib.spatialrt_ascend_free(ptr)

    def malloc_host_pinned(self, nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        rc = self.acl.aclrtMallocHost(ctypes.byref(p), nbytes)
        if rc != 0:
            raise RuntimeError(f"aclrtMallocHost({nbytes}) failed: {rc}")
        return p

    def free_host_pinned(self, ptr: ctypes.c_void_p) -> None:
        self.acl.aclrtFreeHost(ptr)

    def memcpy_h2d_sync(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        rc = self.lib.spatialrt_ascend_memcpy_h2d(dst, src, nbytes)
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy H2D failed: {rc}")

    def memcpy_d2h_sync(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        rc = self.lib.spatialrt_ascend_memcpy_d2h(dst, src, nbytes)
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy D2H failed: {rc}")

    def memcpy_h2d_async(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        # ACL_MEMCPY_HOST_TO_DEVICE == 1
        rc = self.acl.aclrtMemcpyAsync(dst, nbytes, src, nbytes, 1, self.stream)
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpyAsync H2D failed: {rc}")

    def stream_sync(self) -> None:
        rc = self.lib.spatialrt_ascend_stream_sync(self.stream)
        if rc != 0:
            raise RuntimeError(f"aclrtSynchronizeStream failed: {rc}")

    def create_event(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        rc = self.acl.aclrtCreateEvent(ctypes.byref(ev))
        if rc != 0:
            raise RuntimeError(f"aclrtCreateEvent failed: {rc}")
        return ev

    def destroy_event(self, ev: ctypes.c_void_p) -> None:
        self.acl.aclrtDestroyEvent(ev)

    def record_event(self, ev: ctypes.c_void_p) -> None:
        rc = self.acl.aclrtRecordEvent(ev, self.stream)
        if rc != 0:
            raise RuntimeError(f"aclrtRecordEvent failed: {rc}")

    def event_elapsed_ms(self, ev_start: ctypes.c_void_p, ev_end: ctypes.c_void_p) -> float:
        self.acl.aclrtSynchronizeEvent(ev_end)
        ms = ctypes.c_float()
        rc = self.acl.aclrtEventElapsedTime(ctypes.byref(ms), ev_start, ev_end)
        if rc != 0:
            raise RuntimeError(f"aclrtEventElapsedTime failed: {rc}")
        return float(ms.value)

    def telemetry(self) -> dict[str, Any]:
        cann_ver = "unknown"
        ver_f = Path("/usr/local/Ascend/ascend-toolkit/latest/acllib/version.info")
        if ver_f.exists():
            cann_ver = ver_f.read_text(encoding="utf-8", errors="replace").strip()
        return {
            "cann_version_info": cann_ver,
            "ccec_version": run_cmd_text(["ccec", "--version"]),
            "npu_smi_info": run_cmd_text(["npu-smi", "info"]),
        }


class CudaBackend:
    name = "cuda"

    def __init__(self, lib_path: Path, device_id: int = 0) -> None:
        self.cudart = self._load_cudart()
        self.cudart.cudaSetDevice.argtypes = [ctypes.c_int]
        self.cudart.cudaSetDevice.restype = ctypes.c_int
        rc = self.cudart.cudaSetDevice(int(device_id))
        if rc != 0:
            raise RuntimeError(f"cudaSetDevice({device_id}) failed: {rc}")

        self.cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cudart.cudaMalloc.restype = ctypes.c_int
        self.cudart.cudaFree.argtypes = [ctypes.c_void_p]
        self.cudart.cudaFree.restype = ctypes.c_int
        self.cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self.cudart.cudaHostAlloc.restype = ctypes.c_int
        self.cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
        self.cudart.cudaFreeHost.restype = ctypes.c_int
        self.cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.cudart.cudaMemcpy.restype = ctypes.c_int
        self.cudart.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        self.cudart.cudaMemcpyAsync.restype = ctypes.c_int
        self.cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.cudart.cudaStreamCreate.restype = ctypes.c_int
        self.cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.cudart.cudaStreamSynchronize.restype = ctypes.c_int
        self.cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.cudart.cudaMemGetInfo.restype = ctypes.c_int
        self.cudart.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.cudart.cudaEventCreate.restype = ctypes.c_int
        self.cudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]
        self.cudart.cudaEventDestroy.restype = ctypes.c_int
        self.cudart.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.cudart.cudaEventRecord.restype = ctypes.c_int
        self.cudart.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
        self.cudart.cudaEventSynchronize.restype = ctypes.c_int
        self.cudart.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        self.cudart.cudaEventElapsedTime.restype = ctypes.c_int

        self.lib_path = lib_path.resolve()
        self.lib = ctypes.CDLL(str(self.lib_path))
        self.lib.spatialrt_cuda_kernel_version.argtypes = []
        self.lib.spatialrt_cuda_kernel_version.restype = ctypes.c_int

        self.fn_lf = self.lib.spatialrt_cuda_render_lightfield_batch
        self.fn_lf.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 7
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_lf.restype = ctypes.c_int

        self.fn_gb = self.lib.spatialrt_cuda_render_gbuffer_batch
        self.fn_gb.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_gb.restype = ctypes.c_int

        self.stream = ctypes.c_void_p()
        rc = self.cudart.cudaStreamCreate(ctypes.byref(self.stream))
        assert rc == 0, f"cudaStreamCreate failed: {rc}"
        self.kernel_version = hex(int(self.lib.spatialrt_cuda_kernel_version()))
        q_name = run_cmd_text(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", str(device_id)])
        self.device_name = q_name.splitlines()[0].strip() if q_name and "unavailable" not in q_name else "NVIDIA CUDA GPU"

    @staticmethod
    def _load_cudart() -> ctypes.CDLL:
        if platform.system().lower() == "windows":
            cands = sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\cudart64_*.dll"))
            if not cands:
                raise RuntimeError("Could not locate cudart64_*.dll")
            return ctypes.CDLL(cands[-1])
        for so_cand in (
            "libcudart.so",
            "libcudart.so.12",
            "libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so",
        ):
            try:
                return ctypes.CDLL(so_cand)
            except OSError:
                continue
        raise RuntimeError("Could not locate libcudart.so")

    def mem_info(self) -> tuple[int, int]:
        f_b, t_b = ctypes.c_size_t(), ctypes.c_size_t()
        self.cudart.cudaMemGetInfo(ctypes.byref(f_b), ctypes.byref(t_b))
        return int(f_b.value), int(t_b.value)

    def malloc_device(self, nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        rc = self.cudart.cudaMalloc(ctypes.byref(p), nbytes)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed: {rc}")
        return p

    def free_device(self, ptr: ctypes.c_void_p) -> None:
        self.cudart.cudaFree(ptr)

    def malloc_host_pinned(self, nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        rc = self.cudart.cudaHostAlloc(ctypes.byref(p), nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"cudaHostAlloc({nbytes}) failed: {rc}")
        return p

    def free_host_pinned(self, ptr: ctypes.c_void_p) -> None:
        self.cudart.cudaFreeHost(ptr)

    def memcpy_h2d_sync(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        rc = self.cudart.cudaMemcpy(dst, src, nbytes, 1)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy H2D failed: {rc}")

    def memcpy_d2h_sync(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        rc = self.cudart.cudaMemcpy(dst, src, nbytes, 2)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy D2H failed: {rc}")

    def memcpy_h2d_async(self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int) -> None:
        rc = self.cudart.cudaMemcpyAsync(dst, src, nbytes, 1, self.stream)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync H2D failed: {rc}")

    def stream_sync(self) -> None:
        rc = self.cudart.cudaStreamSynchronize(self.stream)
        if rc != 0:
            raise RuntimeError(f"cudaStreamSynchronize failed: {rc}")

    def create_event(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        rc = self.cudart.cudaEventCreate(ctypes.byref(ev))
        if rc != 0:
            raise RuntimeError(f"cudaEventCreate failed: {rc}")
        return ev

    def destroy_event(self, ev: ctypes.c_void_p) -> None:
        self.cudart.cudaEventDestroy(ev)

    def record_event(self, ev: ctypes.c_void_p) -> None:
        rc = self.cudart.cudaEventRecord(ev, self.stream)
        if rc != 0:
            raise RuntimeError(f"cudaEventRecord failed: {rc}")

    def event_elapsed_ms(self, ev_start: ctypes.c_void_p, ev_end: ctypes.c_void_p) -> float:
        self.cudart.cudaEventSynchronize(ev_end)
        ms = ctypes.c_float()
        rc = self.cudart.cudaEventElapsedTime(ctypes.byref(ms), ev_start, ev_end)
        if rc != 0:
            raise RuntimeError(f"cudaEventElapsedTime failed: {rc}")
        return float(ms.value)

    def telemetry(self) -> dict[str, Any]:
        q_fields = (
            "name,driver_version,pstate,clocks.current.sm,clocks.max.sm,"
            "clocks.current.memory,power.draw,power.limit,ecc.mode.current,"
            "pcie.link.gen.current,pcie.link.width.current,memory.total"
        )
        return {
            "nvcc_version": run_cmd_text(["nvcc", "--version"]),
            "nvidia_smi_query": run_cmd_text(["nvidia-smi", f"--query-gpu={q_fields}", "--format=csv"]),
        }


# =============================================================================
# Unified Launcher (Handles Upstream CUDA Scratch Slicing & Ascend Direct Dispatch)
# =============================================================================

class ScratchPool:
    """Pre-allocated scratch buffers for a given `(res, n_envs, use_dyn, max_scratch_cams)`."""

    def __init__(self, be: Any, res: int, n_envs: int, V: int, use_dyn: bool, max_scratch_cams: int):
        self.be = be
        tiles_x = (res + TILE_SZ - 1) // TILE_SZ
        tiles_y = (res + TILE_SZ - 1) // TILE_SZ
        self.num_tiles = tiles_x * tiles_y

        if be.name == "cuda":
            if use_dyn:
                self.chunk_cams = min(n_envs, max_scratch_cams, CUDA_MAX_GRID_Y)
            else:
                self.chunk_cams = min(n_envs, CUDA_MAX_GRID_Y)
            self.d_cam_scr = DeviceBuffer(be, self.chunk_cams * 80)
            self.d_pv_scr = DeviceBuffer(be, (self.chunk_cams * max(1, V) * 32) if use_dyn else 64)
            self.d_tcnt_scr = DeviceBuffer(be, self.chunk_cams * self.num_tiles * 4)
            self.d_tlst_scr = DeviceBuffer(
                be, (self.chunk_cams * self.num_tiles * MAX_TILE_TRIS * 4) if use_dyn else 64
            )
        else:
            # Ascend 910B2 fuses camera + tile triangle binning on-chip in UB/L2; only pv_scratch is used when V > 0
            self.chunk_cams = n_envs
            self.d_cam_scr = None
            self.d_pv_scr = DeviceBuffer(be, (n_envs * max(1, V) * 32) if use_dyn else 64)
            self.d_tcnt_scr = None
            self.d_tlst_scr = None

    def free(self) -> None:
        for b in (self.d_cam_scr, self.d_pv_scr, self.d_tcnt_scr, self.d_tlst_scr):
            if b is not None:
                b.free()


def dispatch_gbuffer(
    be: Any,
    scr: ScratchPool,
    static_bufs: dict[str, DeviceBuffer],
    d_bgrgb: DeviceBuffer,
    d_bgdep: DeviceBuffer,
    d_bgidx: DeviceBuffer,
    d_pose_ptr: int,
    d_cam_ptr: int,
    d_out_ptr: int,
    n_envs: int,
    V: int,
    T: int,
    L: int,
    res: int,
    fov_deg: float,
    exp_scale: float,
    out_mode: int,
) -> None:
    step = scr.chunk_cams
    out_elem_bytes = (res * res * 8) if out_mode == 1 else (res * res * 3)
    pose_env_bytes = L * 7 * 4
    cam_env_bytes = 6 * 4
    bgi_env_bytes = 4

    cam_scr_ptr = scr.d_cam_scr.data_ptr() if scr.d_cam_scr else 0
    pv_scr_ptr = scr.d_pv_scr.data_ptr() if scr.d_pv_scr else 0
    tc_scr_ptr = scr.d_tcnt_scr.data_ptr() if scr.d_tcnt_scr else 0
    tl_scr_ptr = scr.d_tlst_scr.data_ptr() if scr.d_tlst_scr else 0

    for s in range(0, n_envs, step):
        chunk_n = min(n_envs - s, step)
        p_ptr = (d_pose_ptr + s * pose_env_bytes) if V > 0 else d_pose_ptr
        c_ptr = d_cam_ptr + s * cam_env_bytes
        bi_ptr = d_bgidx.data_ptr() + s * bgi_env_bytes
        o_ptr = d_out_ptr + s * out_elem_bytes

        rc = be.fn_gb(
            static_bufs["v_pos"].data_ptr(),
            static_bufs["v_nrm"].data_ptr(),
            static_bufs["v_col_pbr"].data_ptr(),
            static_bufs["v_link"].data_ptr(),
            static_bufs["tris"].data_ptr(),
            d_bgrgb.data_ptr(),
            d_bgdep.data_ptr(),
            p_ptr,
            c_ptr,
            bi_ptr,
            cam_scr_ptr,
            pv_scr_ptr,
            tc_scr_ptr,
            tl_scr_ptr,
            o_ptr,
            chunk_n,
            V,
            T,
            L,
            res,
            res,
            fov_deg,
            exp_scale,
            out_mode,
            1,
            be.stream,
        )
        if rc != 0:
            raise RuntimeError(f"fn_gb failed with error code {rc} (chunk_n={chunk_n}, s={s})")


def dispatch_lightfield(
    be: Any,
    scr: ScratchPool,
    static_bufs: dict[str, DeviceBuffer],
    d_pose_ptr: int,
    d_cam_ptr: int,
    d_out_ptr: int,
    P: int,
    S: int,
    n_envs: int,
    V: int,
    T: int,
    L: int,
    res: int,
    fov_deg: float,
    exp_scale: float,
    shadow_mode: int,
    out_mode: int,
    v_col_key: str = "v_col_pbr",
) -> None:
    step = scr.chunk_cams
    out_elem_bytes = (res * res * 8) if out_mode == 1 else (res * res * 3)
    pose_env_bytes = L * 7 * 4
    cam_env_bytes = 6 * 4

    cam_scr_ptr = scr.d_cam_scr.data_ptr() if scr.d_cam_scr else 0
    pv_scr_ptr = scr.d_pv_scr.data_ptr() if scr.d_pv_scr else 0
    tc_scr_ptr = scr.d_tcnt_scr.data_ptr() if scr.d_tcnt_scr else 0
    tl_scr_ptr = scr.d_tlst_scr.data_ptr() if scr.d_tlst_scr else 0

    for s in range(0, n_envs, step):
        chunk_n = min(n_envs - s, step)
        p_ptr = (d_pose_ptr + s * pose_env_bytes) if V > 0 else d_pose_ptr
        c_ptr = d_cam_ptr + s * cam_env_bytes
        o_ptr = d_out_ptr + s * out_elem_bytes

        rc = be.fn_lf(
            static_bufs["v_pos"].data_ptr(),
            static_bufs["v_nrm"].data_ptr(),
            static_bufs[v_col_key].data_ptr(),
            static_bufs["v_link"].data_ptr(),
            static_bufs["tris"].data_ptr(),
            static_bufs["p_pos"].data_ptr(),
            static_bufs["p_rgb"].data_ptr(),
            static_bufs["p_rad"].data_ptr(),
            0,
            p_ptr,
            c_ptr,
            cam_scr_ptr,
            pv_scr_ptr,
            tc_scr_ptr,
            tl_scr_ptr,
            o_ptr,
            P,
            S,
            chunk_n,
            V,
            T,
            L,
            res,
            res,
            fov_deg,
            exp_scale,
            shadow_mode,
            out_mode,
            1,
            be.stream,
        )
        if rc != 0:
            raise RuntimeError(f"fn_lf failed with error code {rc} (chunk_n={chunk_n}, s={s})")


# =============================================================================
# Main Benchmark Execution
# =============================================================================

def expand_ring_16(ring_poses_16: np.ndarray, ring_cams_16: np.ndarray, n_envs: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically tiles `[16, 64, ...]` -> `[16, n_envs, ...]` via pure byte copy (0 FP ops)."""
    K, W0 = ring_cams_16.shape[0], ring_cams_16.shape[1]
    reps = (n_envs + W0 - 1) // W0
    poses = np.ascontiguousarray(np.tile(ring_poses_16, (1, reps, 1, 1))[:, :n_envs, :, :], dtype=np.float32)
    cams = np.ascontiguousarray(np.tile(ring_cams_16, (1, reps, 1))[:, :n_envs, :], dtype=np.float32)
    return poses, cams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ascend", "cuda"], required=True)
    ap.add_argument("--lib", type=Path, required=True, help="Path to compiled libspatialrt_*.so / .dll")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory holding capsule, golden, and canonical .npz")
    ap.add_argument("--out-json", type=Path, required=True, help="Output receipt JSON path")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--max-envs", type=int, default=65535)
    ap.add_argument("--max-scratch-cams", type=int, default=8192)
    ap.add_argument("--also-test-unsliced-cuda", action="store_true")
    args = ap.parse_args()

    cap_path = args.data_dir / "ue5_mp3d_robolab_workcell_capsule.npz"
    gold_path = args.data_dir / "cuda_golden_suite.npz"
    can_path = args.data_dir / "h2h_canonical_inputs.npz"

    sha_cap = sha256_file(cap_path)
    sha_gold = sha256_file(gold_path)
    sha_can = sha256_file(can_path)
    assert sha_cap == EXPECTED_SHA256["capsule"], f"Capsule SHA256 mismatch: {sha_cap}"
    assert sha_gold == EXPECTED_SHA256["golden"], f"Golden SHA256 mismatch: {sha_gold}"
    assert sha_can == EXPECTED_SHA256["canonical"], f"Canonical SHA256 mismatch: {sha_can}"

    be: Any = AscendBackend(args.lib, args.device_id) if args.backend == "ascend" else CudaBackend(args.lib, args.device_id)
    free_b, tot_b = be.mem_info()
    print(
        f"=== SpatialRT Strict H2H Suite | Backend={be.name.upper()} | Device={be.device_name} "
        f"| Mem={free_b / 1024**3:.2f}/{tot_b / 1024**3:.2f} GiB | Ver={be.kernel_version} ===",
        flush=True,
    )

    cap = np.load(cap_path, allow_pickle=False)
    gold = np.load(gold_path, allow_pickle=False)
    can = np.load(can_path, allow_pickle=False)

    P, S, N_cams_gold, V, T, L, W_gold, H_gold, cams_per_world = [int(x) for x in gold["meta"]]
    fov_deg, exp_scale = [float(x) for x in gold["floats"]]

    def upload_np(arr: np.ndarray) -> DeviceBuffer:
        arr_c = np.ascontiguousarray(arr)
        buf = DeviceBuffer(be, arr_c.nbytes, shape=arr_c.shape, dtype=arr_c.dtype)
        buf.copy_from_numpy_sync(arr_c)
        return buf

    static_bufs = {
        "v_pos": upload_np(gold["v_pos"]),
        "v_nrm": upload_np(gold["v_nrm"]),
        "v_col_pbr": upload_np(gold["v_col_pbr"]),
        "v_col_oak": upload_np(gold["v_col"]),
        "v_link": upload_np(gold["v_link"]),
        "tris": upload_np(gold["tris"]),
        "p_pos": upload_np(cap["probes_pos_cm"].astype(np.float32)),
        "p_rgb": upload_np(
            pack_probes_rgb_two_plane(cap["probes_rgb_u8"].astype(np.uint8))
            if args.backend == "ascend" else cap["probes_rgb_u8"].astype(np.uint8)
        ),
        "p_rad": upload_np(cap["probes_rad_cm"].astype(np.float32)),
    }

    bg_dev: dict[int, tuple[DeviceBuffer, DeviceBuffer]] = {}
    for res in (80, 128, 256):
        bg_dev[res] = (upload_np(can[f"bg_rgb_{res}"]), upload_np(can[f"bg_dep_{res}"]))

    ring_poses_16 = can["ring_poses_16"]  # (16, 64, 12, 7)
    ring_cams_16 = can["ring_cams_16"]    # (16, 64, 6)

    # -------------------------------------------------------------------------
    # Phase 1: 3x Determinism Self-Check & Cross-Platform Parity vs Golden Suite
    # -------------------------------------------------------------------------
    print("\n--- Phase 1: 3x Bit-Exact Determinism & Golden Parity Verification ---", flush=True)
    d_pose_g = upload_np(gold["poses"])
    d_cam_g = upload_np(gold["cam_deg"])
    d_bgi_g = upload_np(gold["bg_indices"])
    d_bgr_g = upload_np(gold["bg_rgb_u8"])
    d_bgd_g = upload_np(gold["bg_depth_cm"])
    d_out_g = DeviceBuffer(be, N_cams_gold * H_gold * W_gold * 8, shape=(N_cams_gold, H_gold, W_gold, 4), dtype=np.float16)
    scr_g = ScratchPool(be, W_gold, N_cams_gold, V, True, args.max_scratch_cams)

    # Note: Golden suite has 8 cameras across 4 worlds (cams_per_world=2)
    def run_gold_3x(mode_tag: str) -> tuple[np.ndarray, str]:
        hashes = []
        last_arr = None
        for _ in range(3):
            if mode_tag == "lf_pbr":
                rc = be.fn_lf(
                    static_bufs["v_pos"].data_ptr(), static_bufs["v_nrm"].data_ptr(), static_bufs["v_col_pbr"].data_ptr(),
                    static_bufs["v_link"].data_ptr(), static_bufs["tris"].data_ptr(),
                    static_bufs["p_pos"].data_ptr(), static_bufs["p_rgb"].data_ptr(), static_bufs["p_rad"].data_ptr(),
                    0, d_pose_g.data_ptr(), d_cam_g.data_ptr(),
                    scr_g.d_cam_scr.data_ptr() if scr_g.d_cam_scr else 0,
                    scr_g.d_pv_scr.data_ptr(),
                    scr_g.d_tcnt_scr.data_ptr() if scr_g.d_tcnt_scr else 0,
                    scr_g.d_tlst_scr.data_ptr() if scr_g.d_tlst_scr else 0,
                    d_out_g.data_ptr(),
                    P, S, N_cams_gold, V, T, L, W_gold, H_gold, fov_deg, exp_scale, 1, 1, cams_per_world, be.stream,
                )
            elif mode_tag == "lf_static":
                rc = be.fn_lf(
                    static_bufs["v_pos"].data_ptr(), static_bufs["v_nrm"].data_ptr(), static_bufs["v_col_pbr"].data_ptr(),
                    static_bufs["v_link"].data_ptr(), static_bufs["tris"].data_ptr(),
                    static_bufs["p_pos"].data_ptr(), static_bufs["p_rgb"].data_ptr(), static_bufs["p_rad"].data_ptr(),
                    0, d_pose_g.data_ptr(), d_cam_g.data_ptr(),
                    scr_g.d_cam_scr.data_ptr() if scr_g.d_cam_scr else 0,
                    scr_g.d_pv_scr.data_ptr(),
                    scr_g.d_tcnt_scr.data_ptr() if scr_g.d_tcnt_scr else 0,
                    scr_g.d_tlst_scr.data_ptr() if scr_g.d_tlst_scr else 0,
                    d_out_g.data_ptr(),
                    P, S, N_cams_gold, 0, 0, 0, W_gold, H_gold, fov_deg, exp_scale, 0, 1, cams_per_world, be.stream,
                )
            else:
                rc = be.fn_gb(
                    static_bufs["v_pos"].data_ptr(), static_bufs["v_nrm"].data_ptr(), static_bufs["v_col_oak"].data_ptr(),
                    static_bufs["v_link"].data_ptr(), static_bufs["tris"].data_ptr(),
                    d_bgr_g.data_ptr(), d_bgd_g.data_ptr(),
                    d_pose_g.data_ptr(), d_cam_g.data_ptr(), d_bgi_g.data_ptr(),
                    scr_g.d_cam_scr.data_ptr() if scr_g.d_cam_scr else 0,
                    scr_g.d_pv_scr.data_ptr(),
                    scr_g.d_tcnt_scr.data_ptr() if scr_g.d_tcnt_scr else 0,
                    scr_g.d_tlst_scr.data_ptr() if scr_g.d_tlst_scr else 0,
                    d_out_g.data_ptr(),
                    N_cams_gold, V, T, L, W_gold, H_gold, fov_deg, exp_scale, 1, cams_per_world, be.stream,
                )
            assert rc == 0, f"{mode_tag} failed: {rc}"
            be.stream_sync()
            arr = d_out_g.to_numpy_sync()
            hashes.append(sha256_bytes(arr.tobytes("C")))
            last_arr = arr
        assert hashes[0] == hashes[1] == hashes[2], f"Non-deterministic output in {mode_tag}: {hashes}"
        return last_arr, hashes[0]

    arr_lf_pbr, h_lf_pbr = run_gold_3x("lf_pbr")
    arr_lf_sta, h_lf_sta = run_gold_3x("lf_static")
    arr_gb_rob, h_gb_rob = run_gold_3x("gb_robot")

    parity_report = {
        "deterministic_3x_bit_identical": True,
        "output_sha256_3x_verified": {
            "mode_b_pbr_robot_shadow_f16": h_lf_pbr,
            "mode_b_static_f16": h_lf_sta,
            "mode_a_gbuffer_robot_shadow_f16": h_gb_rob,
        },
        "vs_cuda_golden_reference": {
            "mode_b_pbr_robot_shadow_f16": compute_rgbd_f16_metrics(gold["lf_pbr_rgbd_f16"], arr_lf_pbr),
            "mode_b_static_f16": compute_rgbd_f16_metrics(gold["static_rgbd_f16"], arr_lf_sta),
            "mode_a_gbuffer_robot_shadow_f16": compute_rgbd_f16_metrics(gold["gb_rgbd_f16"], arr_gb_rob),
        },
    }
    print(json.dumps(parity_report["vs_cuda_golden_reference"], indent=2), flush=True)

    # Also save step-0 128x128 8-env canonical sample frames (.npy) for direct A800 <-> 910B2 diffing
    p8, c8 = expand_ring_16(ring_poses_16, ring_cams_16, 8)
    d_p8 = upload_np(p8[0])
    d_c8 = upload_np(c8[0])
    d_bgi8 = upload_np((np.arange(8, dtype=np.int32) % 8))
    d_out8_128 = DeviceBuffer(be, 8 * 128 * 128 * 8, shape=(8, 128, 128, 4), dtype=np.float16)
    scr8_128 = ScratchPool(be, 128, 8, V, True, args.max_scratch_cams)
    dispatch_gbuffer(
        be, scr8_128, static_bufs, bg_dev[128][0], bg_dev[128][1], d_bgi8,
        d_p8.data_ptr(), d_c8.data_ptr(), d_out8_128.data_ptr(),
        8, V, T, L, 128, fov_deg, exp_scale, 1,
    )
    be.stream_sync()
    sample_mode_a_128 = d_out8_128.to_numpy_sync()
    dispatch_lightfield(
        be, scr8_128, static_bufs, d_p8.data_ptr(), d_c8.data_ptr(), d_out8_128.data_ptr(),
        P, S, 8, V, T, L, 128, fov_deg, exp_scale, 1, 1,
    )
    be.stream_sync()
    sample_mode_b_128 = d_out8_128.to_numpy_sync()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    sample_npz = args.out_json.with_name(f"{args.out_json.stem}_samples128.npz")
    np.savez(sample_npz, mode_a_128_f16=sample_mode_a_128, mode_b_128_f16=sample_mode_b_128)
    parity_report["canonical_128x128_step0_sha256"] = {
        "mode_a_128_f16": sha256_bytes(sample_mode_a_128.tobytes("C")),
        "mode_b_128_f16": sha256_bytes(sample_mode_b_128.tobytes("C")),
    }

    for tmp_b in (d_pose_g, d_cam_g, d_bgi_g, d_bgr_g, d_bgd_g, d_out_g, d_p8, d_c8, d_bgi8, d_out8_128):
        tmp_b.free()
    scr_g.free()
    scr8_128.free()

    # -------------------------------------------------------------------------
    # Phase 2: Tier-1 Device-Resident Kernel-Only Throughput (16-Step Ring + Dual Clock)
    # -------------------------------------------------------------------------
    print("\n--- Phase 2: Tier-1 Device-Resident Kernel Throughput (16-Step Dynamic Ring + Dual Clock) ---", flush=True)
    hdr = f"{'Mode':<8} | {'Workload':<30} | {'Fmt':<5} | {'Res':>7} | {'Envs':>6} | {'FPS (Wall)':>13} | {'FPS (Event)':>13} | {'Step ms':>8} | {'Slice':>6}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    # (mode_family, workload_label, res, use_dyn, out_mode, [(n_envs, warmup, timed_iters), ...])
    tier1_specs = [
        # 1) Mode A Static (Real 8-Room UE5 G-Buffer, V=0, T=0, L=0)
        ("Mode A", "Static Real-UE5 G-Buffer",       80,  False, 1, [(64, 30, 120), (1024, 25, 100), (8192, 20, 80), (65535, 15, 50)]),
        ("Mode A", "Static Real-UE5 G-Buffer (u8)",  80,  False, 0, [(65535, 15, 50)]),
        ("Mode A", "Static Real-UE5 G-Buffer",       128, False, 1, [(8192, 20, 60), (32768, 15, 40)]),
        ("Mode A", "Static Real-UE5 G-Buffer",       256, False, 1, [(1024, 20, 60)]),
        # 2) Mode A + 12-Link PBR Robot + Shadow (Real 8-Room UE5 G-Buffer, V=294, T=524, L=12)
        ("Mode A", "UE5 G-Buffer + 12-Link + Shd",   80,  True,  1, [(8192, 15, 50), (65535, 8, 20)]),
        ("Mode A", "UE5 G-Buffer + 12-Link + Shd",   128, True,  1, [(64, 25, 100), (1024, 20, 80), (8192, 12, 40), (32768, 8, 20)]),
        ("Mode A", "UE5 G-Buffer + 12-Link + Shd",   256, True,  1, [(64, 20, 80), (256, 15, 60), (1024, 12, 40)]),
        # 3) Mode B Static UE5 360 LightField (P=42, S=128, V=0, T=0, L=0, shadow=0)
        ("Mode B", "Static UE5 360 LightField",      80,  False, 1, [(64, 20, 80), (1024, 15, 50), (8192, 8, 24), (65535, 3, 10)]),
        ("Mode B", "Static UE5 360 LightField",      128, False, 1, [(8192, 6, 16), (32768, 3, 8)]),
        ("Mode B", "Static UE5 360 LightField",      256, False, 1, [(1024, 6, 16)]),
        # 4) Mode B UE5 360 LightField + 12-Link PBR Robot + Contact Shadow (P=42, S=128, V=294, T=524, L=12, shadow=1)
        ("Mode B", "UE5 LightField + 12-Link + Shd", 80,  True,  1, [(8192, 8, 20), (65535, 3, 8)]),
        ("Mode B", "UE5 LightField + 12-Link + Shd", 128, True,  1, [(64, 20, 60), (256, 15, 50), (1024, 10, 32), (8192, 5, 16), (32768, 3, 8)]),
        ("Mode B", "UE5 LightField + 12-Link + Shd", 256, True,  1, [(64, 12, 32), (256, 8, 20), (1024, 4, 12)]),
    ]

    def run_tier1_case(
        mode_fam: str,
        wlabel: str,
        res: int,
        use_dyn: bool,
        out_mode: int,
        n_envs: int,
        warmup: int,
        iters: int,
        scratch_cap: int,
    ) -> dict[str, Any]:
        assert iters < 240, "Keep timed_iters < 256 to avoid Ascend PARAM_RING_SLOTS wrap without sync"
        poses_16, cams_16 = expand_ring_16(ring_poses_16, ring_cams_16, n_envs)
        bg_idx_np = np.ascontiguousarray(np.arange(n_envs, dtype=np.int32) % 8)

        d_cams_ring = [upload_np(cams_16[k]) for k in range(16)]
        d_poses_ring = [upload_np(poses_16[k]) for k in range(16)] if use_dyn else [upload_np(poses_16[0, :1])]
        d_bgidx = upload_np(bg_idx_np)
        px_bytes = 8 if out_mode == 1 else 3
        d_out = DeviceBuffer(be, n_envs * res * res * px_bytes)
        scr = ScratchPool(be, res, n_envs, V, use_dyn, scratch_cap)

        v_use = V if use_dyn else 0
        t_use = T if use_dyn else 0
        l_use = L if use_dyn else 0
        sh_use = 1 if use_dyn else 0
        d_bgr, d_bgd = bg_dev[res]

        def step_once(it_idx: int) -> None:
            k = it_idx & 15
            p_ptr = d_poses_ring[k].data_ptr() if use_dyn else d_poses_ring[0].data_ptr()
            c_ptr = d_cams_ring[k].data_ptr()
            if mode_fam == "Mode A":
                dispatch_gbuffer(
                    be, scr, static_bufs, d_bgr, d_bgd, d_bgidx,
                    p_ptr, c_ptr, d_out.data_ptr(),
                    n_envs, v_use, t_use, l_use, res, fov_deg, exp_scale, out_mode,
                )
            else:
                dispatch_lightfield(
                    be, scr, static_bufs,
                    p_ptr, c_ptr, d_out.data_ptr(),
                    P, S, n_envs, v_use, t_use, l_use, res, fov_deg, exp_scale, sh_use, out_mode,
                )

        for wi in range(warmup):
            step_once(wi)
        be.stream_sync()

        ev0 = be.create_event()
        ev1 = be.create_event()
        be.stream_sync()

        t0_ns = time.perf_counter_ns()
        be.record_event(ev0)
        for ti in range(iters):
            step_once(ti)
        be.record_event(ev1)
        be.stream_sync()
        dt_wall_s = (time.perf_counter_ns() - t0_ns) * 1e-9
        dt_ev_ms = be.event_elapsed_ms(ev0, ev1)
        be.destroy_event(ev0)
        be.destroy_event(ev1)

        fps_wall = (n_envs * iters) / dt_wall_s
        fps_ev = (n_envs * iters) / max(dt_ev_ms * 1e-3, 1e-12)
        step_wall_ms = (dt_wall_s * 1000.0) / iters
        step_ev_ms = dt_ev_ms / iters
        div_pct = abs(step_wall_ms - step_ev_ms) / max(step_wall_ms, 1e-9) * 100.0

        fmt_s = "f16x4" if out_mode == 1 else "u8x3"
        print(
            f"{mode_fam:<8} | {wlabel:<30} | {fmt_s:<5} | {res:3d}x{res:<3d} | {n_envs:6d} | "
            f"{fps_wall:13,.1f} | {fps_ev:13,.1f} | {step_wall_ms:8.3f} | {scr.chunk_cams:6d}",
            flush=True,
        )

        row = {
            "tier": "Tier-1 (Device-Resident Kernel-Only)",
            "mode": mode_fam,
            "workload": wlabel,
            "out_mode": out_mode,
            "out_format": "rgbd_fp16_8B" if out_mode == 1 else "rgb_uint8_3B",
            "resolution": f"{res}x{res}",
            "num_envs": n_envs,
            "V": v_use,
            "T": t_use,
            "L": l_use,
            "contact_shadow": (1 if (use_dyn and L >= 12) else 0) if mode_fam == "Mode A" else sh_use,
            "warmup_iters": warmup,
            "timed_iters": iters,
            "scratch_chunk_cams": scr.chunk_cams,
            "fps_wall": round(fps_wall, 1),
            "fps_event": round(fps_ev, 1),
            "step_wall_ms": round(step_wall_ms, 4),
            "step_event_ms": round(step_ev_ms, 4),
            "wall_vs_event_divergence_pct": round(div_pct, 3),
            "output_bytes_per_batch": n_envs * res * res * px_bytes,
        }

        scr.free()
        d_out.free()
        d_bgidx.free()
        for b in d_cams_ring:
            b.free()
        for b in d_poses_ring:
            b.free()
        return row

    tier1_rows: list[dict[str, Any]] = []
    for mode_fam, wlabel, res, use_dyn, out_mode, cases in tier1_specs:
        for n_envs, warmup, iters in cases:
            if n_envs > args.max_envs:
                continue
            tier1_rows.append(
                run_tier1_case(mode_fam, wlabel, res, use_dyn, out_mode, n_envs, warmup, iters, args.max_scratch_cams)
            )

    unsliced_rows: list[dict[str, Any]] = []
    if args.also_test_unsliced_cuda and be.name == "cuda":
        print("\n--- Supplementary CUDA Slicing Audit (`max_scratch_cams = 65535` single-launch vs `8192` sliced) ---", flush=True)
        for mode_fam, wlabel, res, n_envs, warmup, iters in [
            ("Mode A", "UE5 G-Buffer + 12-Link (Unsliced)",   80,  65535, 8, 20),
            ("Mode A", "UE5 G-Buffer + 12-Link (Unsliced)",   128, 32768, 8, 20),
            ("Mode B", "UE5 LightField + 12-Link (Unsliced)", 128, 32768, 3, 8),
        ]:
            if n_envs <= args.max_envs:
                unsliced_rows.append(run_tier1_case(mode_fam, wlabel, res, True, 1, n_envs, warmup, iters, 65535))

    # -------------------------------------------------------------------------
    # Phase 3: Tier-2 RL-Step H2D Pose+Camera Upload + Render + Per-Step Sync
    # -------------------------------------------------------------------------
    print("\n--- Phase 3: Tier-2 RL-Step H2D Pose+Cam Upload + Render + Per-Step Stream Sync ---", flush=True)
    hdr2 = f"{'Mode':<8} | {'H2D Memory Type':<22} | {'Res':>7} | {'Envs':>6} | {'Steps':>5} | {'FPS (E2E H2D)':>14} | {'Step ms':>9} | {'H2D MB/step':>11}"
    print(hdr2, flush=True)
    print("-" * len(hdr2), flush=True)

    tier2_specs = [
        ("Mode A", True,  80,  4096,  10, 40),
        ("Mode A", True,  128, 8192,  10, 40),
        ("Mode A", True,  128, 32768, 6,  20),
        ("Mode A", True,  256, 1024,  10, 30),
        ("Mode B", True,  80,  4096,  6,  30),
        ("Mode B", True,  128, 1024,  8,  30),
        ("Mode B", True,  128, 8192,  4,  16),
        ("Mode B", True,  128, 32768, 2,  8),
        ("Mode B", True,  256, 256,   6,  20),
        # Forensic comparison point matching verify_dynamic_video_910b.py pageable sync H2D
        ("Mode B", False, 128, 8192,  4,  12),
    ]

    tier2_rows: list[dict[str, Any]] = []
    for mode_fam, use_pinned_async, res, n_envs, warmup, steps in tier2_specs:
        if n_envs > args.max_envs:
            continue
        poses_16, cams_16 = expand_ring_16(ring_poses_16, ring_cams_16, n_envs)
        bg_idx_np = np.ascontiguousarray(np.arange(n_envs, dtype=np.int32) % 8)

        d_pose = upload_np(poses_16[0])
        d_cam = upload_np(cams_16[0])
        d_bgidx = upload_np(bg_idx_np)
        d_out = DeviceBuffer(be, n_envs * res * res * 8)
        scr = ScratchPool(be, res, n_envs, V, True, args.max_scratch_cams)
        d_bgr, d_bgd = bg_dev[res]

        pinned_poses = [PinnedHostBuffer(be, poses_16[k]) for k in range(16)] if use_pinned_async else []
        pinned_cams = [PinnedHostBuffer(be, cams_16[k]) for k in range(16)] if use_pinned_async else []
        pageable_poses = [np.ascontiguousarray(poses_16[k]) for k in range(16)] if not use_pinned_async else []
        pageable_cams = [np.ascontiguousarray(cams_16[k]) for k in range(16)] if not use_pinned_async else []

        pose_bytes = poses_16[0].nbytes
        cam_bytes = cams_16[0].nbytes
        h2d_mb = (pose_bytes + cam_bytes) / (1024.0 ** 2)

        def rl_step_once(st_idx: int) -> None:
            k = st_idx & 15
            if use_pinned_async:
                be.memcpy_h2d_async(d_pose.ptr, pinned_poses[k].ptr, pose_bytes)
                be.memcpy_h2d_async(d_cam.ptr, pinned_cams[k].ptr, cam_bytes)
            else:
                be.memcpy_h2d_sync(d_pose.ptr, pageable_poses[k].ctypes.data_as(ctypes.c_void_p), pose_bytes)
                be.memcpy_h2d_sync(d_cam.ptr, pageable_cams[k].ctypes.data_as(ctypes.c_void_p), cam_bytes)

            if mode_fam == "Mode A":
                dispatch_gbuffer(
                    be, scr, static_bufs, d_bgr, d_bgd, d_bgidx,
                    d_pose.data_ptr(), d_cam.data_ptr(), d_out.data_ptr(),
                    n_envs, V, T, L, res, fov_deg, exp_scale, 1,
                )
            else:
                dispatch_lightfield(
                    be, scr, static_bufs,
                    d_pose.data_ptr(), d_cam.data_ptr(), d_out.data_ptr(),
                    P, S, n_envs, V, T, L, res, fov_deg, exp_scale, 1, 1,
                )
            be.stream_sync()

        for wi in range(warmup):
            rl_step_once(wi)

        t0_ns = time.perf_counter_ns()
        for si in range(steps):
            rl_step_once(si)
        dt_s = (time.perf_counter_ns() - t0_ns) * 1e-9
        fps_e2e = (n_envs * steps) / dt_s
        step_ms = (dt_s * 1000.0) / steps
        h2d_label = "Pinned Async H2D+Sync" if use_pinned_async else "Pageable Sync H2D+Sync"

        print(
            f"{mode_fam:<8} | {h2d_label:<22} | {res:3d}x{res:<3d} | {n_envs:6d} | {steps:5d} | "
            f"{fps_e2e:14,.1f} | {step_ms:9.3f} | {h2d_mb:8.3f} MB",
            flush=True,
        )
        tier2_rows.append({
            "tier": "Tier-2 (Per-Step H2D Pose+Cam + Render + Stream Sync)",
            "mode": mode_fam,
            "h2d_transfer_mode": h2d_label,
            "out_format": "rgbd_fp16_8B",
            "resolution": f"{res}x{res}",
            "num_envs": n_envs,
            "warmup_steps": warmup,
            "timed_steps": steps,
            "h2d_payload_mib_per_step": round(h2d_mb, 4),
            "scratch_chunk_cams": scr.chunk_cams,
            "fps_e2e_h2d": round(fps_e2e, 1),
            "step_ms": round(step_ms, 4),
        })

        for pb in pinned_poses + pinned_cams:
            pb.free()
        scr.free()
        d_out.free()
        d_bgidx.free()
        d_cam.free()
        d_pose.free()

    receipt = {
        "protocol_version": "SpatialRT-Strict-H2H-v1.0 (Gemini-4-Carbon Co-Audited)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": be.name,
        "device_name": be.device_name,
        "kernel_version": be.kernel_version,
        "operator_binary_path": str(be.lib_path),
        "operator_binary_sha256": sha256_file(be.lib_path),
        "host_platform": {
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "device_memory_gib": {
            "free_at_init": round(free_b / (1024 ** 3), 3),
            "total": round(tot_b / (1024 ** 3), 3),
        },
        "input_sha256_verified": {
            "ue5_mp3d_robolab_workcell_capsule_npz": sha_cap,
            "cuda_golden_suite_npz": sha_gold,
            "h2h_canonical_inputs_npz": sha_can,
        },
        "scene_and_rig": {
            "P_probes": P,
            "S_cubemap": S,
            "K_real_ue5_gbuffer_views": 8,
            "K_dynamic_trajectory_ring_steps": 16,
            "V_verts": V,
            "T_tris": T,
            "L_links": L,
            "fov_deg": fov_deg,
            "exposure_scale": exp_scale,
            "max_scratch_cams_policy": args.max_scratch_cams,
        },
        "telemetry": be.telemetry(),
        "parity_and_determinism": parity_report,
        "tier1_kernel_only": tier1_rows,
        "tier1_cuda_unsliced_audit": unsliced_rows,
        "tier2_e2e_h2d_sync": tier2_rows,
    }

    args.out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    try:
        os.chmod(args.out_json, 0o666)
        os.chmod(sample_npz, 0o666)
    except Exception:
        pass
    print(f"\n=== Saved SHA-256 Verified H2H Receipt -> {args.out_json} (sha256={sha256_file(args.out_json)}) ===", flush=True)


if __name__ == "__main__":
    main()
