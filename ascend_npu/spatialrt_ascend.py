# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone Huawei Ascend 910B / 910C SplitSpace RGB-D Sensor & NPU Runtime Wrapper (v3.1).

Supports both:
  1. Zero-copy PyTorch-NPU (`torch` + `torch_npu`, `device="npu:0"`), reading `tensor.data_ptr()`
     and launching asynchronously on `torch.npu.current_stream().npu_stream` so 48 AIV Vector Cores
     render RGB-D in parallel with 24 AIC Cube Cores running VLA / RL policy training.
  2. Standalone AscendCL HBM execution (`NpuBuffer` via `aclrtMalloc`), requiring only `numpy` + CANN.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SplitSpaceAscendCameraCfg:
    capsule_path: str | Path
    width: int = 128
    height: int = 128
    fov_deg: float = 78.0
    exposure_scale: float = 0.98
    contact_shadow: bool = False
    cams_per_world: int = 1


def _default_so_path() -> Path:
    here = Path(__file__).resolve().parent
    env_p = os.environ.get("SPATIALRT_ASCEND_SO")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    cand = here / "build" / "libspatialrt_ascend910b.so"
    if cand.exists():
        return cand
    raise FileNotFoundError(
        f"Could not find {cand}. Run `cd ascend_npu && bash build.sh` first (or set SPATIALRT_ASCEND_SO)."
    )


class AscendRuntime:
    """Thin ctypes binding around `libspatialrt_ascend910b.so`."""

    def __init__(self, so_path: str | Path | None = None, device_id: int = 0) -> None:
        # Initialize libascendcl + active NPU RT context BEFORE dlopen() of AscendC kernel .so
        # so `__register_kernels` constructor (`RegisterAscendBinary`) binds to a valid RT context.
        self.acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        self.acl.aclInit.argtypes = [ctypes.c_char_p]
        self.acl.aclInit.restype = ctypes.c_int
        self.acl.aclrtSetDevice.argtypes = [ctypes.c_int]
        self.acl.aclrtSetDevice.restype = ctypes.c_int
        rc_init = self.acl.aclInit(None)
        if rc_init not in (0, 100002):
            raise RuntimeError(f"aclInit failed with aclError={rc_init}")
        rc_dev = self.acl.aclrtSetDevice(int(device_id))
        if rc_dev != 0:
            raise RuntimeError(f"aclrtSetDevice({device_id}) failed with aclError={rc_dev}")

        self.device_id = int(device_id)
        self.so_path = Path(so_path).resolve() if so_path is not None else _default_so_path()
        # Preload companion kernel libraries from build/lib if present
        lib_dir = self.so_path.parent / "lib"
        for sub_so in ("libspatialrt_ascend910b_lf.so", "libspatialrt_ascend910b_gb.so"):
            p_sub = lib_dir / sub_so
            if p_sub.exists():
                ctypes.CDLL(str(p_sub), mode=ctypes.RTLD_GLOBAL)

        self.lib = ctypes.CDLL(str(self.so_path), mode=ctypes.RTLD_GLOBAL)

        self.lib.spatialrt_ascend_kernel_version.argtypes = []
        self.lib.spatialrt_ascend_kernel_version.restype = ctypes.c_int

        self.lib.spatialrt_ascend_init.argtypes = [ctypes.c_int]
        self.lib.spatialrt_ascend_init.restype = ctypes.c_int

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

        self.lib.spatialrt_ascend_stream_destroy.argtypes = [ctypes.c_void_p]
        self.lib.spatialrt_ascend_stream_destroy.restype = ctypes.c_int

        self.lib.spatialrt_ascend_mem_info.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.spatialrt_ascend_mem_info.restype = ctypes.c_int

        self.fn_lightfield = self.lib.spatialrt_ascend_render_lightfield_batch
        self.fn_lightfield.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_lightfield.restype = ctypes.c_int

        self.fn_lightfield_dr = self.lib.spatialrt_ascend_render_lightfield_batch_dr
        self.fn_lightfield_dr.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            + [ctypes.c_void_p] * 4
            + [ctypes.c_void_p]
        )
        self.fn_lightfield_dr.restype = ctypes.c_int

        self.fn_gbuffer = self.lib.spatialrt_ascend_render_gbuffer_batch
        self.fn_gbuffer.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn_gbuffer.restype = ctypes.c_int

        rc = self.lib.spatialrt_ascend_init(int(device_id))
        if rc != 0:
            raise RuntimeError(f"spatialrt_ascend_init({device_id}) failed with aclError={rc}")

        self.stream = ctypes.c_void_p()
        rc = self.lib.spatialrt_ascend_stream_create(ctypes.byref(self.stream))
        if rc != 0:
            raise RuntimeError(f"spatialrt_ascend_stream_create failed with aclError={rc}")

    @property
    def soc_name(self) -> str:
        raw = self.lib.spatialrt_ascend_soc_name()
        return raw.decode("utf-8", errors="replace") if raw else "Ascend910B"

    def mem_info(self) -> tuple[int, int]:
        free_b = ctypes.c_size_t()
        tot_b = ctypes.c_size_t()
        rc = self.lib.spatialrt_ascend_mem_info(ctypes.byref(free_b), ctypes.byref(tot_b))
        if rc != 0:
            return (0, 0)
        return (int(free_b.value), int(tot_b.value))

    def synchronize(self, stream: Any = None) -> None:
        s_ptr = self.stream if stream is None else ctypes.c_void_p(int(stream))
        rc = self.lib.spatialrt_ascend_stream_sync(s_ptr)
        if rc != 0:
            raise RuntimeError(f"spatialrt_ascend_stream_sync failed with aclError={rc}")


class NpuBuffer:
    """Device HBM buffer allocated on Huawei Ascend NPU via `aclrtMalloc`."""

    def __init__(
        self,
        rt: AscendRuntime,
        arr: np.ndarray | None = None,
        nbytes: int | None = None,
        shape: tuple[int, ...] | None = None,
        dtype: Any = np.float32,
    ) -> None:
        self.rt = rt
        if arr is not None:
            arr_c = np.ascontiguousarray(arr)
            self.shape = arr_c.shape
            self.dtype = arr_c.dtype
            self.nbytes = int(arr_c.nbytes)
        else:
            self.dtype = np.dtype(dtype)
            self.shape = shape or (0,)
            self.nbytes = int(nbytes) if nbytes is not None else int(np.prod(self.shape)) * self.dtype.itemsize

        self.ptr = ctypes.c_void_p()
        rc = self.rt.lib.spatialrt_ascend_malloc(ctypes.byref(self.ptr), max(64, self.nbytes))
        if rc != 0:
            raise RuntimeError(f"aclrtMalloc({self.nbytes} B) failed with aclError={rc}")
        if arr is not None and self.nbytes > 0:
            rc = self.rt.lib.spatialrt_ascend_memcpy_h2d(
                self.ptr, arr_c.ctypes.data_as(ctypes.c_void_p), self.nbytes
            )
            if rc != 0:
                raise RuntimeError(f"aclrtMemcpy H2D failed with aclError={rc}")

    def data_ptr(self) -> int:
        return int(self.ptr.value or 0)

    def copy_from_numpy(self, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr)
        assert arr_c.nbytes <= self.nbytes
        rc = self.rt.lib.spatialrt_ascend_memcpy_h2d(
            self.ptr, arr_c.ctypes.data_as(ctypes.c_void_p), arr_c.nbytes
        )
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy H2D failed with aclError={rc}")

    def to_numpy(self, shape: tuple[int, ...] | None = None, dtype: Any = None) -> np.ndarray:
        shp = shape if shape is not None else self.shape
        dt = np.dtype(dtype) if dtype is not None else self.dtype
        out = np.empty(shp, dtype=dt)
        rc = self.rt.lib.spatialrt_ascend_memcpy_d2h(
            out.ctypes.data_as(ctypes.c_void_p), self.ptr, out.nbytes
        )
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy D2H failed with aclError={rc}")
        return out

    def free(self) -> None:
        if self.ptr and self.ptr.value:
            self.rt.lib.spatialrt_ascend_free(self.ptr)
            self.ptr = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


def pack_probes_rgb_two_plane(probes_rgb_u8: np.ndarray) -> np.ndarray:
    """Pack S<=128 probe RGB (`[P,6,S,S,3]` uint8) into the kernel's two-plane uint16 layout.

    Per face, plane 0 is `R | (G << 8)` and plane 1 is `B`, with each plane padded to a
    16-uint16 (32-byte) boundary so the plane-1 base is UB-Gather aligned for every S.
    S > 128 (UHD path) keeps the original 3-byte packed RGB layout and is returned as-is.
    """
    arr = np.asarray(probes_rgb_u8)
    if arr.ndim != 5 or arr.shape[-1] != 3 or arr.shape[2] > 128:
        return arr
    P, faces, S = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    s2 = S * S
    plane = (s2 + 15) & ~15
    u = np.ascontiguousarray(arr, dtype=np.uint16)
    lo = (u[..., 0] | (u[..., 1] << 8)).astype(np.uint16)
    hi = u[..., 2].astype(np.uint16)
    out = np.zeros((P, faces, 2 * plane), dtype=np.uint16)
    out[:, :, :s2] = lo.reshape(P, faces, s2)
    out[:, :, plane:plane + s2] = hi.reshape(P, faces, s2)
    return out


class SplitSpaceAscendSensor:
    """High-level O(1)-HBM 360-LightField + Dynamic Articulated Mesh RGB-D Sensor on Huawei Ascend NPU.

    Supports both zero-copy `torch_npu` tensors (`device="npu:0"`, launching asynchronously on AIV cores
    without preempting AIC Cube cores) and standalone NumPy / `NpuBuffer` execution.
    """

    def __init__(
        self,
        rt: AscendRuntime,
        probes_pos_cm: np.ndarray,
        probes_rgb_u8: np.ndarray,
        probes_rad_cm: np.ndarray,
        mesh: dict[str, np.ndarray] | None = None,
        width: int = 128,
        height: int = 128,
        fov_deg: float = 78.0,
        exposure_scale: float = 1.0,
        contact_shadow: bool = True,
        cams_per_world: int = 1,
    ) -> None:
        self.rt = rt
        self.P = int(probes_pos_cm.shape[0])
        if int(probes_rgb_u8.shape[0]) != self.P:
            raise ValueError(
                f"probes_rgb_u8 P mismatch: expected {self.P}, got {int(probes_rgb_u8.shape[0])}")
        if int(probes_rad_cm.shape[0]) != self.P:
            raise ValueError(
                f"probes_rad_cm P mismatch: expected {self.P}, got {int(probes_rad_cm.shape[0])}")
        self.S = int(probes_rgb_u8.shape[2])
        self.W = int(width)
        self.H = int(height)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.shadow_mode = 1 if contact_shadow else 0
        self.cams_per_world = int(cams_per_world)

        self.d_ppos = NpuBuffer(rt, np.ascontiguousarray(probes_pos_cm, dtype=np.float32))
        # S <= 128 SIMD path uses padded two-plane uint16 RGB layout; S > 128 UHD keeps 3-byte RGB.
        if self.S <= 128 and probes_rgb_u8.ndim == 5 and probes_rgb_u8.shape[-1] == 3:
            prgb_packed = pack_probes_rgb_two_plane(probes_rgb_u8)
            self.d_prgb = NpuBuffer(rt, np.ascontiguousarray(prgb_packed))
        else:
            self.d_prgb = NpuBuffer(rt, np.ascontiguousarray(probes_rgb_u8, dtype=np.uint8))
        self.d_prad = NpuBuffer(rt, np.ascontiguousarray(probes_rad_cm, dtype=np.float32))

        if mesh is not None and len(mesh.get("v_pos", ())) > 0:
            self.V = int(len(mesh["v_pos"]))
            self.T = int(len(mesh["tris"]))
            self.L = int(mesh.get("L", int(np.max(mesh["v_link"])) + 1))
            self.d_vpos = NpuBuffer(rt, np.ascontiguousarray(mesh["v_pos"], dtype=np.float32))
            self.d_vnrm = NpuBuffer(rt, np.ascontiguousarray(mesh["v_nrm"], dtype=np.float32))
            self.d_vcol = NpuBuffer(rt, np.ascontiguousarray(mesh["v_col"], dtype=np.float32))
            self.d_vlnk = NpuBuffer(rt, np.ascontiguousarray(mesh["v_link"], dtype=np.int32))
            self.d_tris = NpuBuffer(rt, np.ascontiguousarray(mesh["tris"], dtype=np.int32))
        else:
            self.V = self.T = self.L = 0
            self.d_vpos = self.d_vnrm = self.d_vcol = self.d_vlnk = self.d_tris = None

        self._d_pv: NpuBuffer | None = None
        self._d_cam: NpuBuffer | None = None
        self._d_pose: NpuBuffer | None = None
        self._d_out: NpuBuffer | None = None
        self._cap_n_cams = 0

    @classmethod
    def from_capsule(
        cls,
        capsule_path: str | Path,
        mesh: dict[str, np.ndarray] | None = None,
        width: int = 128,
        height: int = 128,
        fov_deg: float = 78.0,
        exposure_scale: float = 1.0,
        contact_shadow: bool = True,
        cams_per_world: int = 1,
        so_path: str | Path | None = None,
        device_id: int = 0,
    ) -> "SplitSpaceAscendSensor":
        rt = AscendRuntime(so_path=so_path, device_id=device_id)
        z = np.load(capsule_path, allow_pickle=False)
        ppos = z["probes_pos_cm"].astype(np.float32)
        prgb = z["probes_rgb_u8" if "probes_rgb_u8" in z.files else "probes_rgb"].astype(np.uint8)
        if "probes_rad_cm" in z.files:
            prad = z["probes_rad_cm"].astype(np.float32)
        else:
            prad = z["probes_rad_m_f16"].astype(np.float32) * 100.0
        return cls(
            rt=rt,
            probes_pos_cm=ppos,
            probes_rgb_u8=prgb,
            probes_rad_cm=prad,
            mesh=mesh,
            width=width,
            height=height,
            fov_deg=fov_deg,
            exposure_scale=exposure_scale,
            contact_shadow=contact_shadow,
            cams_per_world=cams_per_world,
        )

    def _ensure_pv(self, n_cams: int) -> int:
        if self.V <= 0:
            return 0
        need = max(64, n_cams * self.V * 32)
        if self._d_pv is None or self._d_pv.nbytes < need:
            self._d_pv = NpuBuffer(self.rt, nbytes=need)
        return self._d_pv.data_ptr()

    def render(
        self,
        cams_deg: Any,
        poses: Any = None,
        out: Any = None,
        stream: Any = None,
        cam_intrinsics: Any = None,
        link_mat_dr: Any = None,
        world_light_dr: Any = None,
        world_table_dr: Any = None,
    ) -> Any:
        """Render `[N_cams, H, W, 4]` FP16 RGB-D frames directly on Ascend AIV cores.

        If `cams_deg` is a `torch_npu` Tensor (`device.type == 'npu'`), executes zero-copy on
        `torch.npu.current_stream()` (or `stream`) and returns a `torch.float16` NPU tensor!
        Optional Visual DR tensors (all on the same NPU, contiguous float32; non-contiguous
        or CPU tensors are rejected with ValueError): cam_intrinsics [N,3],
        link_mat_dr [Nw,L,4], world_light_dr [Nw,4], world_table_dr [Nw,8].
        """
        has_dr = any(x is not None for x in (cam_intrinsics, link_mat_dr, world_light_dr, world_table_dr))
        is_torch_npu = hasattr(cams_deg, "data_ptr") and hasattr(cams_deg, "device") and getattr(cams_deg.device, "type", "") == "npu"
        if is_torch_npu:
            import torch
            import torch_npu  # noqa: F401

            cams_t = cams_deg.contiguous()
            n_cams = int(cams_t.shape[0])
            pose_ptr = 0
            if self.V > 0 and poses is not None:
                poses_t = poses.contiguous()
                pose_ptr = int(poses_t.data_ptr())
            if out is None:
                out = torch.empty((n_cams, self.H, self.W, 4), dtype=torch.float16, device=cams_t.device)
            s_ptr = ctypes.c_void_p(int(stream if stream is not None else torch.npu.current_stream(cams_t.device).npu_stream))
            if has_dr:
                # Validate device/dtype/shape/contiguity so a CPU tensor, malformed buffer,
                # or a temporary non-contiguous copy freed before the async kernel completes
                # cannot be passed as a device pointer.
                n_worlds = max(1, (n_cams + max(self.cams_per_world, 1) - 1) // max(self.cams_per_world, 1))

                def _dr_ptr(name, t, tail_shape, ndim, min_first):
                    if t is None:
                        return 0
                    if getattr(getattr(t, "device", None), "type", "") != "npu":
                        raise ValueError(f"{name} must be a torch NPU tensor")
                    if t.device != cams_t.device:
                        raise ValueError(f"{name} must be on the same device as cams_deg ({cams_t.device})")
                    if t.dtype != torch.float32:
                        raise ValueError(f"{name} must have dtype torch.float32")
                    if not t.is_contiguous():
                        raise ValueError(f"{name} must be contiguous (call .contiguous() on the caller side)")
                    if t.ndim != ndim or tuple(int(x) for x in t.shape[-len(tail_shape):]) != tail_shape:
                        raise ValueError(f"{name} expected shape [..., {', '.join(map(str, tail_shape))}], got {tuple(t.shape)}")
                    if int(t.shape[0]) < min_first:
                        raise ValueError(f"{name} first dimension must be >= {min_first}, got {int(t.shape[0])}")
                    if name == "link_mat_dr" and self.V > 0 and self.L > 0 and int(t.shape[1]) != self.L:
                        raise ValueError(f"link_mat_dr expected [Nw, {self.L}, 4], got {tuple(t.shape)}")
                    return int(t.data_ptr())

                ci = _dr_ptr("cam_intrinsics", cam_intrinsics, (3,), 2, n_cams)
                lm = _dr_ptr("link_mat_dr", link_mat_dr, (4,), 3, n_worlds)
                wl = _dr_ptr("world_light_dr", world_light_dr, (4,), 2, n_worlds)
                wt = _dr_ptr("world_table_dr", world_table_dr, (8,), 2, n_worlds)
                rc = self.rt.fn_lightfield_dr(
                    self.d_vpos.data_ptr() if self.d_vpos else 0,
                    self.d_vnrm.data_ptr() if self.d_vnrm else 0,
                    self.d_vcol.data_ptr() if self.d_vcol else 0,
                    self.d_vlnk.data_ptr() if self.d_vlnk else 0,
                    self.d_tris.data_ptr() if self.d_tris else 0,
                    self.d_ppos.data_ptr(),
                    self.d_prgb.data_ptr(),
                    self.d_prad.data_ptr(),
                    pose_ptr,
                    int(cams_t.data_ptr()),
                    0,
                    self._ensure_pv(n_cams),
                    0,
                    0,
                    int(out.data_ptr()),
                    self.P, self.S, n_cams, self.V, self.T, self.L, self.W, self.H,
                    self.fov_deg, self.exposure_scale, self.shadow_mode, 1, self.cams_per_world,
                    int(ci), int(lm), int(wl), int(wt), s_ptr,
                )
            else:
                rc = self.rt.fn_lightfield(
                    self.d_vpos.data_ptr() if self.d_vpos else 0,
                    self.d_vnrm.data_ptr() if self.d_vnrm else 0,
                    self.d_vcol.data_ptr() if self.d_vcol else 0,
                    self.d_vlnk.data_ptr() if self.d_vlnk else 0,
                    self.d_tris.data_ptr() if self.d_tris else 0,
                    self.d_ppos.data_ptr(),
                    self.d_prgb.data_ptr(),
                    self.d_prad.data_ptr(),
                    pose_ptr,
                    int(cams_t.data_ptr()),
                    0,
                    self._ensure_pv(n_cams),
                    0,
                    0,
                    int(out.data_ptr()),
                    self.P,
                    self.S,
                    n_cams,
                    self.V,
                    self.T,
                    self.L,
                    self.W,
                    self.H,
                    self.fov_deg,
                    self.exposure_scale,
                    self.shadow_mode,
                    1,
                    self.cams_per_world,
                    s_ptr,
                )
            if rc != 0:
                raise RuntimeError(f"spatialrt_ascend_render_lightfield_batch failed with rc={rc}")
            return out

        if has_dr:
            raise NotImplementedError("DR tensor arguments are only supported with torch_npu tensors.")
        cams_np = np.ascontiguousarray(cams_deg, dtype=np.float32)
        n_cams = int(cams_np.shape[0])
        if n_cams > self._cap_n_cams:
            self._d_cam = NpuBuffer(self.rt, shape=(n_cams, 6), dtype=np.float32)
            self._d_out = NpuBuffer(self.rt, shape=(n_cams, self.H, self.W, 4), dtype=np.float16)
            if self.L > 0:
                n_worlds = max(1, (n_cams + self.cams_per_world - 1) // self.cams_per_world)
                self._d_pose = NpuBuffer(self.rt, shape=(n_worlds, self.L, 7), dtype=np.float32)
            self._cap_n_cams = n_cams

        assert self._d_cam is not None and self._d_out is not None
        self._d_cam.copy_from_numpy(cams_np)
        pose_ptr = 0
        if self.V > 0 and poses is not None and self._d_pose is not None:
            self._d_pose.copy_from_numpy(np.ascontiguousarray(poses, dtype=np.float32))
            pose_ptr = self._d_pose.data_ptr()

        rc = self.rt.fn_lightfield(
            self.d_vpos.data_ptr() if self.d_vpos else 0,
            self.d_vnrm.data_ptr() if self.d_vnrm else 0,
            self.d_vcol.data_ptr() if self.d_vcol else 0,
            self.d_vlnk.data_ptr() if self.d_vlnk else 0,
            self.d_tris.data_ptr() if self.d_tris else 0,
            self.d_ppos.data_ptr(),
            self.d_prgb.data_ptr(),
            self.d_prad.data_ptr(),
            pose_ptr,
            self._d_cam.data_ptr(),
            0,
            self._ensure_pv(n_cams),
            0,
            0,
            self._d_out.data_ptr(),
            self.P,
            self.S,
            n_cams,
            self.V,
            self.T,
            self.L,
            self.W,
            self.H,
            self.fov_deg,
            self.exposure_scale,
            self.shadow_mode,
            1,
            self.cams_per_world,
            self.rt.stream,
        )
        if rc != 0:
            raise RuntimeError(f"spatialrt_ascend_render_lightfield_batch failed with rc={rc}")
        self.rt.synchronize()
        return self._d_out.to_numpy(shape=(n_cams, self.H, self.W, 4), dtype=np.float16)
