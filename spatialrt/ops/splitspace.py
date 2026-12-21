# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CUDA SplitSpace RGB-D Sensor & Dynamic Articulated Mesh Registry.

Implements both:
  1. `SplitSpaceSensor` (`RoboLabCudaCamera` drop-in compatible):
     360-deg Spherical Light-Field Capsule + Dynamic Articulated Link Z-Buffer Fusion
     with native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
  2. `GBufferSplitSpaceSensor`:
     Live UE 5.8.2 G-Buffer background + Batched CUDA Dynamic Link Z-Buffer Compositor.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .compiler import ensure_spatialrt_cuda_lib
from .color import ColorSpace, material_colors, validate_color_space
from .esdf import ESDFCollider
from .visual_dr import VisualDRCfg, VisualDRController

TILE_SZ = 16
MAX_TILE_TRIS = 4096
CUDA_MAX_GRID_Y = 65535


@dataclass
class SplitSpaceCameraCfg:
    """Camera configuration compatible with Isaac Lab's `TiledCameraCfg` (`ros` and `opengl` conventions)."""

    capsule_path: str | Path
    width: int = 128
    height: int = 128
    fov_deg: float = 78.0
    offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12)
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    convention: str = "ros"  # "ros" (+X fwd, +Y left, +Z up) or "opengl" (-Z fwd, +X right, +Y up)
    max_depth_m: float = 25.0
    exposure_scale: float = 0.98
    contact_shadow: bool = False
    cams_per_world: int = 1
    max_scratch_cams: int = 8192
    visual_dr: VisualDRCfg | None = None

    @classmethod
    def from_pinhole_params(
        cls,
        capsule_path: str | Path,
        width: int,
        height: int,
        focal_length: float,
        horizontal_aperture: float,
        offset_pos: tuple[float, float, float],
        offset_quat_wxyz: tuple[float, float, float, float],
        convention: str = "opengl",
        cams_per_world: int = 1,
    ) -> "SplitSpaceCameraCfg":
        hfov_deg = 2.0 * math.atan(0.5 * float(horizontal_aperture) / max(float(focal_length), 1e-6)) * (180.0 / math.pi)
        return cls(
            capsule_path=capsule_path,
            width=width,
            height=height,
            fov_deg=hfov_deg,
            offset_pos=offset_pos,
            offset_quat_wxyz=offset_quat_wxyz,
            convention=convention,
            cams_per_world=cams_per_world,
        )


@dataclass
class _CameraDataCompat:
    output: dict[str, torch.Tensor]
    pos_w: torch.Tensor
    quat_w_ros: torch.Tensor
    focal_px: torch.Tensor | None = None
    principal_point_px: torch.Tensor | None = None
    fov_deg: torch.Tensor | None = None
    intrinsic_matrices: torch.Tensor | None = None


class DynamicMeshRegistry:
    """RH meter-space meshes with normalized sRGB color inputs by default.

    Declare ``color_space="linear"`` for already-linear albedo. Color-space
    conversion and validation happen at registration, never per render call.
    """

    def __init__(self) -> None:
        self._v_pos: list[np.ndarray] = []
        self._v_nrm: list[np.ndarray] = []
        self._v_col: list[np.ndarray] = []
        self._v_link: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._v_offset: int = 0
        self.num_links: int = 0
        self.link_names: list[str] = []

    def add_link_mesh(
        self,
        verts_m: np.ndarray,
        tris: np.ndarray,
        color_rgb: tuple[float, float, float] = (0.82, 0.84, 0.88),
        roughness: float = 0.40,
        vertex_colors_rgb: np.ndarray | None = None,
        vertex_normals_m: np.ndarray | None = None,
        vertex_roughness: np.ndarray | None = None,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        """Register an RH, meter-space mesh.

        color_rgb and vertex_colors_rgb use color_space for every material mode.
        Defaults to normalized sRGB; already-linear albedo needs explicit
        color_space="linear". Unlit materials (-1.5 <= roughness < 0) bypass
        lighting/tone mapping. Roughness below -1.5 selects a separate oak palette.
        """
        validate_color_space(color_space)
        v_m = np.asarray(verts_m, dtype=np.float32).reshape(-1, 3)
        f_i = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        if len(v_m) == 0 or len(f_i) == 0:
            return self.add_box_link(
                (0.001, 0.001, 0.001), color_rgb=color_rgb, roughness=roughness,
                name=name, color_space=color_space,
            )

        v_lh = np.empty_like(v_m)
        v_lh[:, 0] = v_m[:, 0] * 100.0
        v_lh[:, 1] = -v_m[:, 1] * 100.0
        v_lh[:, 2] = v_m[:, 2] * 100.0
        f_lh = f_i[:, [0, 2, 1]].copy()

        p0, p1, p2 = v_lh[f_lh[:, 0]], v_lh[f_lh[:, 1]], v_lh[f_lh[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        auto_nrm = np.zeros_like(v_lh)
        np.add.at(auto_nrm, f_lh[:, 0], fn)
        np.add.at(auto_nrm, f_lh[:, 1], fn)
        np.add.at(auto_nrm, f_lh[:, 2], fn)
        auto_nrm /= np.maximum(np.linalg.norm(auto_nrm, axis=1, keepdims=True), 1e-8)

        if vertex_normals_m is not None and len(vertex_normals_m) == len(v_m):
            nm = np.asarray(vertex_normals_m, dtype=np.float32).reshape(len(v_m), 3)
            nrm = np.stack([nm[:, 0], -nm[:, 1], nm[:, 2]], axis=-1)
            n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
            bad = n_len[:, 0] < 1e-6
            nrm = nrm / np.maximum(n_len, 1e-8)
            if np.any(bad):
                nrm[bad] = auto_nrm[bad]
        else:
            nrm = auto_nrm

        if vertex_roughness is not None:
            vr = np.asarray(vertex_roughness, dtype=np.float32)
            if vr.shape not in ((len(v_lh),), (len(v_lh), 1)):
                raise ValueError(f"vertex_roughness must have shape ({len(v_lh)},) or ({len(v_lh)}, 1)")
            vr = vr.reshape(len(v_lh), 1)
        else:
            vr = np.full((len(v_lh), 1), float(roughness), dtype=np.float32)
        if not np.isfinite(vr).all():
            raise ValueError("roughness must contain only finite values")

        if vertex_colors_rgb is not None:
            vc = np.asarray(vertex_colors_rgb, dtype=np.float32)
            if vc.shape != (len(v_lh), 3):
                raise ValueError(f"vertex_colors_rgb must have shape ({len(v_lh)}, 3), got {vc.shape}")
        else:
            color = np.asarray(color_rgb, dtype=np.float32)
            if color.shape != (3,):
                raise ValueError(f"color_rgb must have shape (3,), got {color.shape}")
            vc = np.tile(color, (len(v_lh), 1))
        col = np.concatenate([material_colors(vc, vr[:, 0], color_space), vr], axis=1)

        lid = self.num_links
        self._v_pos.append(v_lh)
        self._v_nrm.append(nrm)
        self._v_col.append(col)
        self._v_link.append(np.full((len(v_lh),), lid, dtype=np.int32))
        self._tris.append(f_lh + self._v_offset)
        self._v_offset += len(v_lh)
        self.num_links += 1
        self.link_names.append(name or f"link_{lid}")
        return lid

    def add_box_link(
        self,
        size_xyz_m: tuple[float, float, float],
        color_rgb: tuple[float, float, float] = (0.85, 0.38, 0.15),
        roughness: float = 0.42,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        hx, hy, hz = 0.5 * size_xyz_m[0], 0.5 * size_xyz_m[1], 0.5 * size_xyz_m[2]
        verts = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=roughness, name=name, color_space=color_space,
        )

    def add_cylinder_link(
        self,
        radius_m: float,
        height_m: float,
        segs: int = 20,
        color_rgb: tuple[float, float, float] = (0.72, 0.74, 0.78),
        roughness: float = 0.32,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * height_m
        vb = np.stack([radius_m * ca, radius_m * sa, np.full(segs, -hz)], axis=1)
        vt = np.stack([radius_m * ca, radius_m * sa, np.full(segs, hz)], axis=1)
        verts = np.concatenate([vb, vt, [[0.0, 0.0, -hz]], [[0.0, 0.0, hz]]], axis=0).astype(np.float32)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, j, segs + j], [i, segs + j, segs + i], [cb, j, i], [ct, segs + i, segs + j]])
        return self.add_link_mesh(
            verts, np.asarray(tris, dtype=np.int32), color_rgb=color_rgb,
            roughness=roughness, name=name, color_space=color_space,
        )

    def add_procedural_tabletop(
        self,
        size_xy_m: tuple[float, float] = (1.20, 1.40),
        thickness_m: float = 0.04,
        z_top_m: float = 0.0,
        color_rgb: tuple[float, float, float] = (0.76, 0.60, 0.42),
        name: str = "procedural_tabletop",
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        """Adds a zero-texture-VRAM 3D procedural tabletop link (`roughness=-2.0` tag) supporting per-world Visual DR."""
        hx, hy = 0.5 * float(size_xy_m[0]), 0.5 * float(size_xy_m[1])
        z0, z1 = float(z_top_m) - float(thickness_m), float(z_top_m)
        verts = np.array([
            [-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0],
            [-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=-2.0, name=name, color_space=color_space,
        )

    def build_dict(self) -> dict[str, np.ndarray | int]:
        if self.num_links == 0:
            self.add_box_link((0.01, 0.01, 0.01), name="_dummy_hidden")
        return {
            "num_links": self.num_links,
            "num_verts": int(self._v_offset),
            "num_tris": int(sum(len(t) for t in self._tris)),
            "v_pos": np.concatenate(self._v_pos, axis=0).astype(np.float32),
            "v_nrm": np.concatenate(self._v_nrm, axis=0).astype(np.float32),
            "v_col": np.concatenate(self._v_col, axis=0).astype(np.float32),
            "v_link": np.concatenate(self._v_link, axis=0).astype(np.int32),
            "tris": np.concatenate(self._tris, axis=0).astype(np.int32),
        }


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., :1]
    qv = q[..., 1:]
    tt = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * tt + torch.linalg.cross(qv, tt, dim=-1)


class _CudaRgbTexture:
    def __init__(self, lib: ctypes.CDLL, handle: int, rgba: torch.Tensor, dev: torch.device) -> None:
        self.lib = lib
        self.handle = handle
        self.rgba = rgba
        self.dev = dev

    def close(self) -> None:
        if self.handle:
            h = self.handle
            self.handle = 0
            if torch.cuda.is_initialized():
                with torch.cuda.device(self.dev):
                    self.lib.spatialrt_cuda_destroy_rgb_texture(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _CudaProbeTexArray:
    """Owns hardware RGBA8 2D-layered RGB cudaArray + texture object and compact FP16 meter depth buffer."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        array_handle: int,
        tex_rgb: int,
        probes_rad_f16: torch.Tensor,
        dev: torch.device,
    ) -> None:
        self.lib = lib
        self.array_handle = array_handle
        self.tex_rgb = tex_rgb
        self.probes_rad_f16 = probes_rad_f16
        self.dev = dev

    def close(self) -> None:
        if self.array_handle or self.tex_rgb:
            arr, tex = self.array_handle, self.tex_rgb
            self.array_handle = 0
            self.tex_rgb = 0
            if torch.cuda.is_initialized():
                with torch.cuda.device(self.dev):
                    self.lib.spatialrt_cuda_destroy_probe_tex_array(arr, tex)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _compute_v4_scratch_plan(
    dev: torch.device,
    num_envs: int,
    cams_per_world: int,
    has_dyn: bool,
    V: int,
    T: int,
    H: int,
    W: int,
    num_tiles: int,
    max_scratch_cap: int,
) -> tuple[int, int, bool]:
    """Computes L2-cache-aware chunk size, dynamic max_tile_tris, and uint16/int32 tile index flag."""
    if not has_dyn or V <= 0 or T <= 0:
        # Static scenes use flat 1D grids (no 65,535 gridDim.y cap) and only 80B/cam cam_scratch.
        return max(1, int(num_envs)), 1, True

    # Each original triangle can produce two clipped pieces; entries encode tid * 2 + piece.
    max_entries = 2 * T
    max_tile_tris = min(MAX_TILE_TRIS, max(32, ((max_entries + 31) // 32) * 32))
    tile_list_is_u16 = bool(max_entries <= 65536)
    elem_bytes = 2 if tile_list_is_u16 else 4

    pv_b = max(1, V) * 32
    counts_b = num_tiles * 4
    active_tl_b = min(max_entries, max_tile_tris) * 4 * elem_bytes
    working_per_cam = max(1, pv_b + counts_b + active_tl_b + 80)
    alloc_per_cam = max(1, num_tiles * max_tile_tris * elem_bytes + pv_b + counts_b + 80)

    try:
        props = torch.cuda.get_device_properties(dev)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or (4 * 1024 * 1024))
        sm_count = int(getattr(props, "multi_processor_count", 64) or 64)
    except Exception:
        l2_bytes = 4 * 1024 * 1024
        sm_count = 64

    try:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        out_bytes = num_envs * H * W * 8
        budget_bytes = max(64 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
        vram_cap = max(cams_per_world, budget_bytes // alloc_per_cam)
    except Exception:
        vram_cap = max_scratch_cap

    # Size chunks so active vertex/tile working set fits in on-chip L2 while saturating all SMs.
    l2_target = max(cams_per_world, int((l2_bytes * 0.65) // working_per_cam))
    min_sat = max(cams_per_world, (sm_count * 8 + max(1, num_tiles) - 1) // max(1, num_tiles))
    target_cams = min(num_envs, max_scratch_cap, vram_cap, max(l2_target, min_sat))
    aligned = max(cams_per_world, (target_cams // cams_per_world) * cams_per_world)
    return min(num_envs, aligned), max_tile_tris, tile_list_is_u16


class SplitSpaceSensor:
    """High-throughput Pure-CUDA SplitSpace RGB-D Sensor (`sm_80` / `sm_86` / `sm_89` / `sm_90+`).

    Drop-in compatible with Isaac Lab 2.x & 3.0 (`SensorBase` / `TiledCamera`), MuJoCo, AirSim,
    and OpenFlyV2, while supporting native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
    """

    def __new__(
        cls,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, torch.Tensor] | None = None,
        visual_dr: VisualDRCfg | None = None,
    ) -> "SplitSpaceSensor":
        if cls is SplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalSplitSpaceSensor

            return object.__new__(MetalSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, torch.Tensor] | None = None,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)  # Total camera streams N_cams = N_worlds * cams_per_world
        self.cams_per_world = max(1, int(cfg.cams_per_world))
        self.num_worlds = max(1, (self.num_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.dev = torch.device(device)

        lib_path = ensure_spatialrt_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.spatialrt_cuda_render_lightfield_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 7
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_lightfield_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 11
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self.lib.spatialrt_cuda_create_rgb_texture.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
        ]
        self.lib.spatialrt_cuda_create_rgb_texture.restype = ctypes.c_int
        self.lib.spatialrt_cuda_destroy_rgb_texture.argtypes = [ctypes.c_uint64]
        self.lib.spatialrt_cuda_destroy_rgb_texture.restype = ctypes.c_int

        self.lib.spatialrt_cuda_create_probe_tex_array.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p,
        ]
        self.lib.spatialrt_cuda_create_probe_tex_array.restype = ctypes.c_int
        self.lib.spatialrt_cuda_destroy_probe_tex_array.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64
        ]
        self.lib.spatialrt_cuda_destroy_probe_tex_array.restype = ctypes.c_int

        self._fn_prep_cams = self.lib.spatialrt_cuda_prepare_isaac_cameras
        self._fn_prep_cams.argtypes = (
            [ctypes.c_void_p] * 9
            + [ctypes.c_int] * 3
            + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
            + [ctypes.c_float] * 7
            + [ctypes.c_int] * 3
            + [ctypes.c_void_p]
        )
        self._fn_prep_cams.restype = ctypes.c_int

        self._fn_conv_links = self.lib.spatialrt_cuda_convert_rh_links
        self._fn_conv_links.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fn_conv_links.restype = ctypes.c_int

        self._fn_v4 = self.lib.spatialrt_cuda_render_lightfield_v4_batch
        self._fn_v4.argtypes = (
            [ctypes.c_void_p] * 9
            + [ctypes.c_uint64] * 2
            + [ctypes.c_void_p] * 11
            + [ctypes.c_int] * 12
            + [ctypes.c_float] * 3
            + [ctypes.c_int] * 3
            + [ctypes.c_void_p]
        )
        self._fn_v4.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        self._has_user_dyn = dynamic_meshes is not None and dynamic_meshes.num_links > 0
        reg = dynamic_meshes if self._has_user_dyn else DynamicMeshRegistry()
        md = reg.build_dict()
        self.link_names = list(reg.link_names)

        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.W = int(cfg.width)
        self.H = int(cfg.height)

        with torch.cuda.device(self.dev):
            if shared_scene_tensors is not None:
                self.probes_pos = shared_scene_tensors["probes_pos"]
                self.probes_rgb = shared_scene_tensors["probes_rgb"]
                self.probes_rad = shared_scene_tensors["probes_rad"]
                self.esdf_collider: ESDFCollider | None = shared_scene_tensors.get("esdf_collider")  # type: ignore[assignment]
                self.has_esdf = self.esdf_collider is not None
                self.v_pos = shared_scene_tensors.get("v_pos")
                self.v_nrm = shared_scene_tensors.get("v_nrm")
                self.v_col = shared_scene_tensors.get("v_col")
                self.v_link = shared_scene_tensors.get("v_link")
                self.tris = shared_scene_tensors.get("tris")
            else:
                cap = np.load(Path(cfg.capsule_path), allow_pickle=False)
                if "probes_pos_cm" in cap.files:
                    p_pos_cm = cap["probes_pos_cm"].astype(np.float32)
                else:
                    pm = cap["probes_pos_m"].astype(np.float32)
                    p_pos_cm = np.stack([pm[:, 0] * 100.0, -pm[:, 1] * 100.0, pm[:, 2] * 100.0], axis=-1)
                p_rgb = cap["probes_rgb_u8"].astype(np.uint8)
                p_rad_cm = (
                    cap["probes_rad_cm"].astype(np.float32)
                    if "probes_rad_cm" in cap.files
                    else (cap["probes_rad_m"].astype(np.float32) * 100.0)
                )
                self.probes_pos = torch.from_numpy(p_pos_cm).to(self.dev).contiguous()
                self.probes_rgb = torch.from_numpy(p_rgb).to(self.dev).contiguous()
                self.probes_rad = torch.from_numpy(p_rad_cm).to(self.dev).contiguous()
                self.has_esdf = "esdf_m" in cap.files and "esdf_bounds_m" in cap.files
                if self.has_esdf:
                    self.esdf_collider = ESDFCollider(cap["esdf_m"], cap["esdf_bounds_m"], device=self.dev)
                else:
                    self.esdf_collider = None
                self.v_pos = None

            if self.v_pos is None:
                self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
                self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
                self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
                self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
                self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            self.P = int(self.probes_pos.shape[0])
            self.S = int(self.probes_rgb.shape[2])
            self._has_tabletop = bool((self.v_col[:, 3] < -1.5).any().item()) if self._has_user_dyn else False

            probe_arr_owner = shared_scene_tensors.get("probe_tex_array_owner") if shared_scene_tensors is not None else None
            legacy_owner = shared_scene_tensors.get("rgb_texture_owner") if shared_scene_tensors is not None else None
            if probe_arr_owner is None and self.P * 6 <= 2048 and self.S <= 16384:
                arr_h = ctypes.c_uint64()
                rgb_h = ctypes.c_uint64()
                rad_f16 = torch.empty((self.P, 6, self.S, self.S), dtype=torch.float16, device=self.dev)
                init_stream = torch.cuda.current_stream(self.dev).cuda_stream
                err = self.lib.spatialrt_cuda_create_probe_tex_array(
                    self.probes_rgb.data_ptr(),
                    self.probes_rad.data_ptr(),
                    rad_f16.data_ptr(),
                    self.P,
                    self.S,
                    ctypes.byref(arr_h),
                    ctypes.byref(rgb_h),
                    init_stream,
                )
                if err == 0 and rgb_h.value != 0:
                    probe_arr_owner = _CudaProbeTexArray(self.lib, arr_h.value, rgb_h.value, rad_f16, self.dev)

            if probe_arr_owner is None and legacy_owner is None:
                # Fallback for >341-probe city capsules exceeding CUDA 2048 layered texture limit
                tex_w = 6 * self.S
                tex_h = self.P * self.S
                pitch_px = ((tex_w + 7) // 8) * 8
                if tex_w <= 65000 and tex_h <= 65000:
                    rgba = torch.empty((tex_h, pitch_px, 4), dtype=torch.uint8, device=self.dev)
                    rgba[:, :tex_w, :3] = self.probes_rgb.permute(0, 2, 1, 3, 4).reshape(tex_h, tex_w, 3)
                    rgba[:, :tex_w, 3] = 255
                    if pitch_px > tex_w:
                        rgba[:, tex_w:, :] = 0
                    handle = ctypes.c_uint64()
                    error = self.lib.spatialrt_cuda_create_rgb_texture(
                        rgba.data_ptr(), tex_w, tex_h, pitch_px * 4, ctypes.byref(handle)
                    )
                    if error == 0:
                        legacy_owner = _CudaRgbTexture(self.lib, handle.value, rgba, self.dev)

            self._probe_tex_array_owner: _CudaProbeTexArray | None = probe_arr_owner
            self._rgb_texture_owner: _CudaRgbTexture | None = legacy_owner
            if probe_arr_owner is not None:
                self._rgb_texture = probe_arr_owner.tex_rgb
            else:
                self._rgb_texture = legacy_owner.handle if legacy_owner is not None else 0

            self._offset_pos = torch.tensor(cfg.offset_pos, dtype=torch.float32, device=self.dev).view(1, 3)
            oq = torch.tensor(cfg.offset_quat_wxyz, dtype=torch.float32, device=self.dev)
            oq_norm = oq / torch.linalg.norm(oq).clamp_min(1e-8)
            self._offset_quat = oq_norm.view(1, 4)
            self._off_pos_xyz = (float(cfg.offset_pos[0]), float(cfg.offset_pos[1]), float(cfg.offset_pos[2]))
            oq_cpu = oq_norm.detach().cpu().tolist()
            self._off_quat_wxyz = (float(oq_cpu[0]), float(oq_cpu[1]), float(oq_cpu[2]), float(oq_cpu[3]))
            self._is_opengl = 1 if cfg.convention.lower() == "opengl" else 0

            if self._is_opengl:
                self._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.dev)
            else:
                self._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            self._scratch_cams, self._max_tile_tris, self._tile_list_is_u16 = _compute_v4_scratch_plan(
                self.dev,
                self.num_envs,
                self.cams_per_world,
                self._has_user_dyn,
                self.V,
                self.T,
                self.H,
                self.W,
                num_tiles,
                int(cfg.max_scratch_cams),
            )
            self._scratch_worlds = max(1, (self._scratch_cams + self.cams_per_world - 1) // self.cams_per_world)

            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty(
                (self._scratch_cams, max(1, self.V), 8) if self._has_user_dyn else (1, 1, 8),
                dtype=torch.float32,
                device=self.dev,
            )
            self.tile_counts = torch.empty(
                (self._scratch_cams * num_tiles,) if self._has_user_dyn else (1,),
                dtype=torch.int32,
                device=self.dev,
            )
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * self._max_tile_tris,) if self._has_user_dyn else (1,),
                dtype=torch.uint16 if self._tile_list_is_u16 else torch.int32,
                device=self.dev,
            )
            self._lh_poses_scratch = torch.empty(
                (self._scratch_worlds, self.num_links, 7) if self._has_user_dyn else (1, 1, 7),
                dtype=torch.float32,
                device=self.dev,
            )
            self.out_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None
            self.out_rgb_u8: torch.Tensor | None = None

            self._dummy_lh_poses = torch.zeros((1, self.num_links, 7), dtype=torch.float32, device=self.dev)
            self._dummy_lh_poses[:, :, 2] = -999999.0
            self._dummy_lh_poses[:, :, 6] = 1.0

            self._pos_w_buf = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
            self._quat_w_ros_buf = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev)
            self.data = _CameraDataCompat(
                output={},
                pos_w=self._pos_w_buf,
                quat_w_ros=self._quat_w_ros_buf,
            )

            eff_dr_cfg = visual_dr if visual_dr is not None else cfg.visual_dr
            self.visual_dr: VisualDRController | None = None
            if eff_dr_cfg is not None and eff_dr_cfg.enabled:
                self.visual_dr = VisualDRController(
                    cfg=eff_dr_cfg,
                    num_cams=self.num_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=float(cfg.fov_deg),
                    max_depth_m=float(cfg.max_depth_m),
                    device=self.dev,
                    allow_cam_geom_dr=True,
                )
                if eff_dr_cfg.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )
                self._sync_camera_data_intrinsics()

    # ---- Isaac Lab 2.x & 3.0 SensorBase / TiledCamera Drop-In Compatibility Interface ----
    has_debug_vis_implementation: bool = False
    supports_batch_update: bool = False
    is_initialized: bool = True
    _is_visualizing: bool = False

    @property
    def device(self) -> str:
        return str(self.dev)

    @property
    def num_instances(self) -> int:
        return self.num_envs

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.H, self.W)

    def _sync_camera_data_intrinsics(self) -> None:
        if self.visual_dr is not None:
            self.data.focal_px = self.visual_dr.cam_intrinsics[:, 0]
            self.data.principal_point_px = self.visual_dr.cam_intrinsics[:, 1:3]
            self.data.fov_deg = self.visual_dr.fov_deg_eff
            self.data.intrinsic_matrices = self.visual_dr.build_intrinsic_matrices()

    def reset(self, env_ids=None, seed: int | None = None, *args, cam_ids=None, **kwargs) -> None:
        if self.visual_dr is not None:
            seed_val = int(seed) if (isinstance(seed, int) and not isinstance(seed, bool)) else None
            self.visual_dr.reset(env_ids=env_ids, seed=seed_val, cam_ids=cam_ids)
            self._sync_camera_data_intrinsics()

    def update(self, dt: float = 0.0, force_recompute: bool = False, *args, **kwargs) -> None:
        pass

    def set_debug_vis(self, debug_vis: bool) -> bool:
        return False

    def _clear_callbacks(self) -> None:
        pass

    def export_shared_tensors(self) -> dict[str, object]:
        """Shares static LightField + dynamic link mesh buffers across multi-camera rigs with 0 extra VRAM."""
        return {
            "probes_pos": self.probes_pos,
            "probes_rgb": self.probes_rgb,
            "probes_rad": self.probes_rad,
            "probe_tex_array_owner": self._probe_tex_array_owner,
            "rgb_texture_owner": self._rgb_texture_owner,
            "esdf_collider": self.esdf_collider,
            "v_pos": self.v_pos,
            "v_nrm": self.v_nrm,
            "v_col": self.v_col,
            "v_link": self.v_link,
            "tris": self.tris,
        }

    def convert_rh_cam_to_cuda_deg(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pos_loc = base_pos_w - env_origins if env_origins is not None else base_pos_w
        q_base = F.normalize(base_quat_wxyz, dim=-1)
        n = pos_loc.shape[0]
        if self.visual_dr is not None and self.visual_dr.cfg.has_cam_extrinsics_dr:
            off_pos = self._offset_pos + self.visual_dr.ext_pos_delta_m[:n]
            off_quat = F.normalize(_quat_mul_wxyz(self._offset_quat.expand(n, 4), self.visual_dr.ext_quat_delta[:n]), dim=-1)
        else:
            off_pos = self._offset_pos.expand_as(pos_loc)
            off_quat = self._offset_quat.expand_as(q_base)
        cam_pos_m = pos_loc + _quat_rotate_wxyz(q_base, off_pos)
        cam_q = F.normalize(_quat_mul_wxyz(q_base, off_quat), dim=-1)

        self.data.pos_w = cam_pos_m + (env_origins if env_origins is not None else 0.0)
        self.data.quat_w_ros = cam_q

        n = cam_pos_m.shape[0]
        f_rh = _quat_rotate_wxyz(cam_q, self._basis_fwd.expand(n, 3))
        r_rh = _quat_rotate_wxyz(cam_q, self._basis_rgt.expand(n, 3))
        u_rh = _quat_rotate_wxyz(cam_q, self._basis_up.expand(n, 3))

        fx, fy, fz = f_rh[:, 0], -f_rh[:, 1], f_rh[:, 2]
        rz = r_rh[:, 2]
        uz = u_rh[:, 2]

        rad2deg = 180.0 / 3.141592653589793
        pitch_deg = torch.asin(fz.clamp(-1.0, 1.0)) * rad2deg
        yaw_deg = torch.atan2(fy, fx) * rad2deg
        roll_deg = torch.atan2(-rz, uz) * rad2deg

        return torch.stack([
            cam_pos_m[:, 0] * 100.0,
            -cam_pos_m[:, 1] * 100.0,
            cam_pos_m[:, 2] * 100.0,
            pitch_deg,
            yaw_deg,
            roll_deg,
        ], dim=-1).contiguous()

    @staticmethod
    def convert_rh_links_to_cuda(
        link_states_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Converts right-handed meter poses `[N_worlds, L, 7]` (`xyz_m, qw, qx, qy, qz`) to CUDA kernel coordinates."""
        pos_m = link_states_w[:, :, :3]
        if env_origins is not None:
            pos_m = pos_m - env_origins.unsqueeze(1)
        q_wxyz = F.normalize(link_states_w[:, :, 3:7], dim=-1)
        qw, qx, qy, qz = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
        return torch.stack([
            pos_m[..., 0] * 100.0,
            -pos_m[..., 1] * 100.0,
            pos_m[..., 2] * 100.0,
            -qx,
            qy,
            -qz,
            qw,
        ], dim=-1).contiguous()

    # Keep exact alias for RoboLab / Isaac Lab compatibility
    convert_isaac_links_to_cuda = convert_rh_links_to_cuda

    def _apply_sensor_post_dr(self, clean_rgbd: torch.Tensor, stream: int) -> torch.Tensor:
        assert self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr
        n_cams = int(clean_rgbd.shape[0])
        if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
            self.out_obs_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
        obs_buf = self.out_obs_rgbd_f16[:n_cams]
        dr = self.visual_dr
        cfg_dr = dr.cfg
        en_photo = 1 if (cfg_dr.enable_photometric_dr and dr.photo_params is not None) else 0
        en_depth = 1 if (cfg_dr.enable_depth_dr and dr.depth_params is not None) else 0
        need_halo = 1 if cfg_dr.needs_halo_tile else 0
        seed_u64 = int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF
        f_idx = int(dr.frame_idx) & 0xFFFFFFFF

        pp_ptr = dr.photo_params[:n_cams].data_ptr() if (en_photo and dr.photo_params is not None) else 0
        dp_ptr = dr.depth_params[:n_cams].data_ptr() if (en_depth and dr.depth_params is not None) else 0
        bs_ptr = dr.cam_base_seeds[:n_cams].data_ptr() if dr.cam_base_seeds is not None else 0
        fi_ptr = dr.cam_frame_indices[:n_cams].data_ptr() if dr.cam_frame_indices is not None else 0
        err = self._fn_sensor_dr(
            clean_rgbd.data_ptr(),
            obs_buf.data_ptr(),
            pp_ptr,
            dp_ptr,
            bs_ptr,
            fi_ptr,
            n_cams,
            self.W,
            self.H,
            en_photo,
            en_depth,
            need_halo,
            0,
            seed_u64,
            f_idx,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"SpatialRT Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
        dr.frame_idx += 1
        if dr.cam_frame_indices is not None:
            dr.cam_frame_indices[:n_cams].add_(1)
        return obs_buf

    def _active_probe_tex_handles(self) -> tuple[int, int, int]:
        if self._rgb_texture != 0 and self._probe_tex_array_owner is not None:
            return (
                int(self._probe_tex_array_owner.probes_rad_f16.data_ptr()),
                int(self._probe_tex_array_owner.tex_rgb),
                0,
            )
        return 0, 0, int(self._rgb_texture)

    def render_raw_cuda(
        self,
        cam_deg_gpu: torch.Tensor,
        lh_poses_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        cams_per_world: int | None = None,
        apply_sensor_dr: bool = True,
        max_depth_m: float = 0.0,
    ) -> torch.Tensor:
        """Direct low-level CUDA launch with `[N_cams, 6]` camera poses and `[N_worlds, L, 7]` link poses.

        Note: Decoupled FP16 sensor post-DR (`enable_photometric_dr` / `enable_depth_dr`) runs when
        `rgbd=True` and `apply_sensor_dr=True`; `rgbd=False` outputs raw 3D-rendered `uint8` RGB directly.
        """
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.num_envs, f"Requested n_cams={n_cams} > max_envs={self.num_envs}"
        k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
        has_dyn = self._has_user_dyn and lh_poses_gpu is not None
        if has_dyn:
            poses_buf = lh_poses_gpu.contiguous()
            v_cnt, t_cnt = self.V, self.T
        else:
            poses_buf = self._dummy_lh_poses
            v_cnt, t_cnt = 0, 0

        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty((self.num_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            out_buf = self.out_rgb_u8[:n_cams]

        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        step = max(k_cams, (self._scratch_cams // k_cams) * k_cams) if self._scratch_cams >= k_cams else self._scratch_cams
        rad_f16_ptr, rgb_layered_tex, leg_tex = self._active_probe_tex_handles()

        dr = self.visual_dr if (self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr) else None
        has_intr = dr is not None and dr.cfg.has_cam_intrinsics_dr
        has_tbl_i = 1 if (has_dyn and self._has_tabletop) else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        sh_i = 1 if self.cfg.contact_shadow else 0
        mode_i = 1 if rgbd else 0
        fov_f = float(self.cfg.fov_deg)
        exp_f = float(self.cfg.exposure_scale)
        max_d_f = float(max_depth_m)

        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            poses_chunk = poses_buf[w_s:w_e] if has_dyn else poses_buf
            intr_ptr = dr.cam_intrinsics[s:e].data_ptr() if (dr is not None and has_intr) else 0
            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.world_table_dr is not None) else 0
            err = self._fn_v4(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                rad_f16_ptr,
                rgb_layered_tex,
                leg_tex,
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                intr_ptr,
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                self.P,
                self.S,
                chunk_n,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                0,
                fov_f,
                exp_f,
                max_d_f,
                sh_i,
                mode_i,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT SplitSpace CUDA v4 kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return self._apply_sensor_post_dr(out_buf, stream)
        return out_buf

    def render_from_isaac_states(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        dynamic_link_states_w: torch.Tensor | None = None,
        preconverted_lh_poses: torch.Tensor | None = None,
        cams_per_world: int | None = None,
        return_clean: bool = False,
    ) -> torch.Tensor:
        """Renders `[N_cams, H, W, 4]` FP16 RGB-D directly in GPU HBM from right-handed meter poses."""
        bp = base_pos_w if (base_pos_w.dtype == torch.float32 and base_pos_w.stride(-1) == 1) else base_pos_w.to(torch.float32).contiguous()
        bq = base_quat_wxyz if (base_quat_wxyz.dtype == torch.float32 and base_quat_wxyz.stride(-1) == 1) else base_quat_wxyz.to(torch.float32).contiguous()
        n_cams = max(int(bp.shape[0]), int(bq.shape[0]))
        if bp.shape[0] not in (1, n_cams) or bq.shape[0] not in (1, n_cams):
            raise ValueError(
                f"base_pos_w (shape {tuple(bp.shape)}) and base_quat_wxyz (shape {tuple(bq.shape)}) "
                "must share leading batch size or broadcast from 1."
            )
        assert n_cams <= self.num_envs, f"Requested n_cams={n_cams} > max_envs={self.num_envs}"
        k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        bp_s0 = 0 if bp.shape[0] == 1 else int(bp.stride(0))
        bq_s0 = 0 if bq.shape[0] == 1 else int(bq.stride(0))
        if env_origins is not None:
            eo = env_origins if (env_origins.dtype == torch.float32 and env_origins.stride(-1) == 1) else env_origins.to(torch.float32).contiguous()
            if eo.ndim == 1 and eo.shape[0] == 3:
                eo = eo.unsqueeze(0)
            if eo.ndim != 2 or eo.shape[1] != 3 or eo.shape[0] not in (1, n_cams):
                raise ValueError(
                    f"env_origins must have shape (3,), (1, 3), or ({n_cams}, 3), got {tuple(env_origins.shape)}."
                )
            eo_s0 = 0 if eo.shape[0] == 1 else int(eo.stride(0))
        else:
            eo = None
            eo_s0 = 0

        has_pre_lh = self._has_user_dyn and preconverted_lh_poses is not None
        has_raw_links = self._has_user_dyn and (not has_pre_lh) and (dynamic_link_states_w is not None)
        has_dyn = has_pre_lh or has_raw_links
        if has_pre_lh:
            assert preconverted_lh_poses is not None
            pre_lh_ctg = preconverted_lh_poses.contiguous()
            dl = None
            dl_sw = dl_sl = w_orig_s0 = 0
        elif has_raw_links:
            assert dynamic_link_states_w is not None
            pre_lh_ctg = None
            dl = (
                dynamic_link_states_w
                if (dynamic_link_states_w.dtype == torch.float32 and dynamic_link_states_w.stride(-1) == 1)
                else dynamic_link_states_w.to(torch.float32).contiguous()
            )
            dl_sw = int(dl.stride(0))
            dl_sl = int(dl.stride(1))
            if eo is not None:
                if eo.shape[0] == 1:
                    w_orig_s0 = 0
                elif eo.shape[0] != dl.shape[0] and k_cams > 1:
                    w_orig_s0 = eo_s0 * k_cams
                else:
                    w_orig_s0 = eo_s0
            else:
                w_orig_s0 = 0
        else:
            pre_lh_ctg = None
            dl = None
            dl_sw = dl_sl = w_orig_s0 = 0

        v_cnt, t_cnt = (self.V, self.T) if has_dyn else (0, 0)
        clean_buf = self.out_rgbd_f16[:n_cams]
        step = max(k_cams, (self._scratch_cams // k_cams) * k_cams) if self._scratch_cams >= k_cams else self._scratch_cams
        rad_f16_ptr, rgb_layered_tex, leg_tex = self._active_probe_tex_handles()

        dr = self.visual_dr
        has_ext_dr = dr is not None and dr.cfg.has_cam_extrinsics_dr
        has_intr_dr = dr is not None and dr.cfg.has_cam_intrinsics_dr
        has_3d_dr = dr is not None and dr.cfg.has_kernel_3d_dr
        has_post_dr = dr is not None and dr.cfg.has_sensor_post_dr
        has_depth_dr = has_post_dr and dr is not None and dr.cfg.enable_depth_dr

        max_d = float(self.cfg.max_depth_m)
        kernel_max_d = max_d if (not has_depth_dr) else 0.0
        has_tbl_i = 1 if (has_dyn and self._has_tabletop) else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        sh_i = 1 if self.cfg.contact_shadow else 0
        fov_f = float(self.cfg.fov_deg)
        exp_f = float(self.cfg.exposure_scale)
        opx, opy, opz = self._off_pos_xyz
        oqw, oqx, oqy, oqz = self._off_quat_wxyz

        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            chunk_w = w_e - w_s

            bp_ptr = bp.data_ptr() + s * bp_s0 * 4
            bq_ptr = bq.data_ptr() + s * bq_s0 * 4
            eo_ptr = (eo.data_ptr() + s * eo_s0 * 4) if eo is not None else 0
            ep_ptr = dr.ext_pos_delta_m[s:e].data_ptr() if (dr is not None and has_ext_dr) else 0
            eq_ptr = dr.ext_quat_delta[s:e].data_ptr() if (dr is not None and has_ext_dr) else 0
            intr_ptr = dr.cam_intrinsics[s:e].data_ptr() if (dr is not None and has_intr_dr) else 0

            err = self._fn_prep_cams(
                bp_ptr,
                bq_ptr,
                eo_ptr,
                ep_ptr,
                eq_ptr,
                intr_ptr,
                self.cam_scratch.data_ptr(),
                self._pos_w_buf[s:e].data_ptr(),
                self._quat_w_ros_buf[s:e].data_ptr(),
                chunk_n,
                self.W,
                self.H,
                fov_f,
                k_cams,
                self._is_opengl,
                opx, opy, opz,
                oqw, oqx, oqy, oqz,
                bp_s0,
                bq_s0,
                eo_s0,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT camera prep CUDA kernel failed with cudaError_t={err}")

            if has_raw_links:
                assert dl is not None
                dl_ptr = dl.data_ptr() + w_s * dl_sw * 4
                w_eo_ptr = (eo.data_ptr() + w_s * w_orig_s0 * 4) if eo is not None else 0
                if self._lh_poses_scratch.shape[0] < chunk_w:
                    self._lh_poses_scratch = torch.empty((chunk_w, self.num_links, 7), dtype=torch.float32, device=self.dev)
                err = self._fn_conv_links(
                    dl_ptr,
                    w_eo_ptr,
                    self._lh_poses_scratch.data_ptr(),
                    chunk_w,
                    self.num_links,
                    dl_sw,
                    dl_sl,
                    w_orig_s0,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT link conversion CUDA kernel failed with cudaError_t={err}")
                poses_ptr = self._lh_poses_scratch.data_ptr()
            elif has_pre_lh:
                assert pre_lh_ctg is not None
                poses_ptr = pre_lh_ctg[w_s:w_e].data_ptr()
            else:
                poses_ptr = self._dummy_lh_poses.data_ptr()

            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.world_table_dr is not None) else 0

            err = self._fn_v4(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                rad_f16_ptr,
                rgb_layered_tex,
                leg_tex,
                poses_ptr,
                0,
                0,
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                clean_buf[s:e].data_ptr(),
                self.P,
                self.S,
                chunk_n,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                1,
                fov_f,
                exp_f,
                kernel_max_d,
                sh_i,
                1,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT SplitSpace CUDA v4 kernel failed with cudaError_t={err}")

        self.data.pos_w = self._pos_w_buf[:n_cams]
        self.data.quat_w_ros = self._quat_w_ros_buf[:n_cams]

        if has_post_dr:
            obs_buf = self._apply_sensor_post_dr(clean_buf, stream)
            obs_rgb = obs_buf[..., :3]
            obs_depth = obs_buf[..., 3:4]
            clean_rgb = clean_buf[..., :3]
            clean_depth = clean_buf[..., 3:4].clamp(0.0, max_d) if has_depth_dr else clean_buf[..., 3:4]
        else:
            obs_buf = clean_buf
            obs_rgb = obs_buf[..., :3]
            obs_depth = obs_buf[..., 3:4]
            clean_rgb = obs_rgb
            clean_depth = obs_depth

        self.data.output = {
            "rgb": obs_rgb,
            "distance_to_image_plane": obs_depth,
            "rgbd": obs_buf,
            "clean_rgb": clean_rgb,
            "clean_depth": clean_depth,
            "clean_rgbd": clean_buf,
        }
        return clean_buf if return_clean else obs_buf

    def query_esdf_clearance_m(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.has_esdf or self.esdf_collider is None:
            raise RuntimeError("This scene capsule does not include a precomputed 3D-ESDF grid.")
        return self.esdf_collider.query_clearance_m(points_w, env_origins=env_origins)


class GBufferSplitSpaceSensor:
    """Mode A Live G-Buffer SplitSpace Compositor: fuses live UE 5.8.2 `(bg_rgb, bg_depth_cm)` buffers
    with `N` concurrent dynamic articulated robots & interactive items in GPU HBM.
    """

    def __new__(
        cls,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> "GBufferSplitSpaceSensor":
        if cls is GBufferSplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalGBufferSplitSpaceSensor

            return object.__new__(MetalGBufferSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.dev = torch.device(device)
        lib_path = ensure_spatialrt_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.spatialrt_cuda_render_gbuffer_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_gbuffer_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 18
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self._fn_pack_bg = self.lib.spatialrt_cuda_pack_gbuffer_bg
        self._fn_pack_bg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fn_pack_bg.restype = ctypes.c_int

        self._fn_v4 = self.lib.spatialrt_cuda_render_gbuffer_v4_batch
        self._fn_v4.argtypes = (
            [ctypes.c_void_p] * 17
            + [ctypes.c_int] * 9
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_v4.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        md = dynamic_meshes.build_dict()
        self.link_names = list(dynamic_meshes.link_names)
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.max_envs = int(max_envs)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.cams_per_world = max(1, int(cams_per_world))
        self.num_worlds = max(1, (self.max_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.max_depth_m = float(max_depth_m)

        with torch.cuda.device(self.dev):
            self.bg_rgb = torch.as_tensor(bg_rgb_u8, dtype=torch.uint8, device=self.dev).contiguous()
            self.bg_depth = torch.as_tensor(bg_depth_cm, dtype=torch.float32, device=self.dev).contiguous()
            assert self.bg_rgb.ndim == 4 and self.bg_rgb.shape[-1] == 3
            self.B_bg = int(self.bg_rgb.shape[0])
            self.H = int(self.bg_rgb.shape[1])
            self.W = int(self.bg_rgb.shape[2])

            self._bg_rgbd_f16 = torch.empty((self.B_bg, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            init_stream = torch.cuda.current_stream(self.dev).cuda_stream
            err_pack = self._fn_pack_bg(
                self.bg_rgb.data_ptr(),
                self.bg_depth.data_ptr(),
                self._bg_rgbd_f16.data_ptr(),
                self.B_bg,
                self.W,
                self.H,
                init_stream,
            )
            if err_pack != 0:
                raise RuntimeError(f"SpatialRT GBuffer background pack kernel failed with cudaError_t={err_pack}")

            self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
            self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
            self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
            self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
            self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()
            self._has_tabletop = bool((self.v_col[:, 3] < -1.5).any().item()) if (self.V > 0 and self.T > 0) else False

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            self._scratch_cams, self._max_tile_tris, self._tile_list_is_u16 = _compute_v4_scratch_plan(
                self.dev,
                self.max_envs,
                self.cams_per_world,
                self.V > 0 and self.T > 0,
                self.V,
                self.T,
                self.H,
                self.W,
                num_tiles,
                8192,
            )
            self.bg_indices = torch.zeros((self.max_envs,), dtype=torch.int32, device=self.dev)
            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty((self._scratch_cams, max(1, self.V), 8), dtype=torch.float32, device=self.dev)
            self.tile_counts = torch.empty((self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev)
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * self._max_tile_tris,),
                dtype=torch.uint16 if self._tile_list_is_u16 else torch.int32,
                device=self.dev,
            )
            self.out_rgb_u8: torch.Tensor | None = None
            self.out_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None

            self.visual_dr: VisualDRController | None = None
            if visual_dr is not None and visual_dr.enabled:
                self.visual_dr = VisualDRController(
                    cfg=visual_dr,
                    num_cams=self.max_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=self.fov_deg,
                    max_depth_m=self.max_depth_m,
                    device=self.dev,
                    allow_cam_geom_dr=False,
                )
                if visual_dr.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )

    def reset(self, env_ids=None, seed: int | None = None, *, cam_ids=None) -> None:
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)

    def render(
        self,
        lh_poses_gpu: torch.Tensor,
        cam_deg_gpu: torch.Tensor,
        bg_indices_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.max_envs
        bg_idx = bg_indices_gpu.contiguous() if bg_indices_gpu is not None else self.bg_indices[:n_cams]
        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty((self.max_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            out_buf = self.out_rgb_u8[:n_cams]
        poses_ctg = lh_poses_gpu.contiguous()
        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        k_cams = self.cams_per_world
        step = max(k_cams, (self._scratch_cams // k_cams) * k_cams) if self._scratch_cams >= k_cams else self._scratch_cams
        dr = self.visual_dr if (self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr) else None
        has_tbl_i = 1 if self._has_tabletop else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        mode_i = 1 if rgbd else 0

        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            poses_chunk = poses_ctg[w_s:w_e]
            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and dr.world_table_dr is not None) else 0
            err = self._fn_v4(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self._bg_rgbd_f16.data_ptr(),
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                bg_idx[s:e].data_ptr(),
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                chunk_n,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                self.fov_deg,
                self.exposure_scale,
                mode_i,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT GBuffer CUDA v4 kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
                self.out_obs_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            obs_buf = self.out_obs_rgbd_f16[:n_cams]
            dr_post = self.visual_dr
            cfg_dr = dr_post.cfg
            en_photo = 1 if (cfg_dr.enable_photometric_dr and dr_post.photo_params is not None) else 0
            en_depth = 1 if (cfg_dr.enable_depth_dr and dr_post.depth_params is not None) else 0
            need_halo = 1 if cfg_dr.needs_halo_tile else 0
            seed_u64 = int(dr_post.active_seed) & 0xFFFFFFFFFFFFFFFF
            f_idx = int(dr_post.frame_idx) & 0xFFFFFFFF
            pp_ptr = dr_post.photo_params[:n_cams].data_ptr() if (en_photo and dr_post.photo_params is not None) else 0
            dp_ptr = dr_post.depth_params[:n_cams].data_ptr() if (en_depth and dr_post.depth_params is not None) else 0
            bs_ptr = dr_post.cam_base_seeds[:n_cams].data_ptr() if dr_post.cam_base_seeds is not None else 0
            fi_ptr = dr_post.cam_frame_indices[:n_cams].data_ptr() if dr_post.cam_frame_indices is not None else 0
            err = self._fn_sensor_dr(
                out_buf.data_ptr(),
                obs_buf.data_ptr(),
                pp_ptr,
                dp_ptr,
                bs_ptr,
                fi_ptr,
                n_cams,
                self.W,
                self.H,
                en_photo,
                en_depth,
                need_halo,
                0,
                seed_u64,
                f_idx,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT GBuffer Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
            dr_post.frame_idx += 1
            if dr_post.cam_frame_indices is not None:
                dr_post.cam_frame_indices[:n_cams].add_(1)
            return obs_buf
        return out_buf


# Drop-in aliases for Isaac Lab / RoboLab scripts
RoboLabCameraCfg = SplitSpaceCameraCfg
RoboLabCudaCamera = SplitSpaceSensor
