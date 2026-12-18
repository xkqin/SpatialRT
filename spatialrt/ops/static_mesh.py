# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static triangle first hits with SplitSpace probe appearance."""
from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .compiler import ensure_spatialrt_cuda_lib
from .splitspace import SplitSpaceCameraCfg, _quat_mul_wxyz, _quat_rotate_wxyz


def _split_bits(x: torch.Tensor) -> torch.Tensor:
    """Leave two zero bits between successive bits of a 21-bit coordinate."""
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    return (x | (x << 2)) & 0x1249249249249249


def _validate_mesh(v, f):
    for array in (v, f):
        if array.ndim != 2 or array.shape[1] != 3 or not 0 < len(array) < 2**29:
            raise ValueError("Expected nonempty [V,3] vertices and [F,3] triangles")
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite mesh vertices")
    if f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Triangle indices must be integers in [0,V)")


def pack_static_mesh(path: str | Path, vertices_m, triangles, *, device="cpu") -> None:
    """Save a reusable NPZ of right-handed metric vertices, triangle indices and bounds.

    Inputs are NumPy-compatible arrays in the same local frame as probes_pos_m.
    The optional torch device is used only for offline sorting and packing.
    """
    vertices = np.asarray(vertices_m, dtype=np.float32)
    faces = np.asarray(triangles)
    _validate_mesh(vertices, faces)
    v = torch.as_tensor(vertices, device=device)
    f = torch.as_tensor(faces.astype(np.int32), device=device)
    a, b, c = (v[j] for j in f.T)
    area = torch.linalg.cross(b - a, c - a).square().sum(1)
    # Reserve 512 groups of large occluders for the prepass. Morton quantization
    # affects ordering only. Vertices outside the sort range retain full precision.
    keys = _split_bits((((a + b + c) / 3 + 512) * 2048).long().clamp(0, 2097151))
    code = keys[:, 0] | (keys[:, 1] << 1) | (keys[:, 2] << 2)
    code[torch.topk(area, min(len(f), 65536)).indices] = -1
    f = f[torch.argsort(code)]
    del a, b, c, area, keys, code
    # Reorder vertices by first use for coalesced gathers.
    loc = torch.full((len(v),), f.numel(), dtype=torch.long, device=device)
    loc.scatter_reduce_(0, f.flatten().long(), torch.arange(f.numel(), device=device), "amin")
    order = torch.argsort(loc)
    remap = torch.empty_like(order, dtype=torch.int32)
    remap[order] = torch.arange(len(v), device=device, dtype=torch.int32)
    v, f = v[order], remap[f]
    pad = (-len(f)) % 128
    points = v[torch.cat([f, f[-1:].expand(pad, 3)])].reshape(-1, 384, 3)
    lo, hi = points.amin(1), points.amax(1)
    boxes = torch.cat([(lo + hi) * 0.5, (hi - lo) * 0.5 + 0.0002], 1)
    np.savez(path, v=v.cpu().numpy(), f=f.cpu().numpy(), boxes=boxes.cpu().numpy())


class StaticMeshSensor:
    """Opt-in static CUDA RGB-D camera using a packed mesh and a probe capsule.

    The output is a borrowed FP16 NHWC buffer. Use a single CUDA stream per
    instance and clone the output if it must survive the next render.
    """

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        *,
        mesh_path: str | Path,
        repair_left_edge: bool = False,
    ):
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("StaticMeshSensor requires CUDA")
        if cfg.visual_dr is not None or cfg.contact_shadow:
            raise ValueError("Static mesh rendering does not support visual DR or contact shadows")
        self.num_envs = n = int(num_envs)
        self.width = w = int(cfg.width)
        self.height = h = int(cfg.height)
        if not (1 <= n <= 65535 and 0 < w <= 16384 and 0 < h <= 16384 and n * w * h < 2**29):
            raise ValueError("Invalid batch or image dimensions")
        if not (0 < cfg.fov_deg < 180 and 0 < cfg.max_depth_m <= 65504):
            raise ValueError("Invalid horizontal FOV or max depth")
        if cfg.convention.lower() not in ("ros", "opengl"):
            raise ValueError("Expected ros or opengl camera convention")
        self.dev = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
        self.cfg = cfg
        self.limit = float(cfg.max_depth_m)
        self.focal = 0.5 * w / math.tan(math.radians(cfg.fov_deg) / 2)
        with np.load(mesh_path, allow_pickle=False) as mesh:
            v, f, boxes = mesh["v"].astype("f", copy=False), mesh["f"], mesh["boxes"].astype("f", copy=False)
        _validate_mesh(v, f)
        groups = (len(f) + 127) // 128
        if boxes.shape != (groups, 6) or not np.isfinite(boxes).all() or (boxes[:, 3:] < 0).any():
            raise ValueError("Invalid meshlet bounds. Rebuild with pack_static_mesh")
        capacity = min(131072, len(f))
        if n * max(capacity, groups) >= 2**31:
            raise ValueError("Mesh scratch indices exceed int32")
        with np.load(cfg.capsule_path, allow_pickle=False) as cap:
            pos = (
                cap["probes_pos_cm"]
                if "probes_pos_cm" in cap
                else cap["probes_pos_m"] * [100.0, -100.0, 100.0]
            )
            rgb = cap["probes_rgb_u8"]
            rad = cap["probes_rad_cm"] if "probes_rad_cm" in cap else cap["probes_rad_m"] * 100.0
        pos = np.asarray(pos, dtype="f")
        rad = np.asarray(rad, dtype="f")
        if rgb.ndim != 5 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 probe RGB [P,6,S,S,3]")
        p, _, side, _, _ = rgb.shape
        if not (
            1 <= p <= 4096
            and 2 <= side <= 8192
            and rgb.shape == (p, 6, side, side, 3)
            and pos.shape == (p, 3)
            and rad.shape == rgb.shape[:-1]
        ):
            raise ValueError("Invalid probe dimensions (expected 1 to 4096 probes)")
        if not np.isfinite(pos).all() or not np.isfinite(rad).all() or (rad < 0).any():
            raise ValueError("Invalid probe positions or radial depths")
        rad[rad == 0] = 100 * self.limit
        if repair_left_edge:
            rgb[:, :, :, 0] = rgb[:, :, :, 1]
        self.lib = ct.CDLL(str(ensure_spatialrt_cuda_lib(self.dev)))
        self._render = self.lib.spatialrt_cuda_render_static_mesh
        self._render.argtypes = (
            [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float]
            + [ct.c_int] * 4
            + [ct.c_void_p] * 15
        )
        self._render.restype = ct.c_int

        def gpu(a):
            return torch.as_tensor(np.ascontiguousarray(a), device=self.dev)

        def scratch(size, dtype=torch.float32):
            return torch.empty((n, size), device=self.dev, dtype=dtype)

        self._scene = [gpu(a) for a in (v, f.astype(np.int32, copy=False), boxes, pos, rad, rgb)]
        self._output = torch.empty((n, h, w, 4), device=self.dev, dtype=torch.float16)
        self._scratch = [
            scratch(w * h),
            scratch(capacity * 64, torch.uint8),
            scratch(1, torch.int32),
            scratch(((w + 7) // 8) * ((h + 7) // 8)),
            scratch(groups, torch.int32),
            scratch(1, torch.int32),
            scratch(3 * 8),
            self._output,
        ]
        self._args = (w, h, self.focal, self.limit, side, p, len(f), capacity)
        self._ptrs = [a.data_ptr() for a in self._scene + self._scratch]
        self._offset = torch.tensor(cfg.offset_pos, device=self.dev, dtype=torch.float32).reshape(1, 3)
        q = torch.tensor(cfg.offset_quat_wxyz, device=self.dev, dtype=torch.float32).reshape(1, 4)
        if cfg.convention.lower() == "ros":
            # OpenGL basis expressed in ROS coordinates: right=-Y, up=Z, back=-X.
            q = _quat_mul_wxyz(q, q.new_tensor([[0.5, 0.5, -0.5, -0.5]]))
        self._orientation = F.normalize(q, dim=-1)

    @torch.no_grad()
    def render_from_isaac_states(
        self, base_pos_w: torch.Tensor, base_quat_wxyz: torch.Tensor, env_origins: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Render world-space base poses with unit wxyz quaternions and singleton broadcasting."""

        def batch(x, size):
            if x.ndim != 2 or x.shape[1] != size or x.device != self.dev:
                raise ValueError(f"Expected [N,{size}] on {self.dev}")
            return x.float()

        pos = batch(base_pos_w, 3)
        q = batch(base_quat_wxyz, 4)
        n = max(len(pos), len(q))
        if not 0 < n <= self.num_envs or len(pos) not in (1, n) or len(q) not in (1, n):
            raise ValueError("Invalid camera batch size")
        pos = pos.expand(n, 3)
        if env_origins is not None:
            origins = batch(env_origins.unsqueeze(0) if env_origins.ndim == 1 else env_origins, 3)
            if len(origins) not in (1, n):
                raise ValueError("Expected one origin or one per camera")
            pos = pos - origins
        q = q.expand(n, 4)
        eye = pos + _quat_rotate_wxyz(q, self._offset.expand(n, 3))
        orientation = _quat_mul_wxyz(q, self._orientation)
        return self.render_camera_poses(torch.cat((eye, orientation), dim=1))

    @torch.no_grad()
    def render_camera_poses(self, poses: torch.Tensor) -> torch.Tensor:
        """Render contiguous [N,7] float32 local OpenGL eye poses (xyz, unit wxyz)."""
        if (
            poses.ndim != 2
            or poses.shape[1] != 7
            or not 0 < len(poses) <= self.num_envs
            or poses.dtype != torch.float32
            or poses.device != self.dev
            or not poses.is_contiguous()
        ):
            raise ValueError("Expected contiguous [N,7] float32 poses on the sensor device")
        with torch.cuda.device(self.dev):
            stream = torch.cuda.current_stream(self.dev)
            status = self._render(stream.cuda_stream, len(poses), *self._args, poses.data_ptr(), *self._ptrs)
            if status:
                raise RuntimeError(f"Static mesh CUDA launch failed with error {status}")
        return self._output[: len(poses)]
