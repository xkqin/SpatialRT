# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend port of the author's TabletopReachingEnv (no-DR stage).

Reuses the author's registry, kinematic model, constants, and policy from
`benchmarks/exp_pixel_e2e_visual_dr_ablation.py` so the RL validation method
stays aligned. Only the rendering sensor and device handling are replaced.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ASCEND_DIR = REPO_ROOT / "ascend_npu"
if str(ASCEND_DIR) not in sys.path:
    sys.path.insert(0, str(ASCEND_DIR))
import os as _os
_VARIANT_DIR = REPO_ROOT / "verifier" / f"build_{_os.environ.get('SPATIALRT_VARIANT', 'current')}"
if (_VARIANT_DIR / "spatialrt_ascend.py").exists():
    if str(_VARIANT_DIR) not in sys.path:
        sys.path.insert(0, str(_VARIANT_DIR))

from spatialrt_ascend import AscendRuntime, SplitSpaceAscendSensor  # noqa: E402
from benchmarks.exp_pixel_e2e_visual_dr_ablation import (  # noqa: E402
    CUBE_HALF,
    EPISODE_LEN,
    MAX_STEP_M,
    SUCCESS_THRESH_M,
    TABLE_Z,
    build_manip_registry,
    quat_from_two_vectors,
)
from dr_post import apply_sensor_post_dr  # noqa: E402
from spatialrt.ops.visual_dr import VisualDRController  # noqa: E402


# ---------------------------------------------------------------------------
# CUDA-convention -> Ascend kernel conversion (matches k_prepare_isaac_cameras
# and k_convert_rh_links in csrc/splitspace_kernels.cu)
# ---------------------------------------------------------------------------

def _quat_norm_wxyz(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., :1]
    qv = q[..., 1:]
    tt = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * tt + torch.linalg.cross(qv, tt, dim=-1)


def rh_cams_to_ascend_cam(
    pos_m: torch.Tensor,
    quat_wxyz: torch.Tensor,
    *,
    env_origins: torch.Tensor | None = None,
    offset_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ext_pos_delta_m: torch.Tensor | None = None,
    ext_quat_delta_wxyz: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert RH meter camera poses (wxyz quats) to Ascend `cam_deg [N,6]` (LH cm + pitch/yaw/roll deg).

    Mirrors `k_prepare_isaac_cameras` (csrc/splitspace_kernels.cu:2201) and the
    Euler convention of `build_camera_inline` (splitspace_ascend910b_common.h:335).
    """
    dev = pos_m.device
    pos = pos_m.to(torch.float32)
    if env_origins is not None:
        pos = pos - env_origins.to(device=dev, dtype=torch.float32)

    q_base = _quat_norm_wxyz(quat_wxyz.to(device=dev, dtype=torch.float32))
    off_pos_base = torch.tensor(offset_pos_m, dtype=torch.float32, device=dev).expand_as(pos)
    off_pos = off_pos_base + ext_pos_delta_m.to(device=dev, dtype=torch.float32) if ext_pos_delta_m is not None else off_pos_base
    off_q_base = torch.tensor(offset_quat_wxyz, dtype=torch.float32, device=dev).expand(q_base.shape[0], 4)
    if ext_quat_delta_wxyz is not None:
        dq = ext_quat_delta_wxyz.to(device=dev, dtype=torch.float32)
        aw0, ax0, ay0, az0 = off_q_base[..., 0], off_q_base[..., 1], off_q_base[..., 2], off_q_base[..., 3]
        bw0, bx0, by0, bz0 = dq[..., 0], dq[..., 1], dq[..., 2], dq[..., 3]
        off_q = _quat_norm_wxyz(torch.stack([
            aw0 * bw0 - ax0 * bx0 - ay0 * by0 - az0 * bz0,
            aw0 * bx0 + ax0 * bw0 + ay0 * bz0 - az0 * by0,
            aw0 * by0 - ax0 * bz0 + ay0 * bw0 + az0 * bx0,
            aw0 * bz0 + ax0 * by0 - ay0 * bx0 + az0 * bw0,
        ], dim=-1))
    else:
        off_q = off_q_base
    cam_pos = pos + _quat_rotate_wxyz(q_base, off_pos)
    # q_prod = q_base * off_q  (wxyz)
    aw, ax, ay, az = q_base[..., 0], q_base[..., 1], q_base[..., 2], q_base[..., 3]
    bw, bx, by, bz = off_q[..., 0], off_q[..., 1], off_q[..., 2], off_q[..., 3]
    q = torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)
    q = _quat_norm_wxyz(q)

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    col0 = torch.stack([1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy)], dim=-1)
    col1 = torch.stack([2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx)], dim=-1)
    col2 = torch.stack([2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy)], dim=-1)
    # convention="ros" (is_opengl=False)
    f_rh = col0
    r_rh = -col1
    u_rh = col2
    # RH -> LH: flip y component
    f = torch.stack([f_rh[..., 0], -f_rh[..., 1], f_rh[..., 2]], dim=-1)
    r = torch.stack([r_rh[..., 0], -r_rh[..., 1], r_rh[..., 2]], dim=-1)
    u = torch.stack([u_rh[..., 0], -u_rh[..., 1], u_rh[..., 2]], dim=-1)
    f = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp_min(1e-12)
    r = r / torch.linalg.vector_norm(r, dim=-1, keepdim=True).clamp_min(1e-12)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-12)

    eye = torch.stack([cam_pos[:, 0] * 100.0, -cam_pos[:, 1] * 100.0, cam_pos[:, 2] * 100.0], dim=-1)

    pitch = torch.asin(f[:, 2].clamp(-1.0, 1.0))
    yaw = torch.atan2(f[:, 1], f[:, 0])
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    sy, cy = torch.sin(yaw), torch.cos(yaw)
    zero = torch.zeros_like(sy)
    right0 = torch.stack([-sy, cy, zero], dim=-1)
    up0 = torch.stack([-sp * cy, -sp * sy, cp], dim=-1)
    sinr = (u * right0).sum(dim=-1)
    cosr = (r * right0).sum(dim=-1)
    roll = torch.atan2(sinr, cosr)
    deg = torch.stack([pitch, yaw, roll], dim=-1) * (180.0 / math.pi)
    return torch.cat([eye, deg], dim=-1).to(torch.float32).contiguous()


def rh_links_to_ascend_poses(links_wxyz_m: torch.Tensor) -> torch.Tensor:
    """RH meter `[Nw,L,7]` (tx,ty,tz,qw,qx,qy,qz) -> Ascend LH cm `[Nw,L,7]` (tx,ty,tz,qx,qy,qz,qw)."""
    dev = links_wxyz_m.device
    pos = links_wxyz_m[..., :3].to(torch.float32)
    q = links_wxyz_m[..., 3:7].to(torch.float32)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    t = pos * torch.tensor([100.0, -100.0, 100.0], dtype=torch.float32, device=dev)
    q_lh = torch.stack([-q[..., 1], q[..., 2], -q[..., 3], q[..., 0]], dim=-1)
    return torch.cat([t, q_lh], dim=-1).contiguous()


def load_arena_capsule(capsule_path: str | Path):
    """Load a baked capsule for Ascend; converts `probes_pos_m` (m) -> cm if needed."""
    z = np.load(capsule_path, allow_pickle=False)
    if "probes_pos_cm" in z.files:
        ppos_cm = z["probes_pos_cm"].astype(np.float32)
    else:
        ppos_cm = (z["probes_pos_m"].astype(np.float32) * 100.0)
    prgb = z["probes_rgb_u8" if "probes_rgb_u8" in z.files else "probes_rgb"].astype(np.uint8)
    if "probes_rad_cm" in z.files:
        prad_cm = z["probes_rad_cm"].astype(np.float32)
    else:
        prad_cm = z["probes_rad_m_f16"].astype(np.float32) * 100.0
    return ppos_cm, prgb, prad_cm


class AscendTabletopReachingEnv:
    """Batched 11-link tabletop reaching env on Ascend, matching the author's env numerically.

    Stage P1: no Visual DR (`dr_cfg=None`). DR regimes will be added in P2/P3.
    """

    def __init__(
        self,
        capsule_path: str | Path,
        num_envs: int,
        device: torch.device,
        dr_cfg: Any = None,
        res: int = 64,
        seed: int = 100,
        so_path: str | Path | None = None,
        device_id: int = 0,
        fov_deg: float = 60.0,
        exposure_scale: float = 0.98,  # author SplitSpaceCameraCfg default
        contact_shadow: bool = True,
        rt=None,
    ) -> None:
        self.num_envs = int(num_envs)
        self.dev = device
        self.res = int(res)
        self.capsule_path = Path(capsule_path)
        self.dr_cfg = dr_cfg
        self.so_path = so_path
        self.device_id = int(device_id)

        self.reg = build_manip_registry()
        mesh = self.reg.build_dict()
        mesh["L"] = self.reg.num_links

        ppos_cm, prgb, prad_cm = load_arena_capsule(self.capsule_path)
        if rt is None:
            rt = AscendRuntime(so_path=so_path, device_id=device_id) if so_path is not None else AscendRuntime(device_id=device_id)
        self.rt = rt
        self.sensor = SplitSpaceAscendSensor(
            rt=rt,
            probes_pos_cm=ppos_cm,
            probes_rgb_u8=prgb,
            probes_rad_cm=prad_cm,
            mesh=mesh,
            width=self.res,
            height=self.res,
            fov_deg=float(fov_deg),
            exposure_scale=float(exposure_scale),
            contact_shadow=bool(contact_shadow),
            cams_per_world=1,
        )
        self.num_links = self.reg.num_links

        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

        self.cam_pos = torch.tensor([[-0.12, -0.06, TABLE_Z + 0.48]], dtype=torch.float32, device=self.dev).expand(
            self.num_envs, 3
        ).contiguous()
        self.cam_quat = torch.tensor([[0.932, -0.020, 0.356, 0.062]], dtype=torch.float32, device=self.dev).expand(
            self.num_envs, 4
        ).contiguous()
        self._cam_ascend = rh_cams_to_ascend_cam(self.cam_pos, self.cam_quat)
        self._out_buf = torch.empty((self.num_envs, self.res, self.res, 4), dtype=torch.float16, device=self.dev)

        self.base_anchor = torch.tensor([0.12, -0.28, TABLE_Z + 0.07], dtype=torch.float32, device=self.dev)
        self.ee_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.target_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.distractor_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.cube_yaw_q = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev)
        self.step_count = torch.zeros((self.num_envs,), dtype=torch.long, device=self.dev)
        self.hold_count = torch.zeros((self.num_envs,), dtype=torch.long, device=self.dev)

        self.links = torch.zeros((self.num_envs, self.num_links, 7), dtype=torch.float32, device=self.dev)
        self.links[:, :, 3] = 1.0  # wxyz: qw
        self.links[:, 0, :3] = torch.tensor([0.36, 0.0, 0.0], device=self.dev)
        leg_z = 0.5 * (TABLE_Z - 0.04)
        self.links[:, 1, :3] = torch.tensor([-0.10, -0.54, leg_z], device=self.dev)
        self.links[:, 2, :3] = torch.tensor([-0.10,  0.54, leg_z], device=self.dev)
        self.links[:, 3, :3] = torch.tensor([ 0.82, -0.54, leg_z], device=self.dev)
        self.links[:, 4, :3] = torch.tensor([ 0.82,  0.54, leg_z], device=self.dev)
        self.links[:, 5, :3] = self.base_anchor

        self._z_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)
        self.dr_ctrl = None
        if dr_cfg is not None and getattr(dr_cfg, "enabled", False):
            self.dr_ctrl = VisualDRController(
                cfg=dr_cfg,
                num_cams=self.num_envs,
                num_worlds=self.num_envs,
                cams_per_world=1,
                num_links=self.num_links,
                link_names=self.reg.link_names,
                width=self.res,
                height=self.res,
                base_fov_deg=float(fov_deg),
                max_depth_m=25.0,
                device=self.dev,
            )
        self.visual_dr = self.dr_ctrl  # author-compatible alias
        self.adversarial_color_swap: bool = False
        self.reset_envs(None)

    def _u(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32, device=self.dev).uniform_(lo, hi, generator=self.gen)

    def reset_envs(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            idx = slice(None)
            m = self.num_envs
        else:
            if env_ids.numel() == 0:
                return
            idx = env_ids
            m = int(env_ids.numel())

        tx = self._u((m,), 0.22, 0.54)
        ty = self._u((m,), -0.24, 0.24)
        tz = torch.full((m,), TABLE_Z + CUBE_HALF, dtype=torch.float32, device=self.dev)
        t_pos = torch.stack([tx, ty, tz], dim=-1)

        dx = self._u((m,), 0.20, 0.56)
        dy = self._u((m,), -0.27, 0.27)
        too_close = ((dx - tx).square() + (dy - ty).square()) < (0.15 * 0.15)
        dy = torch.where(too_close, torch.where(ty >= 0.0, ty - 0.18, ty + 0.18).clamp(-0.28, 0.28), dy)
        d_pos = torch.stack([dx, dy, torch.full((m,), TABLE_Z + 0.115, device=self.dev)], dim=-1)

        ex = self._u((m,), 0.16, 0.46)
        ey = self._u((m,), -0.20, 0.20)
        ez = self._u((m,), TABLE_Z + 0.20, TABLE_Z + 0.34)
        yaw = self._u((m,), -0.6, 0.6)
        cq = torch.stack([
            torch.cos(0.5 * yaw),
            torch.zeros_like(yaw),
            torch.zeros_like(yaw),
            torch.sin(0.5 * yaw),
        ], dim=-1)

        self.target_pos[idx] = t_pos
        self.distractor_pos[idx] = d_pos
        self.ee_pos[idx] = torch.stack([ex, ey, ez], dim=-1)
        self.cube_yaw_q[idx] = cq
        self.step_count[idx] = 0
        self.hold_count[idx] = 0

        if self.dr_ctrl is not None:
            self.dr_ctrl.reset(env_ids=env_ids)

        # Optional OOD adversarial appearance swap (matches author env)
        if self.adversarial_color_swap and self.dr_ctrl is not None and self.dr_ctrl.link_mat_dr is not None:
            pal = torch.tensor(
                [[0.14, 0.62, 0.92], [0.16, 0.82, 0.36], [0.92, 0.78, 0.14], [0.68, 0.24, 0.90]],
                dtype=torch.float32,
                device=self.dev,
            )
            picks = torch.randint(0, 4, (m,), generator=self.gen, device=self.dev)
            cube_rgb = pal[picks]
            self.dr_ctrl.link_mat_dr[idx, 9, :3] = cube_rgb
            self.dr_ctrl.link_mat_dr[idx, 9, 3] = 0.35
            self.dr_ctrl.link_mat_dr[idx, 10, :3] = torch.tensor([0.92, 0.18, 0.14], device=self.dev)
            self.dr_ctrl.link_mat_dr[idx, 10, 3] = 0.34

    def _update_kinematics(self) -> None:
        wrist = self.ee_pos + torch.tensor([0.0, 0.0, 0.045], device=self.dev)
        mid = 0.5 * (self.base_anchor.unsqueeze(0) + wrist)
        elbow = mid + torch.tensor([0.0, 0.0, 0.13], device=self.dev)

        seg1 = elbow - self.base_anchor.unsqueeze(0)
        seg2 = wrist - elbow
        z_rep = self._z_axis.expand(self.num_envs, 3)

        self.links[:, 6, :3] = 0.5 * (self.base_anchor.unsqueeze(0) + elbow)
        self.links[:, 6, 3:7] = quat_from_two_vectors(z_rep, seg1)
        self.links[:, 7, :3] = 0.5 * (elbow + wrist)
        self.links[:, 7, 3:7] = quat_from_two_vectors(z_rep, seg2)
        self.links[:, 8, :3] = wrist
        self.links[:, 9, :3] = self.target_pos
        self.links[:, 9, 3:7] = self.cube_yaw_q
        self.links[:, 10, :3] = self.distractor_pos

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._update_kinematics()
        poses_asc = rh_links_to_ascend_poses(self.links)
        cam_asc = self._cam_ascend
        cam_intr = None
        link_mat = None
        world_light = None
        world_table = None
        if self.dr_ctrl is not None:
            cfg = self.dr_ctrl.cfg
            if cfg.has_cam_extrinsics_dr:
                cam_asc = rh_cams_to_ascend_cam(
                    self.cam_pos, self.cam_quat,
                    ext_pos_delta_m=self.dr_ctrl.ext_pos_delta_m[: self.num_envs],
                    ext_quat_delta_wxyz=self.dr_ctrl.ext_quat_delta[: self.num_envs],
                )
            if cfg.has_cam_intrinsics_dr:
                cam_intr = self.dr_ctrl.cam_intrinsics[: self.num_envs].contiguous()
            if cfg.enable_link_material_dr and self.dr_ctrl.link_mat_dr is not None:
                link_mat = self.dr_ctrl.link_mat_dr
            if cfg.has_key_light_dr and self.dr_ctrl.world_light_dr is not None:
                world_light = self.dr_ctrl.world_light_dr
            if cfg.enable_tabletop_dr and self.dr_ctrl.world_table_dr is not None:
                world_table = self.dr_ctrl.world_table_dr
        obs_rgbd = self.sensor.render(
            cam_asc, poses=poses_asc, out=self._out_buf,
            cam_intrinsics=cam_intr if cam_intr is not None else (
                self.dr_ctrl.cam_intrinsics[: self.num_envs].contiguous() if self.dr_ctrl is not None else None
            ),
            link_mat_dr=link_mat, world_light_dr=world_light, world_table_dr=world_table,
        )
        if self.dr_ctrl is not None and self.dr_ctrl.cfg.has_sensor_post_dr:
            obs_rgbd = apply_sensor_post_dr(obs_rgbd, self.dr_ctrl)
            self.dr_ctrl.frame_idx += 1
            if self.dr_ctrl.cam_frame_indices is not None:
                self.dr_ctrl.cam_frame_indices[: self.num_envs].add_(1)
        rgb = obs_rgbd[..., :3].float()
        depth_norm = (obs_rgbd[..., 3:4].float().clamp(0.0, 3.0)) * (1.0 / 3.0)
        img = torch.cat([rgb, depth_norm], dim=-1).permute(0, 3, 1, 2).contiguous()
        proprio = self.ee_pos - self.base_anchor.unsqueeze(0)
        return img, proprio

    def expert_action(self) -> torch.Tensor:
        goal = self.target_pos + torch.tensor([0.0, 0.0, 0.015], device=self.dev)
        delta = goal - self.ee_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
        step = torch.minimum(dist, torch.full_like(dist, MAX_STEP_M))
        return (delta / dist) * (step / MAX_STEP_M)

    def step(self, action_norm: torch.Tensor, auto_reset: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        act = action_norm.clamp(-1.0, 1.0) * MAX_STEP_M
        nxt = self.ee_pos + act
        nxt[:, 0] = nxt[:, 0].clamp(0.12, 0.62)
        nxt[:, 1] = nxt[:, 1].clamp(-0.32, 0.32)
        nxt[:, 2] = nxt[:, 2].clamp(TABLE_Z + 0.055, TABLE_Z + 0.40)
        self.ee_pos = nxt
        self.step_count += 1

        goal = self.target_pos + torch.tensor([0.0, 0.0, 0.015], device=self.dev)
        err = torch.linalg.norm(self.ee_pos - goal, dim=-1)
        within = err < SUCCESS_THRESH_M
        self.hold_count = torch.where(within, self.hold_count + 1, torch.zeros_like(self.hold_count))

        succeeded = self.hold_count >= 2
        timed_out = self.step_count >= EPISODE_LEN
        done = succeeded | timed_out
        if auto_reset and bool(done.any()):
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)
        return err, succeeded
