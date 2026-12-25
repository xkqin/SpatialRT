#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-Scenario Dynamic Object & Multi-Agent Video Showcase Rendered Live on Huawei Ascend 910B2 (v3.0).

Renders 4 distinct H.264 MP4 + Animated GIF + Keyframe Plate showcases on Huawei Ascend 910B2 AIV hardware:
  1. `ascend910b2_vid1_tabletop_pick_and_collide`:
     7-DoF Robot Arm grasping a crimson can and placing it into a blue sorting crate, while a golden sphere
     rolls across the procedural oak table and elastically collides with an emerald block + spinning cyan top.
  2. `ascend910b2_vid2_indoor_multiagent_rovers_drone`:
     2x2 synchronized views (Room Overview RGB, Rover-A Onboard Ego-Cam RGB, Drone Chase RGB, Metric Depth Z*)
     of 2 mobile rovers passing each other, a 4-rotor drone flying a 3D figure-8, a patrolling obstacle cart,
     and 2 gravity-bouncing spheres inside the UE 5.8.2 indoor hall.
  3. `ascend910b2_vid3_outdoor_bigcity_uav_swarm`:
     Outdoor UE 5.8.2 BigCity skyscraper avenue with a 4-UAV quadrotor swarm flying through 3D neon ring gates,
     dodging oncoming air-taxi drones, with moving street vehicles below (Chase RGB | Lead FPV RGB | Depth Z*).
  4. `ascend910b2_vid4_16world_parallel_wall`:
     Single-launch 4x4 (16 concurrent worlds) heterogeneous dynamic rollout wall where every world runs a
     distinct room, camera orbit, robot motion, and flying/bouncing/sliding dynamic objects simultaneously.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from spatialrt_ascend import AscendRuntime, NpuBuffer, pack_probes_rgb_two_plane


# =============================================================================
# Geometry & Transform Helpers (Left-Handed UE5 / SpatialRT Kernel Coordinates in cm)
# =============================================================================

def quat_from_axis_angle(axis: tuple[float, float, float] | np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ax = ax / n
    s = math.sin(0.5 * angle_rad)
    c = math.cos(0.5 * angle_rad)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float32)


def quat_from_euler_zyx(yaw_rad: float, pitch_rad: float = 0.0, roll_rad: float = 0.0) -> np.ndarray:
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), yaw_rad)
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), pitch_rad)
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), roll_rad)
    return quat_mul(qz, quat_mul(qy, qx))


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:3].astype(np.float64)
    vv = np.asarray(v, dtype=np.float64)
    tt = 2.0 * np.cross(qv, vv)
    return (vv + float(q[3]) * tt + np.cross(qv, tt)).astype(np.float32)


def apply_joint_rotation(poses_w: np.ndarray, link_ids: list[int], pivot: np.ndarray, axis: np.ndarray, angle_rad: float) -> None:
    q_rot = quat_from_axis_angle(axis, angle_rad)
    for lid in link_ids:
        p0 = poses_w[lid, :3]
        q0 = poses_w[lid, 3:7]
        poses_w[lid, :3] = pivot + quat_rotate_vec(q_rot, p0 - pivot)
        poses_w[lid, 3:7] = quat_mul(q_rot, q0)


def cam_look_at(eye_cm: np.ndarray | list[float], target_cm: np.ndarray | list[float], roll_deg: float = 0.0) -> np.ndarray:
    eye = np.asarray(eye_cm, dtype=np.float64)
    tgt = np.asarray(target_cm, dtype=np.float64)
    d = tgt - eye
    dist = max(float(np.linalg.norm(d)), 1e-6)
    d = d / dist
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(d[2])))))
    yaw_deg = math.degrees(math.atan2(float(d[1]), float(d[0])))
    return np.array([eye[0], eye[1], eye[2], pitch_deg, yaw_deg, roll_deg], dtype=np.float32)


def depth_to_colormap(depth_m: np.ndarray, d_min: float = 0.4, d_max: float = 6.0) -> np.ndarray:
    t = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return np.clip(np.stack([r, g, b], axis=-1) * 255.0 + 0.5, 0, 255).astype(np.uint8)


# =============================================================================
# Compact Compound Mesh Builder (Directly in Kernel Left-Handed cm Coordinates)
# =============================================================================

class KernelMeshBuilder:
    """Builds multi-part colored PBR / procedural-oak rigid links strictly within UB limits (V<=294, T<=520, L<=16)."""

    def __init__(self) -> None:
        self.v_pos: list[np.ndarray] = []
        self.v_nrm: list[np.ndarray] = []
        self.v_col: list[np.ndarray] = []
        self.v_link: list[np.ndarray] = []
        self.tris: list[np.ndarray] = []
        self.v_off = 0
        self.num_links = 0

    @staticmethod
    def prim_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        v = np.array([
            [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        ], dtype=np.float32)
        f = np.array([
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5], [2, 7, 3], [2, 6, 7],
            [1, 6, 2], [1, 5, 6], [3, 4, 0], [3, 7, 4],
        ], dtype=np.int32)
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        nrm = np.zeros_like(v)
        np.add.at(nrm, f[:, 0], fn)
        np.add.at(nrm, f[:, 1], fn)
        np.add.at(nrm, f[:, 2], fn)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        return v, nrm, f

    @staticmethod
    def prim_cylinder(cx: float, cy: float, cz: float, rad: float, h: float, segs: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * h
        vb = np.stack([cx + rad * ca, cy + rad * sa, np.full(segs, cz - hz)], axis=1)
        vt = np.stack([cx + rad * ca, cy + rad * sa, np.full(segs, cz + hz)], axis=1)
        v = np.concatenate([vb, vt, [[cx, cy, cz - hz]], [[cx, cy, cz + hz]]], axis=0).astype(np.float32)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, segs + j, j], [i, segs + i, segs + j], [cb, i, j], [ct, segs + j, segs + i]])
        f = np.asarray(tris, dtype=np.int32)
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        nrm = np.zeros_like(v)
        np.add.at(nrm, f[:, 0], fn)
        np.add.at(nrm, f[:, 1], fn)
        np.add.at(nrm, f[:, 2], fn)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        return v, nrm, f

    @staticmethod
    def prim_icosphere(cx: float, cy: float, cz: float, rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Smooth-shaded 12-vert, 20-tri icosahedron sphere with analytic radial normals."""
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        raw = np.array([
            [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
            [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
            [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
        ], dtype=np.float32)
        nrm = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        v = nrm * float(rad) + np.array([[cx, cy, cz]], dtype=np.float32)
        f = np.array([
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ], dtype=np.int32)
        return v, nrm.astype(np.float32), f

    @staticmethod
    def prim_octahedron(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = np.array([
            [cx + rx, cy, cz], [cx - rx, cy, cz],
            [cx, cy + ry, cz], [cx, cy - ry, cz],
            [cx, cy, cz + rz], [cx, cy, cz - rz],
        ], dtype=np.float32)
        f = np.array([
            [4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0],
            [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3],
        ], dtype=np.int32)
        nrm = v - np.array([[cx, cy, cz]], dtype=np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        return v, nrm, f

    @staticmethod
    def prim_disc_z(cx: float, cy: float, cz: float, rad: float, segs: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        rim = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang), np.full(segs, cz)], axis=1)
        v = np.concatenate([[[cx, cy, cz]], rim], axis=0).astype(np.float32)
        tris = [[0, 1 + i, 1 + ((i + 1) % segs)] for i in range(segs)]
        f = np.asarray(tris, dtype=np.int32)
        nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(v), 1))
        return v, nrm, f

    def add_compound_link(self, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float], float]]) -> int:
        """Each part is `(v, nrm, f, rgb, roughness)`."""
        lid = self.num_links
        vs, ns, cs, fs = [], [], [], []
        local_off = 0
        for v, nrm, f, rgb, rough in parts:
            col = np.empty((len(v), 4), dtype=np.float32)
            col[:, 0], col[:, 1], col[:, 2], col[:, 3] = rgb[0], rgb[1], rgb[2], rough
            vs.append(v)
            ns.append(nrm)
            cs.append(col)
            fs.append(f + self.v_off + local_off)
            local_off += len(v)
        v_cat = np.concatenate(vs, axis=0).astype(np.float32)
        self.v_pos.append(v_cat)
        self.v_nrm.append(np.concatenate(ns, axis=0).astype(np.float32))
        self.v_col.append(np.concatenate(cs, axis=0).astype(np.float32))
        self.v_link.append(np.full((len(v_cat),), lid, dtype=np.int32))
        self.tris.append(np.concatenate(fs, axis=0).astype(np.int32))
        self.v_off += len(v_cat)
        self.num_links += 1
        return lid

    def add_raw_link(self, v: np.ndarray, nrm: np.ndarray, col4: np.ndarray, f_local: np.ndarray) -> int:
        lid = self.num_links
        self.v_pos.append(v.astype(np.float32))
        self.v_nrm.append(nrm.astype(np.float32))
        self.v_col.append(col4.astype(np.float32))
        self.v_link.append(np.full((len(v),), lid, dtype=np.int32))
        self.tris.append((f_local + self.v_off).astype(np.int32))
        self.v_off += len(v)
        self.num_links += 1
        return lid

    def build(self) -> dict[str, np.ndarray | int]:
        v_p = np.ascontiguousarray(np.concatenate(self.v_pos, axis=0), dtype=np.float32)
        v_n = np.ascontiguousarray(np.concatenate(self.v_nrm, axis=0), dtype=np.float32)
        v_c = np.ascontiguousarray(np.concatenate(self.v_col, axis=0), dtype=np.float32)
        v_l = np.ascontiguousarray(np.concatenate(self.v_link, axis=0), dtype=np.int32)
        tri = np.ascontiguousarray(np.concatenate(self.tris, axis=0), dtype=np.int32)
        assert len(tri) <= 524, f"Triangle count {len(tri)} exceeds UB fast-path cap 524!"
        assert self.num_links <= 16, f"Link count {self.num_links} exceeds UB shadow cap 16!"
        return {
            "V": int(len(v_p)),
            "T": int(len(tri)),
            "L": int(self.num_links),
            "v_pos": v_p,
            "v_nrm": v_n,
            "v_col": v_c,
            "v_link": v_l,
            "tris": tri,
        }


def save_mp4_and_gif(frames_rgb: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 30) -> dict[str, float]:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    # High-quality quantized GIF using median-cut palette from mid-frame
    mid_pil = Image.fromarray(frames_rgb[len(frames_rgb) // 2])
    pal_img = mid_pil.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    pil_q = [Image.fromarray(f).quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG) for f in frames_rgb]
    dur_ms = int(round(1000.0 / fps))
    pil_q[0].save(
        gif_path,
        save_all=True,
        append_images=pil_q[1:],
        duration=dur_ms,
        loop=0,
        optimize=False,
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    mp4_mb = 0.0
    if ffmpeg_bin:
        tmp_d = Path(f"/tmp/spatialrt_vid_{mp4_path.stem}")
        shutil.rmtree(tmp_d, ignore_errors=True)
        tmp_d.mkdir(parents=True, exist_ok=True)
        for idx, arr in enumerate(frames_rgb):
            # Pad to even dimensions for H.264 yuv420p
            h, w, _ = arr.shape
            ph, pw = h + (h % 2), w + (w % 2)
            if ph != h or pw != w:
                pad_arr = np.zeros((ph, pw, 3), dtype=np.uint8)
                pad_arr[:h, :w] = arr
                arr = pad_arr
            Image.fromarray(arr).save(tmp_d / f"f_{idx:04d}.png")
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", str(fps),
                "-i", str(tmp_d / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        shutil.rmtree(tmp_d, ignore_errors=True)
        mp4_mb = mp4_path.stat().st_size / (1024.0 ** 2)
    else:
        # Save lossless 24-bit RGB frame bundle so host ffmpeg encodes TrueColor H.264 MP4
        np.savez_compressed(mp4_path.with_suffix(".frames.npz"), frames=np.stack(frames_rgb, axis=0), fps=np.int32(fps))
    gif_mb = gif_path.stat().st_size / (1024.0 ** 2)
    print(f"  -> Saved {gif_path.name} ({gif_mb:.2f} MiB) & {mp4_path.name} ({mp4_mb:.2f} MiB)", flush=True)
    return {"gif_mib": round(gif_mb, 3), "mp4_mib": round(mp4_mb, 3)}


# =============================================================================
# Video 1: Multi-Object Tabletop Pick-and-Place + Elastic Sphere-Block Collision
# =============================================================================

def build_compact_oak_table_and_7dof_arm(mb: KernelMeshBuilder, gold: dict) -> None:
    """Rebuilds Links 0..9 (Oak Worktable + 7-DoF Robot Arm + Gripper) in exact local link frames with 10-seg smooth cylinders (V=166, T=280)."""
    v_link_g = gold["v_link"]
    tris_g = gold["tris"]
    # Link 0: Exact procedural oak worktable from golden suite (40v, 60t, rough=-2.0)
    idxs0 = np.where(v_link_g == 0)[0]
    v0, v1 = int(idxs0[0]), int(idxs0[-1]) + 1
    t_m0 = np.all((tris_g >= v0) & (tris_g < v1), axis=1)
    mb.add_raw_link(gold["v_pos"][v0:v1], gold["v_nrm"][v0:v1], gold["v_col"][v0:v1], tris_g[t_m0] - v0)

    def prim_smooth_cyl(rad_cm: float, h_cm: float, segs: int = 10):
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * h_cm
        vb = np.stack([rad_cm * ca, rad_cm * sa, np.full(segs, -hz)], axis=1)
        vt = np.stack([rad_cm * ca, rad_cm * sa, np.full(segs,  hz)], axis=1)
        v = np.concatenate([vb, vt, [[0.0, 0.0, -hz]], [[0.0, 0.0, hz]]], axis=0).astype(np.float32)
        nb = np.stack([ca, sa, np.full(segs, -0.15)], axis=1)
        nt = np.stack([ca, sa, np.full(segs,  0.15)], axis=1)
        nrm = np.concatenate([nb, nt, [[0.0, 0.0, -1.0]], [[0.0, 0.0, 1.0]]], axis=0).astype(np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, segs + j, j], [i, segs + i, segs + j], [cb, i, j], [ct, segs + j, segs + i]])
        return v, nrm, np.asarray(tris, dtype=np.int32)

    # Exact dimensions matching run_cuda_golden.py Links 1..9 (in cm):
    mb.add_compound_link([(*prim_smooth_cyl(6.5, 16.0, 10), (0.25, 0.27, 0.30), 0.45)])       # Link 1: base_col
    mb.add_compound_link([(*prim_smooth_cyl(5.5, 24.0, 10), (0.86, 0.88, 0.92), 0.32)])       # Link 2: shoulder
    mb.add_compound_link([(*prim_smooth_cyl(4.8, 26.0, 10), (0.86, 0.88, 0.92), 0.30)])       # Link 3: upper_arm
    mb.add_compound_link([(*mb.prim_box(0, 0, 0, 9.0, 9.0, 10.0), (0.20, 0.48, 0.86), 0.28)]) # Link 4: elbow_joint
    mb.add_compound_link([(*prim_smooth_cyl(4.2, 24.0, 10), (0.88, 0.90, 0.94), 0.28)])       # Link 5: forearm
    mb.add_compound_link([(*prim_smooth_cyl(3.8, 14.0, 10), (0.30, 0.32, 0.36), 0.35)])       # Link 6: wrist_1
    mb.add_compound_link([(*mb.prim_box(0, 0, 0, 8.0, 10.0, 7.0), (0.22, 0.24, 0.28), 0.38)]) # Link 7: wrist_hand
    mb.add_compound_link([(*mb.prim_box(0, 0, 0, 2.5, 2.0, 9.0), (0.18, 0.18, 0.20), 0.40)])  # Link 8: finger_l
    mb.add_compound_link([(*mb.prim_box(0, 0, 0, 2.5, 2.0, 9.0), (0.18, 0.18, 0.20), 0.40)])  # Link 9: finger_r


def render_video1_tabletop_manip(rt: AscendRuntime, cap: dict, gold: dict, out_dir: Path, soc: str) -> dict:
    print("\n[Video 1/4] Rendering Multi-Object Tabletop Pick-and-Place & Elastic Collision...", flush=True)
    mb = KernelMeshBuilder()
    build_compact_oak_table_and_7dof_arm(mb, gold)

    # Link 10: Blue Open-Top Sorting Crate (base + 4 walls = 5 boxes = 40v, 60t)
    crate_col = (0.14, 0.44, 0.88)
    crate_parts = [
        (*mb.prim_box(0.0, 0.0, -3.5, 16.0, 16.0, 1.4), crate_col, 0.35),
        (*mb.prim_box(7.4, 0.0,  0.0,  1.4, 16.0, 7.5), crate_col, 0.35),
        (*mb.prim_box(-7.4, 0.0, 0.0,  1.4, 16.0, 7.5), crate_col, 0.35),
        (*mb.prim_box(0.0, 7.4,  0.0, 14.0,  1.4, 7.5), crate_col, 0.35),
        (*mb.prim_box(0.0, -7.4, 0.0, 14.0,  1.4, 7.5), crate_col, 0.35),
    ]
    lid_crate = mb.add_compound_link(crate_parts)

    # Link 11: Crimson Target Can with Silver Rim (grasped & lifted into the blue crate!)
    can_parts = [
        (*mb.prim_cylinder(0.0, 0.0, 0.0, 3.3, 9.5, segs=10), (0.90, 0.16, 0.18), 0.25),
        (*mb.prim_box(0.0, 0.0, 5.0, 2.4, 2.4, 1.2), (0.88, 0.90, 0.94), 0.18),
    ]
    lid_can = mb.add_compound_link(can_parts)

    # Link 12: Golden Rolling Sphere (12v, 20t smooth icosphere)
    lid_ball = mb.add_compound_link([(*mb.prim_icosphere(0.0, 0.0, 0.0, 4.4), (0.96, 0.74, 0.14), 0.18)])

    # Link 13: Emerald Sliding Cube (knocked across the table by the golden sphere!)
    lid_green = mb.add_compound_link([(*mb.prim_box(0.0, 0.0, 0.0, 7.6, 7.6, 7.6), (0.14, 0.78, 0.38), 0.28)])

    # Link 14: Spinning Cyan Diamond Top
    lid_top = mb.add_compound_link([(*mb.prim_octahedron(0.0, 0.0, 0.0, 4.5, 4.5, 6.5), (0.12, 0.82, 0.92), 0.20)])

    # Link 15: Violet Bottle + Orange Mini-Cube Pair
    pair_parts = [
        (*mb.prim_cylinder(0.0, 0.0, 0.0, 3.0, 11.0, segs=8), (0.66, 0.24, 0.88), 0.24),
        (*mb.prim_box(0.0, 9.5, -2.0, 6.2, 6.2, 6.2), (0.95, 0.46, 0.12), 0.32),
    ]
    lid_pair = mb.add_compound_link(pair_parts)

    mesh = mb.build()
    print(f"  Mesh built: L={mesh['L']}, V={mesh['V']}, T={mesh['T']}", flush=True)

    P = int(cap["probes_pos_cm"].shape[0])
    S = int(cap["probes_rgb_u8"].shape[2])
    W, H = 320, 256
    n_frames = 96

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])
    d_ppos = NpuBuffer(rt, cap["probes_pos_cm"].astype(np.float32))
    d_prgb = NpuBuffer(rt, pack_probes_rgb_two_plane(cap["probes_rgb_u8"].astype(np.uint8)))
    d_prad = NpuBuffer(rt, cap["probes_rad_cm"].astype(np.float32))

    base_arm = gold["poses"][0, :10].copy()  # World 0 table at [-3, 54, 42.1], top surface z = 44.1 cm
    tbl_top_z = float(base_arm[0, 2]) + 2.0  # 44.1 cm
    tbl_x, tbl_y = float(base_arm[0, 0]), float(base_arm[0, 1])  # -3.0, 54.0

    d_pose = NpuBuffer(rt, shape=(1, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(1, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, mesh["V"] * 32))
    d_out = NpuBuffer(rt, shape=(1, H, W, 4), dtype=np.float16)

    can_start = np.array([tbl_x + 8.0, tbl_y - 10.0, tbl_top_z + 4.8], dtype=np.float32)
    crate_pos = np.array([tbl_x + 6.0, tbl_y + 21.0, tbl_top_z + 4.2], dtype=np.float32)

    frames_canvas: list[np.ndarray] = []
    t0 = time.perf_counter()
    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        pose = np.zeros((1, mesh["L"], 7), dtype=np.float32)
        pose[:, :, 6] = 1.0
        pose[0, :10] = base_arm.copy()

        # 3-phase pick-and-place schedule for 7-DoF robot arm & crimson can:
        # u in [0.00, 0.28]: swing over crimson can & dip down to grasp
        # u in [0.28, 0.72]: lift can high (+18 cm) and swing yaw to blue crate
        # u in [0.72, 1.00]: lower can into blue crate, open gripper, retract arm
        if u < 0.28:
            k = u / 0.28
            s = k * k * (3.0 - 2.0 * k)
            yaw_a = math.radians(-18.0) * s
            elb_a = math.radians(26.0) * s
            wri_a = math.radians(18.0) * s
            grip_open = 2.6 - 1.8 * max(0.0, (k - 0.65) / 0.35)
        elif u < 0.72:
            k = (u - 0.28) / 0.44
            s = k * k * (3.0 - 2.0 * k)
            yaw_a = math.radians(-18.0 + 54.0 * s)
            lift_arc = math.sin(math.pi * k)
            elb_a = math.radians(26.0 - 38.0 * lift_arc - 4.0 * s)
            wri_a = math.radians(18.0 - 22.0 * lift_arc)
            grip_open = 0.8
        else:
            k = (u - 0.72) / 0.28
            s = k * k * (3.0 - 2.0 * k)
            yaw_a = math.radians(36.0 - 10.0 * max(0.0, k - 0.4))
            elb_a = math.radians(22.0 - 34.0 * s)
            wri_a = math.radians(16.0 - 20.0 * s)
            grip_open = 0.8 + 2.0 * min(1.0, k / 0.35)

        piv_b = pose[0, 2, :3].copy()
        apply_joint_rotation(pose[0], [2, 3, 4, 5, 6, 7, 8, 9], piv_b, np.array([0.0, 0.0, 1.0]), yaw_a)
        piv_e = pose[0, 4, :3].copy()
        elb_ax = np.array([-math.sin(yaw_a), math.cos(yaw_a), 0.0])
        apply_joint_rotation(pose[0], [4, 5, 6, 7, 8, 9], piv_e, elb_ax, elb_a)
        piv_w = pose[0, 6, :3].copy()
        apply_joint_rotation(pose[0], [6, 7, 8, 9], piv_w, elb_ax, wri_a)

        # Parallel-jaw gripper open/close offset along local lateral axis
        lat_ax = np.array([-math.sin(yaw_a), math.cos(yaw_a), 0.0], dtype=np.float32)
        gripper_mid = 0.5 * (pose[0, 8, :3] + pose[0, 9, :3])
        pose[0, 8, :3] = gripper_mid - lat_ax * grip_open
        pose[0, 9, :3] = gripper_mid + lat_ax * grip_open

        # Link 10: Blue Sorting Crate fixed on right side of table
        pose[0, lid_crate, :3] = crate_pos

        # Link 11: Crimson Can — sits at can_start, locks smoothly to gripper while carried, settles inside blue crate!
        if u < 0.26:
            pose[0, lid_can, :3] = can_start
        elif u < 0.74:
            k = (u - 0.26) / 0.48
            s = k * k * (3.0 - 2.0 * k)
            arc_z = 21.0 * math.sin(math.pi * k)
            xy = (1.0 - s) * can_start[:2] + s * crate_pos[:2]
            # Blend with live end-effector height so gripper jaws visually hold the crimson can!
            can_p = np.array([xy[0], xy[1], can_start[2] + arc_z], dtype=np.float32)
            ee_anchor = gripper_mid + np.array([0.0, 0.0, -4.5], dtype=np.float32)
            pose[0, lid_can, :3] = 0.55 * can_p + 0.45 * ee_anchor
            pose[0, lid_can, 3:7] = quat_from_euler_zyx(yaw_a * 0.6, math.radians(6.0) * math.sin(math.pi * k), 0.0)
        else:
            k = min(1.0, (u - 0.74) / 0.14)
            drop_z = (1.0 - k * k) * 7.5
            pose[0, lid_can, :3] = np.array([crate_pos[0], crate_pos[1], tbl_top_z + 4.9 + drop_z], dtype=np.float32)

        # Link 12 (Golden Rolling Sphere) & Link 13 (Emerald Block) — elastic collision at frame 42 (u = 0.44)!
        u_hit = 0.44
        impact_xy = np.array([tbl_x + 15.0, tbl_y + 2.0], dtype=np.float32)
        if u <= u_hit:
            kb = u / u_hit
            ball_xy = np.array([tbl_x + 25.0 - 10.0 * kb, tbl_y - 26.0 + 21.0 * kb], dtype=np.float32)
            roll_ang = kb * 5.2
            green_xy = impact_xy.copy()
            green_yaw = 0.0
        else:
            ka = (u - u_hit) / (1.0 - u_hit)
            decel = 1.0 - (1.0 - ka) ** 2.2
            # Golden sphere rebounds toward front-right while emerald cube slides toward center-back!
            ball_xy = np.array([tbl_x + 15.0 + 11.5 * ka, tbl_y - 5.0 - 14.0 * ka], dtype=np.float32)
            roll_ang = 5.2 - ka * 4.4
            green_xy = impact_xy + np.array([-13.5 * decel, 12.0 * decel], dtype=np.float32)
            green_yaw = math.radians(38.0) * decel

        pose[0, lid_ball, :3] = [ball_xy[0], ball_xy[1], tbl_top_z + 4.4]
        pose[0, lid_ball, 3:7] = quat_from_axis_angle((1.0, 0.4, 0.0), roll_ang)
        pose[0, lid_green, :3] = [green_xy[0], green_xy[1], tbl_top_z + 3.8]
        pose[0, lid_green, 3:7] = quat_from_euler_zyx(green_yaw, 0.0, 0.0)

        # Link 14: Fast-spinning & precessing Cyan Diamond Top
        pose[0, lid_top, :3] = [tbl_x - 16.0 + 3.0 * math.cos(u * 6.28), tbl_y - 22.0 + 3.0 * math.sin(u * 6.28), tbl_top_z + 6.5]
        pose[0, lid_top, 3:7] = quat_from_euler_zyx(u * 22.0, math.radians(10.0) * math.sin(u * 9.0), math.radians(10.0) * math.cos(u * 9.0))

        # Link 15: Violet Bottle & Orange Cube gently nudged on back-left of table
        pose[0, lid_pair, :3] = [tbl_x - 17.0, tbl_y + 18.0, tbl_top_z + 5.5]
        pose[0, lid_pair, 3:7] = quat_from_euler_zyx(math.radians(15.0) + 0.12 * math.sin(u * 6.28), 0.0, 0.0)

        # Smooth 6-DoF orbiting camera watching the tabletop action
        az = math.radians(-22.0 + 44.0 * math.sin(math.pi * u))
        rad_cam = 96.0 - 10.0 * math.sin(math.pi * u)
        eye = [
            tbl_x + rad_cam * math.cos(az),
            tbl_y + rad_cam * math.sin(az) * 0.75,
            84.0 + 8.0 * math.sin(2.0 * math.pi * u),
        ]
        cam_arr = cam_look_at(eye, [tbl_x + 3.0, tbl_y + 3.0, tbl_top_z + 8.0])[None, :]

        d_pose.copy_from_numpy(pose)
        d_cam.copy_from_numpy(cam_arr)
        rc = rt.fn_lightfield(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out.data_ptr(),
            P, S, 1, mesh["V"], mesh["T"], mesh["L"], W, H, 76.0, 0.98, 1, 1, 1, rt.stream,
        )
        assert rc == 0, f"Video 1 frame {fi} failed: {rc}"
        rt.synchronize()
        rgbd = d_out.to_numpy()[0].astype(np.float32)
        rgb_u8 = np.clip(rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        dep_u8 = depth_to_colormap(rgbd[..., 3], d_min=0.45, d_max=4.2)

        pad, hdr = 6, 44
        canvas = Image.new("RGB", (2 * W + 3 * pad, H + hdr + 2 * pad), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        stage_txt = "Reach & Grasp Red Can" if u < 0.28 else ("Lift & Carry + Sphere-Block Collision!" if u < 0.72 else "Drop into Blue Crate & Retract")
        dr.text(
            (10, 14),
            f"Huawei {soc} AIV Hardware Render | Scene 1: Multi-Object Pick-and-Place & Collision | {stage_txt} (Frame {fi+1:02d}/{n_frames})",
            fill=(241, 245, 249),
        )
        canvas.paste(Image.fromarray(rgb_u8), (pad, hdr))
        canvas.paste(Image.fromarray(dep_u8), (2 * pad + W, hdr))
        dr.text((pad + 8, hdr + 8), "RGB (UE5 LightField + 16 Dynamic Links + Oak + Shadow)", fill=(255, 255, 255))
        dr.text((2 * pad + W + 8, hdr + 8), "Fused Metric Depth Z* (FP16)", fill=(255, 255, 255))
        frames_canvas.append(np.asarray(canvas))

    dt = time.perf_counter() - t0
    sz = save_mp4_and_gif(
        frames_canvas,
        out_dir / "ascend910b2_vid1_tabletop_pick_and_collide.mp4",
        out_dir / "ascend910b2_vid1_tabletop_pick_and_collide.gif",
        fps=30,
    )
    Image.fromarray(frames_canvas[48]).save(out_dir / "ascend910b2_vid1_keyframe.png")
    return {"frames": n_frames, "elapsed_s": round(dt, 3), **sz}


# =============================================================================
# Video 2: Indoor Hall Multi-Agent Mobile Rovers + Quadrotor Drone + Bouncing Balls
# =============================================================================

def render_video2_indoor_multiagent(rt: AscendRuntime, cap: dict, out_dir: Path, soc: str) -> dict:
    print("\n[Video 2/4] Rendering Indoor Multi-Agent Rovers + Flying Quadrotor + Dynamic Obstacles (2x2 Quad-Cam)...", flush=True)
    mb = KernelMeshBuilder()

    # Link 0: Subtle floor marker pad at hall center
    mb.add_compound_link([(*mb.prim_box(0.0, 0.0, 0.0, 32.0, 32.0, 1.2), (0.24, 0.28, 0.34), 0.50)])

    # Rover A (Mobile Manipulator): Link 1 = Chassis + 4 Wheels, Link 2 = Panning Turret, Link 3 = Articulated Arm + Sensor Head
    dark_w = (0.15, 0.16, 0.18)
    rov_a_chassis = [
        (*mb.prim_box(0.0, 0.0, 5.0, 34.0, 24.0, 9.0), (0.94, 0.44, 0.10), 0.28),
        (*mb.prim_box(15.0, 0.0, 7.5, 5.0, 18.0, 4.0), (0.95, 0.88, 0.25), 0.22),
        (*mb.prim_box(11.0,  13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(11.0, -13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(-11.0, 13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(-11.0,-13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
    ]
    lid_ra_base = mb.add_compound_link(rov_a_chassis)
    lid_ra_tur = mb.add_compound_link([
        (*mb.prim_cylinder(0.0, 0.0, 0.0, 7.5, 8.0, segs=8), (0.86, 0.88, 0.92), 0.26),
        (*mb.prim_box(4.0, 0.0, 6.0, 8.0, 8.0, 6.0), (0.20, 0.52, 0.90), 0.25),
    ])
    lid_ra_arm = mb.add_compound_link([
        (*mb.prim_box(10.0, 0.0, 8.0, 22.0, 4.5, 4.5), (0.90, 0.92, 0.95), 0.25),
        (*mb.prim_box(21.0, 0.0, 8.0, 5.5, 9.0, 5.5), (0.92, 0.20, 0.22), 0.22),
    ])

    # Rover B (Autonomous Delivery Rover): Link 4 = Blue Chassis + 4 Wheels, Link 5 = Cargo Bed + Gold Parcel Box
    rov_b_chassis = [
        (*mb.prim_box(0.0, 0.0, 5.0, 34.0, 24.0, 8.5), (0.14, 0.48, 0.90), 0.28),
        (*mb.prim_box(11.0,  13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(11.0, -13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(-11.0, 13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
        (*mb.prim_box(-11.0,-13.0, 0.0, 10.0, 3.5, 10.0), dark_w, 0.45),
    ]
    lid_rb_base = mb.add_compound_link(rov_b_chassis)
    lid_rb_cargo = mb.add_compound_link([
        (*mb.prim_box(0.0, 0.0, 0.0, 22.0, 18.0, 3.0), (0.78, 0.80, 0.84), 0.30),
        (*mb.prim_box(-1.0, 0.0, 8.0, 15.0, 14.0, 13.0), (0.95, 0.72, 0.14), 0.30),
    ])

    # Quadrotor Drone C: Link 6 = Fuselage + X-arms, Links 7..10 = 4 Spinning Rotor Blades!
    drone_body = [
        (*mb.prim_box(0.0, 0.0, 0.0, 16.0, 10.0, 5.5), (0.10, 0.84, 0.48), 0.22),
        (*mb.prim_box(7.0, 0.0, -1.0, 5.0, 6.0, 4.0), (0.95, 0.25, 0.20), 0.20),
        (*mb.prim_box(0.0, 0.0, 1.0, 34.0, 2.6, 2.0), (0.20, 0.22, 0.25), 0.35),
        (*mb.prim_box(0.0, 0.0, 1.0, 2.6, 34.0, 2.0), (0.20, 0.22, 0.25), 0.35),
    ]
    lid_dr_body = mb.add_compound_link(drone_body)
    lid_rotors = []
    for _ in range(4):
        lid_rotors.append(mb.add_compound_link([
            (*mb.prim_box(0.0, 0.0, 0.0, 14.0, 2.4, 0.9), (0.92, 0.95, 0.98), 0.18),
            (*mb.prim_box(0.0, 0.0, 0.0, 2.4, 14.0, 0.9), (0.92, 0.95, 0.98), 0.18),
        ]))

    # Dynamic Moving Obstacles:
    # Link 11: Patrolling Red/White Caution Obstacle Pillar Cart
    lid_cart = mb.add_compound_link([
        (*mb.prim_box(0.0, 0.0, 3.5, 18.0, 18.0, 7.0), (0.22, 0.24, 0.28), 0.38),
        (*mb.prim_cylinder(0.0, 0.0, 16.0, 5.5, 18.0, segs=8), (0.92, 0.18, 0.16), 0.26),
        (*mb.prim_cylinder(0.0, 0.0, 28.0, 5.7, 7.0, segs=8), (0.96, 0.96, 0.98), 0.22),
    ])
    # Link 12 & 13: Two Bouncing Physics Spheres (Magenta & Electric Cyan)
    lid_b1 = mb.add_compound_link([(*mb.prim_icosphere(0.0, 0.0, 0.0, 7.5), (0.92, 0.18, 0.72), 0.18)])
    lid_b2 = mb.add_compound_link([(*mb.prim_icosphere(0.0, 0.0, 0.0, 6.8), (0.12, 0.85, 0.96), 0.18)])
    # Link 14: Floating Rotating Gold Diamond Beacon
    lid_beacon = mb.add_compound_link([(*mb.prim_octahedron(0.0, 0.0, 0.0, 7.0, 7.0, 10.0), (0.98, 0.78, 0.15), 0.15)])

    mesh = mb.build()
    print(f"  Mesh built: L={mesh['L']}, V={mesh['V']}, T={mesh['T']}", flush=True)

    P = int(cap["probes_pos_cm"].shape[0])
    S = int(cap["probes_rgb_u8"].shape[2])
    W, H = 256, 224
    n_cams = 3  # 3 synchronized cameras inside the exact same shared 3D world (`cams_per_world = 3`)!
    n_frames = 96

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])
    d_ppos = NpuBuffer(rt, cap["probes_pos_cm"].astype(np.float32))
    d_prgb = NpuBuffer(rt, pack_probes_rgb_two_plane(cap["probes_rgb_u8"].astype(np.uint8)))
    d_prad = NpuBuffer(rt, cap["probes_rad_cm"].astype(np.float32))

    d_pose = NpuBuffer(rt, shape=(1, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(n_cams, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, n_cams * mesh["V"] * 32))
    d_out = NpuBuffer(rt, shape=(n_cams, H, W, 4), dtype=np.float16)

    floor_z = 4.0  # UE5 indoor floor height in cm
    rotor_offs = [
        np.array([17.0, 0.0, 3.0], dtype=np.float32),
        np.array([-17.0, 0.0, 3.0], dtype=np.float32),
        np.array([0.0, 17.0, 3.0], dtype=np.float32),
        np.array([0.0, -17.0, 3.0], dtype=np.float32),
    ]

    frames_canvas: list[np.ndarray] = []
    t0 = time.perf_counter()
    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        ph = 2.0 * math.pi * (fi / float(n_frames))
        pose = np.zeros((1, mesh["L"], 7), dtype=np.float32)
        pose[:, :, 6] = 1.0
        pose[0, 0, :3] = [10.0, 55.0, floor_z + 0.6]

        # Rover A drives from y = -58 -> +152 cm along an S-avoidance curve
        ra_y = -58.0 + 210.0 * u
        ra_x = -32.0 - 24.0 * math.sin(math.pi * u)
        ra_dy = 210.0
        ra_dx = -24.0 * math.pi * math.cos(math.pi * u)
        ra_yaw = math.atan2(ra_dy, ra_dx)
        q_ra = quat_from_euler_zyx(ra_yaw, 0.0, 0.0)
        pose[0, lid_ra_base, :3] = [ra_x, ra_y, floor_z + 5.0]
        pose[0, lid_ra_base, 3:7] = q_ra
        tur_yaw = ra_yaw + 0.55 * math.sin(ph * 2.0)
        pose[0, lid_ra_tur, :3] = [ra_x, ra_y, floor_z + 18.0]
        pose[0, lid_ra_tur, 3:7] = quat_from_euler_zyx(tur_yaw, 0.0, 0.0)
        pose[0, lid_ra_arm, :3] = [ra_x, ra_y, floor_z + 22.0]
        pose[0, lid_ra_arm, 3:7] = quat_from_euler_zyx(tur_yaw, -0.25 - 0.25 * math.sin(ph * 3.0), 0.0)

        # Rover B drives opposite direction y = +155 -> -52 cm on the right lane
        rb_y = 155.0 - 207.0 * u
        rb_x = 34.0 + 22.0 * math.sin(math.pi * u)
        rb_yaw = math.atan2(-207.0, 22.0 * math.pi * math.cos(math.pi * u))
        pose[0, lid_rb_base, :3] = [rb_x, rb_y, floor_z + 5.0]
        pose[0, lid_rb_base, 3:7] = quat_from_euler_zyx(rb_yaw, 0.0, 0.0)
        pose[0, lid_rb_cargo, :3] = [rb_x, rb_y, floor_z + 15.0]
        pose[0, lid_rb_cargo, 3:7] = quat_from_euler_zyx(rb_yaw, 0.06 * math.sin(ph * 4.0), 0.0)

        # Quadrotor Drone C flies a dynamic 3D figure-8 overhead at z = 95..135 cm
        dr_x = 58.0 * math.sin(ph)
        dr_y = 55.0 + 68.0 * math.sin(ph) * math.cos(ph)
        dr_z = 112.0 + 18.0 * math.cos(ph * 2.0)
        dr_vx = 58.0 * math.cos(ph)
        dr_vy = 68.0 * math.cos(2.0 * ph)
        dr_yaw = math.atan2(dr_vy, dr_vx)
        q_dr = quat_from_euler_zyx(dr_yaw, math.radians(-10.0), math.radians(16.0) * math.cos(ph))
        dr_pos = np.array([dr_x, dr_y, dr_z], dtype=np.float32)
        pose[0, lid_dr_body, :3] = dr_pos
        pose[0, lid_dr_body, 3:7] = q_dr
        for ri, rlid in enumerate(lid_rotors):
            pose[0, rlid, :3] = dr_pos + quat_rotate_vec(q_dr, rotor_offs[ri])
            q_spin = quat_from_axis_angle((0.0, 0.0, 1.0), fi * 1.35 * (1 if ri % 2 == 0 else -1))
            pose[0, rlid, 3:7] = quat_mul(q_dr, q_spin)

        # Patrolling Caution Cart crossing center hall
        cart_x = 46.0 * math.cos(ph)
        cart_y = 52.0 + 12.0 * math.sin(ph * 2.0)
        pose[0, lid_cart, :3] = [cart_x, cart_y, floor_z]
        pose[0, lid_cart, 3:7] = quat_from_euler_zyx(ph, 0.0, 0.0)

        # Bouncing Spheres 1 & 2 (parabolic gravity arcs!)
        b1_z = floor_z + 7.5 + 38.0 * abs(math.sin(ph * 2.5))
        pose[0, lid_b1, :3] = [-15.0 + 48.0 * math.cos(ph * 1.0 + 0.8), 105.0 + 34.0 * math.sin(ph * 1.0 + 0.8), b1_z]
        b2_z = floor_z + 6.8 + 32.0 * abs(math.cos(ph * 3.0))
        pose[0, lid_b2, :3] = [18.0 + 42.0 * math.sin(ph * 1.0), -10.0 + 36.0 * math.cos(ph * 1.0), b2_z]

        # Floating Spinning Gold Beacon
        pose[0, lid_beacon, :3] = [8.0, 55.0, 82.0 + 8.0 * math.sin(ph * 3.0)]
        pose[0, lid_beacon, 3:7] = quat_from_euler_zyx(fi * 0.22, 0.2, 0.0)

        # 3 Synchronized Cameras in the same world (`cams_per_world = 3`):
        # Cam 0: Elevated Room Corner Surveillance Cam watching the entire multi-agent hall
        cam0 = cam_look_at([102.0 - 18.0 * math.sin(ph * 0.5), -58.0 + 20.0 * math.cos(ph * 0.5), 118.0], [0.0, 62.0, 42.0])
        # Cam 1: Rover A Onboard Front Ego-Cam looking ahead at oncoming Rover B, Cart, Bouncing Balls & Drone!
        ego_fwd = np.array([math.cos(ra_yaw), math.sin(ra_yaw), 0.08], dtype=np.float32)
        ego_eye = np.array([ra_x, ra_y, floor_z + 28.0], dtype=np.float32) + 14.0 * ego_fwd
        cam1 = cam_look_at(ego_eye, ego_eye + 95.0 * ego_fwd)
        # Cam 2: High Opposite-Side Drone & Hall Follow-Cam
        cam2 = cam_look_at([-88.0 + 20.0 * math.cos(ph), 152.0 - 18.0 * math.sin(ph), 122.0], [dr_x * 0.35, 45.0, 48.0])
        cams_arr = np.stack([cam0, cam1, cam2], axis=0)

        d_pose.copy_from_numpy(pose)
        d_cam.copy_from_numpy(cams_arr)
        rc = rt.fn_lightfield(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out.data_ptr(),
            P, S, n_cams, mesh["V"], mesh["T"], mesh["L"], W, H, 82.0, 0.98, 1, 1, n_cams, rt.stream,
        )
        assert rc == 0, f"Video 2 frame {fi} failed: {rc}"
        rt.synchronize()
        rgbd = d_out.to_numpy().astype(np.float32)
        rgb_u8 = np.clip(rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        dep0_u8 = depth_to_colormap(rgbd[0, ..., 3], d_min=0.5, d_max=5.2)

        pad, hdr = 6, 44
        canvas = Image.new("RGB", (2 * W + 3 * pad, 2 * H + hdr + 3 * pad), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        dr.text(
            (10, 14),
            f"Huawei {soc} | Scene 2: Multi-Agent Rovers + Flying Quadrotor + Bouncing Balls (Frame {fi+1:02d}/{n_frames})",
            fill=(241, 245, 249),
        )
        panels = [
            (rgb_u8[0], "1) Hall Surveillance Cam (RGB)"),
            (rgb_u8[1], "2) Rover-A Onboard Ego-Cam (RGB)"),
            (rgb_u8[2], "3) Aerial Follow-Cam (RGB)"),
            (dep0_u8,   "4) Fused Metric Depth Z* (Static + 15 Dynamic Bodies)"),
        ]
        for idx, (im_arr, lbl) in enumerate(panels):
            gx, gy = idx % 2, idx // 2
            px = pad + gx * (W + pad)
            py = hdr + gy * (H + pad)
            canvas.paste(Image.fromarray(im_arr), (px, py))
            dr.text((px + 7, py + 7), lbl, fill=(255, 255, 255))
        frames_canvas.append(np.asarray(canvas))

    dt = time.perf_counter() - t0
    sz = save_mp4_and_gif(
        frames_canvas,
        out_dir / "ascend910b2_vid2_indoor_multiagent_rovers_drone.mp4",
        out_dir / "ascend910b2_vid2_indoor_multiagent_rovers_drone.gif",
        fps=30,
    )
    Image.fromarray(frames_canvas[36]).save(out_dir / "ascend910b2_vid2_keyframe.png")
    return {"frames": n_frames, "elapsed_s": round(dt, 3), **sz}


# =============================================================================
# Video 3: Outdoor UE 5.8.2 BigCity Skyscraper Street — 4-UAV Swarm + Ring Gates + Vehicles
# =============================================================================

def render_video3_outdoor_bigcity_uav(rt: AscendRuntime, city_cap: dict, out_dir: Path, soc: str) -> dict:
    print("\n[Video 3/4] Rendering Outdoor UE5 BigCity 4-UAV Swarm + 3D Ring Gates + Street Vehicles...", flush=True)
    # Recenter outdoor probe coordinates around P13 so FP32 coordinates stay near (0,0,0) with sub-mm precision!
    raw_pos = city_cap["probes_pos_cm"].astype(np.float64)
    origin_cm = raw_pos[13].copy()
    ppos_cm = (raw_pos - origin_cm[None, :]).astype(np.float32)

    mb = KernelMeshBuilder()

    def make_quadrotor_parts(body_rgb: tuple[float, float, float], scale: float = 1.0):
        s = scale
        r_col = (0.88, 0.92, 0.96)
        arm_c = (0.18, 0.20, 0.24)
        return [
            (*mb.prim_box(0, 0, 0, 56 * s, 32 * s, 16 * s), body_rgb, 0.22),
            (*mb.prim_box(0, 0, 3 * s, 110 * s, 8 * s, 6 * s), arm_c, 0.35),
            (*mb.prim_box(0, 0, 3 * s, 8 * s, 110 * s, 6 * s), arm_c, 0.35),
            (*mb.prim_disc_z( 55 * s, 0, 8 * s, 24 * s, segs=3), r_col, 0.18),
            (*mb.prim_disc_z(-55 * s, 0, 8 * s, 24 * s, segs=3), r_col, 0.18),
            (*mb.prim_disc_z(0,  55 * s, 8 * s, 24 * s, segs=3), r_col, 0.18),
            (*mb.prim_disc_z(0, -55 * s, 8 * s, 24 * s, segs=3), r_col, 0.18),
        ]

    # Links 0..3: 4-UAV Autonomous Formation (Crimson Lead, Cyan WingL, Gold WingR, Lime Scout)
    lid_uav0 = mb.add_compound_link(make_quadrotor_parts((0.94, 0.18, 0.20), scale=1.0))
    lid_uav1 = mb.add_compound_link(make_quadrotor_parts((0.10, 0.82, 0.96), scale=0.92))
    lid_uav2 = mb.add_compound_link(make_quadrotor_parts((0.98, 0.74, 0.12), scale=0.92))
    lid_uav3 = mb.add_compound_link(make_quadrotor_parts((0.20, 0.90, 0.34), scale=0.90))

    # Links 4..6: 3 Giant 3D Neon Aerial Ring Gates (4 beams forming a 4.4m x 3.4m hollow gate frame!)
    def make_gate_parts(rgb: tuple[float, float, float]):
        gw, gh, th = 440.0, 340.0, 26.0
        return [
            (*mb.prim_box(0, -0.5 * gw, 0, th, th, gh), rgb, -0.5),  # unlit bright neon emissive!
            (*mb.prim_box(0,  0.5 * gw, 0, th, th, gh), rgb, -0.5),
            (*mb.prim_box(0, 0,  0.5 * gh, th, gw + th, th), rgb, -0.5),
            (*mb.prim_box(0, 0, -0.5 * gh, th, gw + th, th), rgb, -0.5),
        ]

    lid_g0 = mb.add_compound_link(make_gate_parts((1.00, 0.50, 0.08)))
    lid_g1 = mb.add_compound_link(make_gate_parts((0.10, 0.92, 1.00)))
    lid_g2 = mb.add_compound_link(make_gate_parts((0.96, 0.22, 0.88)))

    # Links 7..8: 2 Counter-Flying Air-Taxi / Cargo Drones with Suspended Payloads
    lid_opp0 = mb.add_compound_link(
        make_quadrotor_parts((0.76, 0.24, 0.95), scale=1.15)
        + [(*mb.prim_box(0, 0, -32, 42, 36, 32), (0.95, 0.62, 0.14), 0.28)]
    )
    lid_opp1 = mb.add_compound_link(
        make_quadrotor_parts((0.96, 0.42, 0.12), scale=1.10)
        + [(*mb.prim_box(0, 0, -30, 38, 34, 30), (0.20, 0.72, 0.95), 0.28)]
    )

    # Links 9..11: 3 Moving Street Vehicles below in the city canyon (Yellow City Bus, Blue Delivery Van, Crimson Car)
    lid_bus = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 620, 210, 230), (0.95, 0.76, 0.14), 0.28)])
    lid_van = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 430, 190, 180), (0.16, 0.52, 0.92), 0.26)])
    lid_car = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 380, 175, 130), (0.92, 0.22, 0.24), 0.22)])

    mesh = mb.build()
    print(f"  Outdoor Mesh built: L={mesh['L']}, V={mesh['V']}, T={mesh['T']}", flush=True)

    P = int(ppos_cm.shape[0])
    S = int(city_cap["probes_rgb_u8"].shape[2])
    W, H = 304, 240
    n_cams = 2  # Cam 0: Formation Chase Cam | Cam 1: Lead UAV Onboard FPV Cam
    n_frames = 96

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])
    d_ppos = NpuBuffer(rt, ppos_cm)
    d_prgb = NpuBuffer(rt, pack_probes_rgb_two_plane(city_cap["probes_rgb_u8"].astype(np.uint8)))
    d_prad = NpuBuffer(rt, city_cap["probes_rad_cm"].astype(np.float32))

    d_pose = NpuBuffer(rt, shape=(1, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(n_cams, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, n_cams * mesh["V"] * 32))
    d_out = NpuBuffer(rt, shape=(n_cams, H, W, 4), dtype=np.float16)

    # Smooth spline waypoints along the verified downtown street canyon P11 -> P12 -> P13 -> P14 -> P15 -> P16
    street_pts = ppos_cm[11:17].copy()  # 6 probes spanning ~68 meters down the skyscraper street!

    def sample_street_spline(t_norm: float) -> tuple[np.ndarray, np.ndarray]:
        t_c = max(0.0, min(1.0, t_norm)) * (len(street_pts) - 1)
        i0 = min(len(street_pts) - 2, int(math.floor(t_c)))
        f = t_c - i0
        pos = (1.0 - f) * street_pts[i0] + f * street_pts[i0 + 1]
        tan = street_pts[i0 + 1] - street_pts[i0]
        tan = tan / max(float(np.linalg.norm(tan)), 1e-6)
        return pos.astype(np.float32), tan.astype(np.float32)

    # Place 3 aerial neon ring gates along the flight path at t = 0.26, 0.54, 0.82 (with gentle dynamic sway!)
    gate_ts = [0.26, 0.54, 0.82]
    gate_x_offsets = [120.0, -135.0, 95.0]

    frames_canvas: list[np.ndarray] = []
    t0 = time.perf_counter()
    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        ph = 2.0 * math.pi * (fi / float(n_frames))
        pose = np.zeros((1, mesh["L"], 7), dtype=np.float32)
        pose[:, :, 6] = 1.0

        # Swarm flies from t = 0.08 to 0.90 along the street canyon, banking smoothly through the 3 slalom gates!
        t_lead = 0.08 + 0.82 * u
        base_p, fwd_dir = sample_street_spline(t_lead)
        street_yaw = math.atan2(float(fwd_dir[1]), float(fwd_dir[0]))

        # Slalom weave matching the 3 gates: sin wave peaking near t=0.26 (+120), t=0.54 (-135), t=0.82 (+95)
        slalom_lat = 125.0 * math.sin(2.0 * math.pi * (t_lead - 0.12) / 0.56)
        slalom_z = 55.0 * math.cos(2.0 * math.pi * (t_lead - 0.12) / 0.56)
        right_vec = np.array([-fwd_dir[1], fwd_dir[0], 0.0], dtype=np.float32)
        lead_pos = base_p + right_vec * slalom_lat + np.array([0.0, 0.0, slalom_z], dtype=np.float32)
        bank_roll = math.radians(22.0) * math.cos(2.0 * math.pi * (t_lead - 0.12) / 0.56)
        yaw_weave = street_yaw + math.radians(14.0) * math.cos(2.0 * math.pi * (t_lead - 0.12) / 0.56)

        pose[0, lid_uav0, :3] = lead_pos
        pose[0, lid_uav0, 3:7] = quat_from_euler_zyx(yaw_weave, math.radians(-6.0), bank_roll)

        # Wingmen & Scout in dynamic 3D diamond formation
        w1_pos = lead_pos - fwd_dir * 165.0 - right_vec * (135.0 + 25.0 * math.sin(ph * 2.0)) + np.array([0, 0, 28.0], dtype=np.float32)
        w2_pos = lead_pos - fwd_dir * 165.0 + right_vec * (135.0 + 25.0 * math.cos(ph * 2.0)) + np.array([0, 0, 28.0], dtype=np.float32)
        sc_pos = lead_pos + fwd_dir * 210.0 + right_vec * (55.0 * math.sin(ph * 3.0)) + np.array([0, 0, 42.0 * math.cos(ph * 2.0)], dtype=np.float32)

        for ulid, upos, r_mul in [(lid_uav1, w1_pos, 1.15), (lid_uav2, w2_pos, 0.9), (lid_uav3, sc_pos, 1.3)]:
            pose[0, ulid, :3] = upos
            pose[0, ulid, 3:7] = quat_from_euler_zyx(yaw_weave, math.radians(-7.0), bank_roll * r_mul)

        # 3 Neon Ring Gates (gently oscillating vertically & rotating slightly)
        for gi, (glid, gt, gx_off) in enumerate(zip([lid_g0, lid_g1, lid_g2], gate_ts, gate_x_offsets)):
            gp, gtan = sample_street_spline(gt)
            gright = np.array([-gtan[1], gtan[0], 0.0], dtype=np.float32)
            gz_off = 55.0 * math.cos(2.0 * math.pi * (gt - 0.12) / 0.56) + 18.0 * math.sin(ph + gi)
            pose[0, glid, :3] = gp + gright * gx_off + np.array([0.0, 0.0, gz_off], dtype=np.float32)
            pose[0, glid, 3:7] = quat_from_euler_zyx(math.atan2(float(gtan[1]), float(gtan[0])), 0.0, 0.08 * math.sin(ph * 2.0 + gi))

        # 2 Counter-Flying Cargo Air-Taxis flying opposite direction down the street canyon!
        for oi, (olid, t0_opp, lat_opp, z_opp) in enumerate([(lid_opp0, 0.92, -230.0, 140.0), (lid_opp1, 0.68, 240.0, -90.0)]):
            t_opp = (t0_opp - 0.75 * u) % 1.0
            op, otan = sample_street_spline(t_opp)
            oright = np.array([-otan[1], otan[0], 0.0], dtype=np.float32)
            pose[0, olid, :3] = op + oright * lat_opp + np.array([0.0, 0.0, z_opp + 25.0 * math.sin(ph * 2.0 + oi)], dtype=np.float32)
            pose[0, olid, 3:7] = quat_from_euler_zyx(math.atan2(float(-otan[1]), float(-otan[0])), math.radians(-5.0), 0.0)

        # 3 Street Vehicles moving along the avenue ~12-15 meters below probe altitude
        for vi, (vlid, vt0, vspd, vlat) in enumerate([
            (lid_bus, 0.20,  0.55, -260.0),
            (lid_van, 0.85, -0.60,  250.0),
            (lid_car, 0.45,  0.75, -90.0),
        ]):
            vt = max(0.02, min(0.98, vt0 + vspd * u))
            vp, vtan = sample_street_spline(vt)
            vright = np.array([-vtan[1], vtan[0], 0.0], dtype=np.float32)
            vyaw = math.atan2(float(vtan[1] * np.sign(vspd)), float(vtan[0] * np.sign(vspd)))
            pose[0, vlid, :3] = vp + vright * vlat + np.array([0.0, 0.0, -1150.0], dtype=np.float32)
            pose[0, vlid, 3:7] = quat_from_euler_zyx(vyaw, 0.0, 0.0)

        # Cam 0: Third-Person Formation Chase Camera behind the 4-UAV diamond swarm
        chase_eye = lead_pos - fwd_dir * 380.0 - right_vec * (slalom_lat * 0.25) + np.array([0.0, 0.0, 105.0], dtype=np.float32)
        cam0 = cam_look_at(chase_eye, lead_pos + fwd_dir * 420.0 + np.array([0.0, 0.0, -35.0], dtype=np.float32), roll_deg=math.degrees(bank_roll) * 0.35)

        # Cam 1: Lead UAV Onboard FPV Camera flying straight through the neon ring gates!
        fpv_eye = lead_pos + fwd_dir * 48.0 + np.array([0.0, 0.0, 12.0], dtype=np.float32)
        fpv_tgt = fpv_eye + np.array([math.cos(yaw_weave) * 900.0, math.sin(yaw_weave) * 900.0, -45.0], dtype=np.float32)
        cam1 = cam_look_at(fpv_eye, fpv_tgt, roll_deg=math.degrees(bank_roll) * 0.65)
        cams_arr = np.stack([cam0, cam1], axis=0)

        d_pose.copy_from_numpy(pose)
        d_cam.copy_from_numpy(cams_arr)
        rc = rt.fn_lightfield(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out.data_ptr(),
            P, S, n_cams, mesh["V"], mesh["T"], mesh["L"], W, H, 84.0, 0.98, 0, 1, n_cams, rt.stream,
        )
        assert rc == 0, f"Video 3 frame {fi} failed: {rc}"
        rt.synchronize()
        rgbd = d_out.to_numpy().astype(np.float32)
        rgb_u8 = np.clip(rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        # Outdoor log-compressed depth colormap (1.5m .. 90m) so near drones, mid gates, and far skyscrapers all pop!
        dep_log = np.log1p(np.clip(rgbd[0, ..., 3], 0.0, 120.0))
        dep_u8 = depth_to_colormap(dep_log, d_min=math.log1p(1.2), d_max=math.log1p(85.0))

        pad, hdr = 6, 44
        canvas = Image.new("RGB", (3 * W + 4 * pad, H + hdr + 2 * pad), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        dr.text(
            (10, 14),
            f"Huawei {soc} | Scene 3: Outdoor UE5 BigCity 4-UAV Swarm + 3D Neon Gates + Air/Street Traffic (Frame {fi+1:02d}/{n_frames})",
            fill=(241, 245, 249),
        )
        for ci_p, (im_arr, lbl) in enumerate([
            (rgb_u8[0], "1) 4-UAV Swarm Chase Cam (RGB)"),
            (rgb_u8[1], "2) Lead Drone Onboard FPV (RGB)"),
            (dep_u8,    "3) Outdoor Metric Depth Z* (1..90m)"),
        ]):
            px = pad + ci_p * (W + pad)
            canvas.paste(Image.fromarray(im_arr), (px, hdr))
            dr.text((px + 7, hdr + 7), lbl, fill=(15, 23, 42) if ci_p < 2 else (255, 255, 255))
        frames_canvas.append(np.asarray(canvas))

    dt = time.perf_counter() - t0
    sz = save_mp4_and_gif(
        frames_canvas,
        out_dir / "ascend910b2_vid3_outdoor_bigcity_uav_swarm.mp4",
        out_dir / "ascend910b2_vid3_outdoor_bigcity_uav_swarm.gif",
        fps=30,
    )
    Image.fromarray(frames_canvas[32]).save(out_dir / "ascend910b2_vid3_keyframe.png")
    return {"frames": n_frames, "elapsed_s": round(dt, 3), **sz}


# =============================================================================
# Video 4: Single-Launch 4x4 (16 Concurrent Worlds) Heterogeneous Dynamic Rollout Wall
# =============================================================================

def render_video4_16world_wall(rt: AscendRuntime, cap: dict, gold: dict, out_dir: Path, soc: str) -> dict:
    print("\n[Video 4/4] Rendering 16-World Single-Launch Heterogeneous Dynamic Parallel Wall...", flush=True)
    mb = KernelMeshBuilder()
    build_compact_oak_table_and_7dof_arm(mb, gold)

    # Add 5 extra dynamic interactive objects per world:
    # Link 10: Bouncing Red Sphere, Link 11: Orbiting Mini-Quadrotor, Link 12: Sliding Gold Block,
    # Link 13: Spinning Cyan Diamond, Link 14: Green Target Cylinder
    lid_sph = mb.add_compound_link([(*mb.prim_icosphere(0, 0, 0, 5.2), (0.94, 0.20, 0.26), 0.18)])
    lid_uav = mb.add_compound_link([
        (*mb.prim_box(0, 0, 0, 14, 9, 4.5), (0.12, 0.86, 0.52), 0.22),
        (*mb.prim_box(0, 0, 1, 28, 2.2, 1.8), (0.20, 0.22, 0.25), 0.35),
        (*mb.prim_box(0, 0, 1, 2.2, 28, 1.8), (0.20, 0.22, 0.25), 0.35),
        (*mb.prim_disc_z(14, 0, 3, 6.5, segs=6), (0.92, 0.95, 0.98), 0.18),
        (*mb.prim_disc_z(-14, 0, 3, 6.5, segs=6), (0.92, 0.95, 0.98), 0.18),
    ])
    lid_blk = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 8.0, 8.0, 8.0), (0.96, 0.74, 0.14), 0.26)])
    lid_dia = mb.add_compound_link([(*mb.prim_octahedron(0, 0, 0, 5.0, 5.0, 7.5), (0.14, 0.82, 0.96), 0.18)])
    lid_cyl = mb.add_compound_link([(*mb.prim_cylinder(0, 0, 0, 3.6, 10.5, segs=8), (0.58, 0.26, 0.92), 0.25)])

    mesh = mb.build()
    P = int(cap["probes_pos_cm"].shape[0])
    S = int(cap["probes_rgb_u8"].shape[2])
    n_worlds = 16
    W, H = 160, 144
    n_frames = 80

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])
    d_ppos = NpuBuffer(rt, cap["probes_pos_cm"].astype(np.float32))
    d_prgb = NpuBuffer(rt, pack_probes_rgb_two_plane(cap["probes_rgb_u8"].astype(np.uint8)))
    d_prad = NpuBuffer(rt, cap["probes_rad_cm"].astype(np.float32))

    d_pose = NpuBuffer(rt, shape=(n_worlds, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(n_worlds, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, n_worlds * mesh["V"] * 32))
    d_out = NpuBuffer(rt, shape=(n_worlds, H, W, 4), dtype=np.float16)

    base_poses4 = gold["poses"][:, :10].copy()
    base_cams4 = gold["cam_deg"][[0, 2, 4, 6]].copy()

    frames_canvas: list[np.ndarray] = []
    t0 = time.perf_counter()
    for fi in range(n_frames):
        ph_base = 2.0 * math.pi * (fi / float(n_frames))
        poses = np.zeros((n_worlds, mesh["L"], 7), dtype=np.float32)
        poses[:, :, 6] = 1.0
        cams = np.zeros((n_worlds, 6), dtype=np.float32)

        for w in range(n_worlds):
            r_idx = w % 4
            poses[w, :10] = base_poses4[r_idx].copy()
            tbl = poses[w, 0, :3].copy()
            top_z = float(tbl[2]) + 2.0
            spd = 1.0 + 0.25 * (w // 4)
            ph = ph_base * spd + 0.55 * w

            # Distinct robot arm policy trajectory per world
            yaw_a = math.radians(42.0) * math.sin(ph)
            elb_a = math.radians(26.0) * math.cos(ph * 1.5 + w)
            piv_b = poses[w, 2, :3].copy()
            apply_joint_rotation(poses[w], [2, 3, 4, 5, 6, 7, 8, 9], piv_b, np.array([0.0, 0.0, 1.0]), yaw_a)
            piv_e = poses[w, 4, :3].copy()
            apply_joint_rotation(poses[w], [4, 5, 6, 7, 8, 9], piv_e, np.array([-math.sin(yaw_a), math.cos(yaw_a), 0.0]), elb_a)

            # 5 dynamic objects moving differently in every world!
            poses[w, lid_sph, :3] = [tbl[0] + 16.0 * math.cos(ph), tbl[1] + 20.0 * math.sin(ph), top_z + 5.2 + 16.0 * abs(math.sin(ph * 2.0))]
            poses[w, lid_uav, :3] = [tbl[0] + 26.0 * math.sin(ph), tbl[1] + 26.0 * math.cos(ph), top_z + 34.0 + 8.0 * math.sin(ph * 2.0)]
            poses[w, lid_uav, 3:7] = quat_from_euler_zyx(ph + 1.57, 0.0, math.radians(15.0) * math.cos(ph))
            poses[w, lid_blk, :3] = [tbl[0] - 14.0 + 12.0 * math.sin(ph), tbl[1] - 18.0, top_z + 4.0]
            poses[w, lid_blk, 3:7] = quat_from_euler_zyx(ph * 0.8, 0.0, 0.0)
            poses[w, lid_dia, :3] = [tbl[0] + 15.0, tbl[1] + 20.0, top_z + 8.0 + 4.0 * math.cos(ph * 2.0)]
            poses[w, lid_dia, 3:7] = quat_from_euler_zyx(fi * 0.25 + w, 0.15, 0.0)
            poses[w, lid_cyl, :3] = [tbl[0] - 15.0, tbl[1] + 16.0 + 10.0 * math.cos(ph), top_z + 5.3]

            # Distinct 6-DoF camera orbit per world
            bc = base_cams4[r_idx].copy()
            rel = bc[:2] - tbl[:2]
            orb = math.radians(26.0) * math.sin(ph_base + 0.4 * w)
            co, so = math.cos(orb), math.sin(orb)
            cams[w, 0] = tbl[0] + co * rel[0] - so * rel[1]
            cams[w, 1] = tbl[1] + so * rel[0] + co * rel[1]
            cams[w, 2] = bc[2] + 7.0 * math.sin(ph_base * 2.0 + w)
            cams[w, 3] = bc[3] - 3.0 * math.sin(ph_base * 2.0 + w)
            cams[w, 4] = bc[4] + math.degrees(orb)
            cams[w, 5] = 0.0

        # ONE single batched Ascend 910B2 kernel launch renders all 16 worlds at once!
        d_pose.copy_from_numpy(poses)
        d_cam.copy_from_numpy(cams)
        rc = rt.fn_lightfield(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out.data_ptr(),
            P, S, n_worlds, mesh["V"], mesh["T"], mesh["L"], W, H, 78.0, 0.98, 1, 1, 1, rt.stream,
        )
        assert rc == 0, f"Video 4 frame {fi} failed: {rc}"
        rt.synchronize()
        rgbd = d_out.to_numpy().astype(np.float32)
        rgb_u8 = np.clip(rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)

        pad, hdr = 4, 44
        canvas = Image.new("RGB", (4 * W + 5 * pad, 4 * H + hdr + 5 * pad), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        dr.text(
            (10, 14),
            f"Huawei {soc} | Scene 4: 16 Concurrent Heterogeneous Worlds (1 Batched Kernel Call/Step: Robots + Drones + Balls) | Frame {fi+1:02d}/{n_frames}",
            fill=(241, 245, 249),
        )
        for w in range(n_worlds):
            gx, gy = w % 4, w // 4
            px = pad + gx * (W + pad)
            py = hdr + gy * (H + pad)
            canvas.paste(Image.fromarray(rgb_u8[w]), (px, py))
            dr.text((px + 5, py + 4), f"W{w:02d}", fill=(255, 255, 255))
        frames_canvas.append(np.asarray(canvas))

    dt = time.perf_counter() - t0
    sz = save_mp4_and_gif(
        frames_canvas,
        out_dir / "ascend910b2_vid4_16world_parallel_wall.mp4",
        out_dir / "ascend910b2_vid4_16world_parallel_wall.gif",
        fps=25,
    )
    Image.fromarray(frames_canvas[24]).save(out_dir / "ascend910b2_vid4_keyframe.png")
    return {"frames": n_frames, "elapsed_s": round(dt, 3), **sz}


def main() -> None:
    root = Path(__file__).resolve().parent
    so_path = root / "build" / "libspatialrt_ascend910b.so"
    if not so_path.exists():
        so_path = root / "build" / "lib" / "libspatialrt_ascend910b.so"
    assert so_path.exists(), f"Missing {so_path}"

    rt = AscendRuntime(so_path, device_id=0)
    soc = rt.soc_name
    data_dir = Path("/mnt/qinxukun/spatialrt_ascend910b_port/data")
    cap = dict(np.load(data_dir / "ue5_mp3d_robolab_workcell_capsule.npz", allow_pickle=False))
    gold = dict(np.load(data_dir / "cuda_golden_suite.npz", allow_pickle=False))
    city_cap = dict(np.load(data_dir / "cap_001_bigcity_s128.npz", allow_pickle=False))

    out_dir = root / "results" / "showcase_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = render_video1_tabletop_manip(rt, cap, gold, out_dir, soc)
    r2 = render_video2_indoor_multiagent(rt, cap, out_dir, soc)
    r3 = render_video3_outdoor_bigcity_uav(rt, city_cap, out_dir, soc)
    r4 = render_video4_16world_wall(rt, cap, gold, out_dir, soc)

    manifest = {
        "soc": soc,
        "kernel_version": "v3.0 (0x000300)",
        "videos": {
            "vid1_tabletop_pick_and_collide": r1,
            "vid2_indoor_multiagent_rovers_drone": r2,
            "vid3_outdoor_bigcity_uav_swarm": r3,
            "vid4_16world_parallel_wall": r4,
        },
    }
    (out_dir / "showcase_videos_receipt.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== ALL 4 HUAWEI ASCEND 910B2 SHOWCASE VIDEOS COMPLETED ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
