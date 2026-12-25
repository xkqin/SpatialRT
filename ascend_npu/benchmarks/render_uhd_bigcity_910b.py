#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra-HD (1920x1080 2x2-SSAA G-Buffer & 1280x720 S=1024 24MP-Probe 360 LightField)
Outdoor UE 5.8.2 Big_City_LVL Multi-UAV + Neon Slalom Gates + Air/Street Traffic Showcase
Rendered Live on Huawei Ascend 910B2 AIV Hardware (v3.1).
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_showcase_videos_910b import (
    KernelMeshBuilder,
    cam_look_at,
    quat_from_axis_angle,
    quat_from_euler_zyx,
    quat_mul,
    quat_rotate_vec,
)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from spatialrt_ascend import AscendRuntime, NpuBuffer, pack_probes_rgb_two_plane


def decode_packed_jpegs(flat_u8: np.ndarray, offs: np.ndarray) -> np.ndarray:
    n = len(offs) - 1
    first = np.asarray(Image.open(io.BytesIO(flat_u8[int(offs[0]) : int(offs[1])].tobytes())).convert("RGB"), dtype=np.uint8)
    out = np.empty((n, *first.shape), dtype=np.uint8)
    out[0] = first
    for i in range(1, n):
        b = flat_u8[int(offs[i]) : int(offs[i + 1])].tobytes()
        out[i] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)
    return out


def upsample_depth_2x_edge_safe(dep_cm: np.ndarray, edge_thresh_cm: float = 85.0) -> np.ndarray:
    """2x depth upsampler that uses bilinear on smooth surfaces and nearest-neighbor across building silhouettes
    to completely eliminate mid-air depth-interpolation halo artifacts (co-designed via Intern-AI API audit)."""
    h, w = dep_cm.shape
    nn = np.repeat(np.repeat(dep_cm, 2, axis=0), 2, axis=1)
    bil = np.asarray(
        Image.fromarray(dep_cm.astype(np.float32), mode="F").resize((w * 2, h * 2), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    pad = np.pad(dep_cm, ((0, 1), (0, 1)), mode="edge")
    d00 = pad[:h, :w]
    d01 = pad[:h, 1 : w + 1]
    d10 = pad[1 : h + 1, :w]
    d11 = pad[1 : h + 1, 1 : w + 1]
    d_max = np.maximum(np.maximum(d00, d01), np.maximum(d10, d11))
    d_min = np.minimum(np.minimum(d00, d01), np.minimum(d10, d11))
    smooth_2x = np.repeat(np.repeat((d_max - d_min) < edge_thresh_cm, 2, axis=0), 2, axis=1)
    return np.where(smooth_2x, bil, nn).astype(np.float32)


def depth_to_turbo_outdoor(depth_m: np.ndarray, d_near: float = 2.5, d_far: float = 180.0) -> np.ndarray:
    """Log-metric outdoor depth visualization so both nearby UAVs (3-15m) and skyscrapers (20-180m) are crisp."""
    valid = (depth_m > 0.1) & (depth_m < 550.0)
    d_clamped = np.clip(depth_m, d_near, d_far)
    t = (np.log(d_clamped) - math.log(d_near)) / max(math.log(d_far) - math.log(d_near), 1e-5)
    t = np.where(valid, 1.0 - np.clip(t, 0.0, 1.0), 0.05)  # bright warm near -> cool deep blue far
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.where(valid[..., None], rgb, np.array([0.07, 0.11, 0.20], dtype=np.float32))
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def canyon_local_to_recentered_cm(meta: dict, origin_cm: np.ndarray, lx_m: float, ly_m: float, lz_m: float) -> np.ndarray:
    ax, ay = meta["ave_xy_cm"]
    fx, fy = meta["dir_fwd_ave"]
    rx, ry = meta["dir_right_ave"]
    p_ue = np.array([
        float(ax + lx_m * 100.0 * rx + ly_m * 100.0 * fx),
        float(ay + lx_m * 100.0 * ry + ly_m * 100.0 * fy),
        float(meta["datum_z_cm"] + lz_m * 100.0),
    ], dtype=np.float64)
    return (p_ue - origin_cm).astype(np.float32)


def finalize_mesh(mb: KernelMeshBuilder, max_v: int, max_t: int) -> dict:
    vp = np.concatenate(mb.v_pos, axis=0).astype(np.float32)
    vn = np.concatenate(mb.v_nrm, axis=0).astype(np.float32)
    vc = np.concatenate(mb.v_col, axis=0).astype(np.float32)
    vl = np.concatenate(mb.v_link, axis=0).astype(np.int32)
    tr = np.concatenate(mb.tris, axis=0).astype(np.int32)
    assert len(vp) <= max_v and len(tr) <= max_t, f"Mesh overflow: V={len(vp)}/{max_v}, T={len(tr)}/{max_t}"
    return {"v_pos": vp, "v_nrm": vn, "v_col": vc, "v_link": vl, "tris": tr, "V": len(vp), "T": len(tr), "L": mb.num_links}


def build_uhd_mode_a_mesh() -> tuple[dict, dict]:
    """High-detail dynamic scene for Mode A (V <= 980, T <= 1010, L <= 24 -> 100% zero-spill UB SRAM!).
    Note: Street vehicles occupy caster links {0, 6, 8, 11} (>16m below aerial camera) so mid-air UAVs never trigger
    the indoor 3.8m tabletop contact shadow."""
    mb = KernelMeshBuilder()
    ids: dict = {}

    def add_street_bus() -> int:
        return mb.add_compound_link([
            (*mb.prim_box(0, 0, 0, 780, 235, 165), (0.14, 0.44, 0.88), 0.24),       # metallic sapphire lower body
            (*mb.prim_box(0, 0, 95, 760, 228, 70), (0.10, 0.13, 0.18), 0.12),       # glossy tinted glass cabin band
            (*mb.prim_box(392, 0, -25, 10, 190, 28), (0.98, 0.96, 0.86), -0.5),     # glowing LED headlights
        ])

    def add_delivery_truck() -> int:
        return mb.add_compound_link([
            (*mb.prim_box(165, 0, -15, 150, 205, 155), (0.18, 0.72, 0.88), 0.22),   # cyan cab
            (*mb.prim_box(-75, 0, 15, 330, 215, 215), (0.86, 0.90, 0.95), 0.30),    # crisp white cargo box
        ])

    def add_city_taxi() -> int:
        return mb.add_compound_link([
            (*mb.prim_box(0, 0, -18, 420, 182, 78), (0.95, 0.76, 0.08), 0.20),      # glossy taxi yellow body
            (*mb.prim_box(-20, 0, 42, 220, 158, 56), (0.12, 0.15, 0.20), 0.12),     # dark glass roof + sign
        ])

    def add_sport_suv() -> int:
        return mb.add_compound_link([
            (*mb.prim_box(0, 0, -16, 445, 192, 86), (0.88, 0.14, 0.20), 0.18),      # metallic crimson body
            (*mb.prim_box(-18, 0, 48, 255, 168, 60), (0.11, 0.14, 0.19), 0.12),     # tinted cabin
        ])

    # Slot 0: Street Bus
    ids["bus"] = add_street_bus()  # lid 0

    # Slot 1: Lead Quadrotor Body (high-detail sleek carbon + crimson aero shell + icosphere dome + LED bar)
    arm_c = (0.14, 0.16, 0.20)
    ids["lead_body"] = mb.add_compound_link([
        (*mb.prim_box(0, 0, 0, 62, 34, 15), (0.92, 0.14, 0.18), 0.18),              # glossy crimson aero hull
        (*mb.prim_icosphere(10, 0, 10, 14), (0.10, 0.14, 0.22), 0.10),              # smooth glass sensor canopy (20t)
        (*mb.prim_box(0, 0, 2, 118, 8.5, 6.0), arm_c, 0.30),                        # carbon X-arm 1
        (*mb.prim_box(0, 0, 2, 8.5, 118, 6.0), arm_c, 0.30),                        # carbon X-arm 2
        (*mb.prim_box(0,  22, -13, 46, 3.5, 12), arm_c, 0.35),                      # right landing skid
        (*mb.prim_box(0, -22, -13, 46, 3.5, 12), arm_c, 0.35),                      # left landing skid
        (*mb.prim_box(30, 0, -7, 14, 14, 12), (0.20, 0.24, 0.30), 0.16),            # front gimbal camera pod
        (*mb.prim_box(-31, 0, 2, 5, 24, 6), (0.10, 0.96, 1.00), -0.5),              # bright emissive cyan tail strobe!
    ])  # lid 1 (104 tris)

    # Slots 2..5: 4 Independent Live-Spinning 4-Blade Rotors for Lead UAV!
    ids["lead_rotors"] = []
    for _ in range(4):
        rlid = mb.add_compound_link([
            (*mb.prim_box(0, 0, 0, 52, 5.2, 1.6), (0.88, 0.93, 0.98), 0.15),        # blade pair A
            (*mb.prim_box(0, 0, 0.4, 5.2, 52, 1.6), (0.20, 0.88, 0.98), 0.15),      # blade pair B (cyan-tipped)
        ])  # 24 tris each -> 96 tris total
        ids["lead_rotors"].append(rlid)  # lids 2, 3, 4, 5

    # Slot 6: Delivery Truck (caster slot 6 safely on street!)
    ids["truck"] = add_delivery_truck()  # lid 6

    # Slot 7: Wingman UAV-1 (Electric Cyan)
    def make_wing_uav(hull_rgb: tuple[float, float, float], led_rgb: tuple[float, float, float], s: float = 0.94):
        r_col = (0.86, 0.92, 0.98)
        return [
            (*mb.prim_box(0, 0, 0, 58 * s, 32 * s, 15 * s), hull_rgb, 0.18),
            (*mb.prim_octahedron(6 * s, 0, 10 * s, 16 * s, 12 * s, 8 * s), (0.12, 0.16, 0.24), 0.12),
            (*mb.prim_box(0, 0, 2.5 * s, 112 * s, 8 * s, 5.5 * s), arm_c, 0.32),
            (*mb.prim_box(0, 0, 2.5 * s, 8 * s, 112 * s, 5.5 * s), arm_c, 0.32),
            (*mb.prim_box(-29 * s, 0, 2 * s, 5 * s, 22 * s, 5.5 * s), led_rgb, -0.5),
            (*mb.prim_disc_z( 56 * s, 0, 7.5 * s, 25 * s, segs=6), r_col, 0.16),
            (*mb.prim_disc_z(-56 * s, 0, 7.5 * s, 25 * s, segs=6), r_col, 0.16),
            (*mb.prim_disc_z(0,  56 * s, 7.5 * s, 25 * s, segs=6), r_col, 0.16),
            (*mb.prim_disc_z(0, -56 * s, 7.5 * s, 25 * s, segs=6), r_col, 0.16),
        ]  # 80 tris

    ids["wing1"] = mb.add_compound_link(make_wing_uav((0.08, 0.78, 0.96), (0.20, 1.00, 0.55), 0.94))  # lid 7

    # Slot 8: City Taxi (caster slot 8 safely on street!)
    ids["taxi"] = add_city_taxi()  # lid 8

    # Slots 9, 10: Wingman UAV-2 (Solar Gold) & Wingman UAV-3 (Emerald Scout)
    ids["wing2"] = mb.add_compound_link(make_wing_uav((0.96, 0.76, 0.10), (1.00, 0.35, 0.15), 0.94))  # lid 9
    ids["wing3"] = mb.add_compound_link(make_wing_uav((0.16, 0.88, 0.38), (0.15, 0.95, 1.00), 0.90))  # lid 10

    # Slot 11: Sport SUV (caster slot 11 safely on street!)
    ids["suv"] = add_sport_suv()  # lid 11

    # Slots 12..14: 3 Dual-Layer Titanium + Glowing Emissive Neon Slalom Gates!
    def make_dual_neon_gate(neon_rgb: tuple[float, float, float]):
        gw, gh = 450.0, 340.0
        truss = (0.16, 0.19, 0.25)
        return [
            # Outer dark metallic structural frame
            (*mb.prim_box(0, -0.5 * gw - 10, 0, 26, 16, gh + 32), truss, 0.22),
            (*mb.prim_box(0,  0.5 * gw + 10, 0, 26, 16, gh + 32), truss, 0.22),
            (*mb.prim_box(0, 0,  0.5 * gh + 10, 26, gw + 36, 16), truss, 0.22),
            (*mb.prim_box(0, 0, -0.5 * gh - 10, 26, gw + 36, 16), truss, 0.22),
            # Inner pure emissive neon light-bars (rough = -0.5 -> unlit crisp sRGB!)
            (*mb.prim_box(0, -0.5 * gw + 5, 0, 16, 14, gh), neon_rgb, -0.5),
            (*mb.prim_box(0,  0.5 * gw - 5, 0, 16, 14, gh), neon_rgb, -0.5),
            (*mb.prim_box(0, 0,  0.5 * gh - 5, 16, gw, 14), neon_rgb, -0.5),
            (*mb.prim_box(0, 0, -0.5 * gh + 5, 16, gw, 14), neon_rgb, -0.5),
        ]  # 96 tris

    ids["gates"] = [
        mb.add_compound_link(make_dual_neon_gate((0.08, 0.94, 1.00))),  # Gate 0: Electric Cyan
        mb.add_compound_link(make_dual_neon_gate((1.00, 0.48, 0.08))),  # Gate 1: Neon Amber-Orange
        mb.add_compound_link(make_dual_neon_gate((0.96, 0.20, 0.88))),  # Gate 2: Neon Magenta
    ]

    # Slots 15..16: 2 Counter-Flying Heavy Air-Cargo Drones with Suspended Parcel Pods
    ids["opp0"] = mb.add_compound_link(
        make_wing_uav((0.68, 0.22, 0.94), (1.00, 0.85, 0.15), 1.16)
        + [(*mb.prim_box(0, 0, -34, 44, 38, 32), (0.14, 0.78, 0.96), 0.24)]
    )  # 92 tris
    ids["opp1"] = mb.add_compound_link(
        make_wing_uav((0.20, 0.56, 0.96), (1.00, 0.25, 0.35), 1.12)
        + [(*mb.prim_box(0, 0, -32, 40, 36, 30), (0.96, 0.78, 0.12), 0.24)]
    )  # 92 tris

    mesh = finalize_mesh(mb, max_v=1024, max_t=1024)
    return mesh, ids


def build_uhd_mode_b_mesh() -> tuple[dict, dict]:
    """Zero-spill UB-resident dynamic scene for Mode B 720p S=1024 LightField (V <= 296, T <= 524, L <= 16)."""
    mb = KernelMeshBuilder()
    ids: dict = {}
    arm_c = (0.15, 0.17, 0.22)

    # Lead UAV + 4 live-spinning rotor blades
    ids["lead_body"] = mb.add_compound_link([
        (*mb.prim_box(0, 0, 0, 62, 34, 15), (0.92, 0.14, 0.18), 0.18),
        (*mb.prim_octahedron(8, 0, 10, 16, 12, 8), (0.10, 0.14, 0.22), 0.12),
        (*mb.prim_box(0, 0, 2, 118, 8.5, 6.0), arm_c, 0.30),
        (*mb.prim_box(0, 0, 2, 8.5, 118, 6.0), arm_c, 0.30),
        (*mb.prim_box(-31, 0, 2, 5, 24, 6), (0.10, 0.96, 1.00), -0.5),
    ])  # 38v, 56t -> wait: 8+6+8+8+8 = 38v, 12+8+12+12+12 = 56t
    ids["lead_rotors"] = [
        mb.add_compound_link([(*mb.prim_box(0, 0, 0, 52, 6.0, 1.8), (0.88, 0.94, 1.00), 0.15)])
        for _ in range(4)
    ]  # 32v, 48t

    def make_compact_uav(rgb: tuple[float, float, float], led: tuple[float, float, float], s: float = 0.94):
        return [
            (*mb.prim_box(0, 0, 0, 58 * s, 32 * s, 15 * s), rgb, 0.18),
            (*mb.prim_box(0, 0, 2.5 * s, 112 * s, 8 * s, 5.5 * s), arm_c, 0.32),
            (*mb.prim_box(0, 0, 2.5 * s, 8 * s, 112 * s, 5.5 * s), arm_c, 0.32),
            (*mb.prim_octahedron(-28 * s, 0, 2 * s, 5 * s, 12 * s, 4 * s), led, -0.5),
        ]  # 30v, 44t

    ids["wing1"] = mb.add_compound_link(make_compact_uav((0.08, 0.78, 0.96), (0.20, 1.00, 0.55), 0.94))
    ids["wing2"] = mb.add_compound_link(make_compact_uav((0.96, 0.76, 0.10), (1.00, 0.35, 0.15), 0.94))
    ids["wing3"] = mb.add_compound_link(make_compact_uav((0.16, 0.88, 0.38), (0.15, 0.95, 1.00), 0.90))

    def make_neon_gate(rgb: tuple[float, float, float]):
        gw, gh, th = 450.0, 340.0, 22.0
        return [
            (*mb.prim_box(0, -0.5 * gw, 0, th, th, gh), rgb, -0.5),
            (*mb.prim_box(0,  0.5 * gw, 0, th, th, gh), rgb, -0.5),
            (*mb.prim_box(0, 0,  0.5 * gh, th, gw + th, th), rgb, -0.5),
            (*mb.prim_box(0, 0, -0.5 * gh, th, gw + th, th), rgb, -0.5),
        ]  # 32v, 48t

    ids["gates"] = [
        mb.add_compound_link(make_neon_gate((0.08, 0.94, 1.00))),
        mb.add_compound_link(make_neon_gate((1.00, 0.48, 0.08))),
        mb.add_compound_link(make_neon_gate((0.96, 0.20, 0.88))),
    ]
    ids["opp0"] = mb.add_compound_link([
        (*mb.prim_box(0, 0, 0, 66, 38, 17), (0.68, 0.22, 0.94), 0.18),
        (*mb.prim_box(0, 0, 3, 126, 9, 6), arm_c, 0.32),
        (*mb.prim_box(0, 0, -30, 42, 36, 28), (0.14, 0.78, 0.96), 0.24),
    ])  # 24v, 36t
    ids["bus"] = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 760, 230, 220), (0.14, 0.44, 0.88), 0.24)])  # 8v, 12t
    ids["taxi"] = mb.add_compound_link([(*mb.prim_box(0, 0, 0, 420, 182, 130), (0.95, 0.76, 0.08), 0.20)]) # 8v, 12t

    mesh = finalize_mesh(mb, max_v=296, max_t=524)
    assert mesh["L"] <= 16, f"Mode B L overflow: L={mesh['L']}"
    return mesh, ids


def populate_canyon_poses(
    fi: int,
    n_frames: int,
    meta: dict,
    origin_cm: np.ndarray,
    ids: dict,
    num_links: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Computes synchronized 6-DoF dynamic poses for the 4-UAV swarm, spinning rotors, 3 neon slalom gates,
    counter-flying cargo drones, and street traffic in recentered `Canyon_S3_DowntownNE` coordinates."""
    u = fi / float(n_frames - 1)
    ph = 2.0 * math.pi * (fi / float(n_frames))
    pose = np.zeros((1, num_links, 7), dtype=np.float32)
    pose[:, :, 6] = 1.0

    ave_yaw = math.radians(float(meta["yaw_ave_ue_deg"]))
    street_rel_m = (float(meta["street_z_cm"]) - float(meta["datum_z_cm"])) * 0.01  # -16.0 m below datum

    # Lead UAV exact trajectory matching baked Chase/FPV cameras (`ly_m = -34 + 66*u`)
    ly_lead = -34.0 + 66.0 * u
    sp = 2.0 * math.pi * (u - 0.08) / 0.60
    lx_lead = 2.1 * math.sin(sp)
    lz_lead = 4.6 + 0.9 * math.cos(sp)
    lead_p = canyon_local_to_recentered_cm(meta, origin_cm, lx_lead, ly_lead, lz_lead)

    dlx_dly = 2.1 * (2.0 * math.pi / 0.60) * math.cos(sp) / 66.0
    yaw_lead = ave_yaw + math.atan2(dlx_dly, 1.0)
    bank_rad = math.radians(18.0 * math.cos(sp))
    pitch_rad = math.radians(-8.5)
    q_lead = quat_from_euler_zyx(yaw_lead, pitch_rad, bank_rad)

    pose[0, ids["lead_body"], :3] = lead_p
    pose[0, ids["lead_body"], 3:7] = q_lead

    rotor_offs = [
        np.array([ 59.0,  0.0, 7.5], dtype=np.float32),
        np.array([-59.0,  0.0, 7.5], dtype=np.float32),
        np.array([  0.0,  59.0, 7.5], dtype=np.float32),
        np.array([  0.0, -59.0, 7.5], dtype=np.float32),
    ]
    for ri, rlid in enumerate(ids["lead_rotors"]):
        pose[0, rlid, :3] = lead_p + quat_rotate_vec(q_lead, rotor_offs[ri])
        spin_ang = fi * 1.45 * (1.0 if ri % 2 == 0 else -1.0) + ri * 0.7
        pose[0, rlid, 3:7] = quat_mul(q_lead, quat_from_axis_angle((0.0, 0.0, 1.0), spin_ang))

    # 3 Wingman UAVs flying in dynamic V-diamond formation ahead/beside the Lead UAV (clearly visible in BOTH Chase & FPV!)
    wing_specs = [
        ("wing1", -1.65, +2.8, +0.35, 0.5),
        ("wing2", +1.65, +3.2, +0.25, 1.4),
        ("wing3", +0.15, +6.4, +0.75, 2.3),
    ]
    for wkey, w_dx, w_dy, w_dz, w_ph in wing_specs:
        u_w = min(1.05, u + w_dy / 66.0)
        sp_w = 2.0 * math.pi * (u_w - 0.08) / 0.60
        lx_w = 1.65 * math.sin(sp_w) + w_dx + 0.25 * math.sin(ph * 2.0 + w_ph)
        ly_w = ly_lead + w_dy
        lz_w = 4.6 + 0.75 * math.cos(sp_w) + w_dz + 0.18 * math.cos(ph * 2.0 + w_ph)
        wp = canyon_local_to_recentered_cm(meta, origin_cm, lx_w, ly_w, lz_w)
        wyaw = ave_yaw + math.atan2(1.65 * (2.0 * math.pi / 0.60) * math.cos(sp_w) / 66.0, 1.0)
        pose[0, ids[wkey], :3] = wp
        pose[0, ids[wkey], 3:7] = quat_from_euler_zyx(wyaw, math.radians(-8.0), math.radians(15.0 * math.cos(sp_w)))

    # 3 Dual-Layer Neon Aerial Slalom Gates aligned right along the slalom apexes!
    gate_us = [0.23, 0.53, 0.83]
    for gi, gu in enumerate(gate_us):
        g_ly = -34.0 + 66.0 * gu
        g_sp = 2.0 * math.pi * (gu - 0.08) / 0.60
        g_lx = 2.0 * math.sin(g_sp) + 0.22 * math.sin(ph + gi * 1.7)
        g_lz = 4.75 + 0.85 * math.cos(g_sp)
        gp = canyon_local_to_recentered_cm(meta, origin_cm, g_lx, g_ly, g_lz)
        pose[0, ids["gates"][gi], :3] = gp
        pose[0, ids["gates"][gi], 3:7] = quat_from_euler_zyx(
            ave_yaw + math.radians(6.0 * math.sin(ph + gi)),
            0.0,
            math.radians(4.0 * math.cos(ph + gi)),
        )

    # Counter-flying cargo drones cruising in opposite upper/outer aerial lanes
    opp0_ly = 34.0 - 70.0 * u
    opp0_p = canyon_local_to_recentered_cm(meta, origin_cm, -4.6 + 0.5 * math.sin(ph * 2.0), opp0_ly, 6.4)
    pose[0, ids["opp0"], :3] = opp0_p
    pose[0, ids["opp0"], 3:7] = quat_from_euler_zyx(ave_yaw + math.pi, math.radians(-6.0), math.radians(8.0 * math.sin(ph * 2.0)))

    if "opp1" in ids:
        opp1_ly = 22.0 - 64.0 * u
        opp1_p = canyon_local_to_recentered_cm(meta, origin_cm, +4.8 + 0.4 * math.cos(ph * 2.0), opp1_ly, 3.6)
        pose[0, ids["opp1"], :3] = opp1_p
        pose[0, ids["opp1"], 3:7] = quat_from_euler_zyx(ave_yaw + math.pi, math.radians(-5.0), 0.0)

    # Moving Street Traffic driving strictly inside the two open central asphalt lanes (`lx = -2.05m` & `lx = +2.05m`, clear of curb parked cars)!
    pose[0, ids["bus"], :3] = canyon_local_to_recentered_cm(meta, origin_cm, +2.05, -4.0 + 40.0 * u, street_rel_m + 1.25)
    pose[0, ids["bus"], 3:7] = quat_from_euler_zyx(ave_yaw, 0.0, 0.0)

    pose[0, ids["taxi"], :3] = canyon_local_to_recentered_cm(meta, origin_cm, -2.05, 46.0 - 48.0 * u, street_rel_m + 0.72)
    pose[0, ids["taxi"], 3:7] = quat_from_euler_zyx(ave_yaw + math.pi, 0.0, 0.0)

    if "truck" in ids:
        pose[0, ids["truck"], :3] = canyon_local_to_recentered_cm(meta, origin_cm, -2.05, 20.0 - 44.0 * u, street_rel_m + 1.15)
        pose[0, ids["truck"], 3:7] = quat_from_euler_zyx(ave_yaw + math.pi, 0.0, 0.0)
    if "suv" in ids:
        pose[0, ids["suv"], :3] = canyon_local_to_recentered_cm(meta, origin_cm, +2.05, 22.0 + 40.0 * u, street_rel_m + 0.75)
        pose[0, ids["suv"], 3:7] = quat_from_euler_zyx(ave_yaw, 0.0, 0.0)

    return pose, lead_p, ave_yaw


def pack_frames_q98(frames_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4:4:4 chroma (subsampling=0) Q98 frame packing for 15x faster SSH download with visually lossless fidelity."""
    blobs = []
    for arr in frames_u8:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=98, subsampling=0)
        blobs.append(np.frombuffer(buf.getvalue(), dtype=np.uint8))
    lens = np.array([len(b) for b in blobs], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    return np.concatenate(blobs, axis=0).astype(np.uint8), offs


def draw_pip_card(canvas: Image.Image, img_arr: np.ndarray, x: int, y: int, label: str, border_rgb=(56, 189, 248)) -> None:
    h, w, _ = img_arr.shape
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([x - 3, y - 24, x + w + 2, y + h + 2], fill=(10, 15, 28), outline=border_rgb, width=2)
    dr.text((x + 6, y - 19), label, fill=(241, 245, 249))
    canvas.paste(Image.fromarray(img_arr), (x, y))


def render_uhd_1080p_mode_a(rt: AscendRuntime, gb_npz_path: Path, out_dir: Path, soc: str) -> dict:
    print("\n[UHD-1/2] Rendering 1920x1080 (2048x1152 2x2-SSAA) Full-Lumen BigCity Mode-A Video on Ascend 910B2...", flush=True)
    z = np.load(gb_npz_path, allow_pickle=False)
    meta = json.loads(str(z["canyon_meta_json"]))
    lead_ue = z["lead_pos_cm"].astype(np.float64)
    origin_cm = lead_ue[len(lead_ue) // 2].copy()

    chase_cams = z["chase_cams"].astype(np.float64).copy()
    chase_cams[:, :3] -= origin_cm[None, :]
    chase_cams_f32 = chase_cams.astype(np.float32)

    fpv_cams = z["fpv_cams"].astype(np.float64).copy()
    fpv_cams[:, :3] -= origin_cm[None, :]
    fpv_cams_f32 = fpv_cams.astype(np.float32)

    chase_rgb_576 = decode_packed_jpegs(z["chase_jpg_flat"], z["chase_jpg_offs"])  # [96, 576, 1024, 3]
    chase_dep_576_cm = z["chase_dep_m_f16"].astype(np.float32) * 100.0
    fpv_rgb_288 = decode_packed_jpegs(z["fpv_jpg_flat"], z["fpv_jpg_offs"])        # [96, 288, 512, 3]
    fpv_dep_288_cm = z["fpv_dep_m_f16"].astype(np.float32) * 100.0

    n_frames = len(chase_rgb_576)
    mesh, ids = build_uhd_mode_a_mesh()
    print(f"  Mode-A UHD Mesh: L={mesh['L']}, V={mesh['V']}, T={mesh['T']}", flush=True)

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])

    # Allocate 1-frame 2x2 SSAA buffers on Ascend 910B2 HBM:
    # Main Chase: 2048x1152 (2x2 SSAA -> 1920x1080) | Onboard FPV: 1024x576 (2x2 SSAA -> 448x252)
    Wc, Hc = 2048, 1152
    Wf, Hf = 1024, 576
    d_bg_rgb_c = NpuBuffer(rt, shape=(1, Hc, Wc, 3), dtype=np.uint8)
    d_bg_dep_c = NpuBuffer(rt, shape=(1, Hc, Wc), dtype=np.float32)
    d_bg_idx = NpuBuffer(rt, np.array([0], dtype=np.int32))
    d_pose = NpuBuffer(rt, shape=(1, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(1, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, mesh["V"] * 32))
    d_out_c = NpuBuffer(rt, shape=(1, Hc, Wc, 4), dtype=np.float16)

    d_bg_rgb_f = NpuBuffer(rt, shape=(1, Hf, Wf, 3), dtype=np.uint8)
    d_bg_dep_f = NpuBuffer(rt, shape=(1, Hf, Wf), dtype=np.float32)
    d_out_f = NpuBuffer(rt, shape=(1, Hf, Wf, 4), dtype=np.float16)

    frames_1080p = np.empty((n_frames, 1080, 1920, 3), dtype=np.uint8)
    t_npu = 0.0
    t0 = time.perf_counter()

    for fi in range(n_frames):
        pose, _, _ = populate_canyon_poses(fi, n_frames, meta, origin_cm, ids, mesh["L"])

        # 2x Lanczos RGB + 2x Edge-Preserving Depth -> Zero silhouette halo + true 2x2 SSAA dynamic 3D edges!
        bg_c_rgb = np.asarray(
            Image.fromarray(chase_rgb_576[fi]).resize((Wc, Hc), resample=Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        bg_c_dep = upsample_depth_2x_edge_safe(chase_dep_576_cm[fi], edge_thresh_cm=85.0)

        bg_f_rgb = np.asarray(
            Image.fromarray(fpv_rgb_288[fi]).resize((Wf, Hf), resample=Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        bg_f_dep = upsample_depth_2x_edge_safe(fpv_dep_288_cm[fi], edge_thresh_cm=85.0)

        tk0 = time.perf_counter()
        d_pose.copy_from_numpy(pose)

        # Launch 1: 2048x1152 Main Chase Camera on 48 AIV cores
        d_bg_rgb_c.copy_from_numpy(bg_c_rgb[None])
        d_bg_dep_c.copy_from_numpy(bg_c_dep[None])
        d_cam.copy_from_numpy(chase_cams_f32[fi : fi + 1])
        rc = rt.fn_gbuffer(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_bg_rgb_c.data_ptr(), d_bg_dep_c.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(), d_bg_idx.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out_c.data_ptr(),
            1, mesh["V"], mesh["T"], mesh["L"], Wc, Hc, 74.0, 1.12, 1, 1, rt.stream,
        )
        assert rc == 0, f"Mode-A Chase frame {fi} failed: {rc}"

        # Launch 2: 1024x576 Lead-UAV Onboard Nose-Gimbal FPV Camera on 48 AIV cores (hide ego drone self-geometry)
        pose_fpv = pose.copy()
        for self_lid in [ids["lead_body"], *ids["lead_rotors"]]:
            pose_fpv[0, self_lid, 2] = -99999.0
        d_pose.copy_from_numpy(pose_fpv)
        d_bg_rgb_f.copy_from_numpy(bg_f_rgb[None])
        d_bg_dep_f.copy_from_numpy(bg_f_dep[None])
        d_cam.copy_from_numpy(fpv_cams_f32[fi : fi + 1])
        rc2 = rt.fn_gbuffer(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_bg_rgb_f.data_ptr(), d_bg_dep_f.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(), d_bg_idx.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out_f.data_ptr(),
            1, mesh["V"], mesh["T"], mesh["L"], Wf, Hf, 80.0, 1.12, 1, 1, rt.stream,
        )
        assert rc2 == 0, f"Mode-A FPV frame {fi} failed: {rc2}"
        rt.synchronize()
        t_npu += time.perf_counter() - tk0

        rgbd_c = d_out_c.to_numpy()[0].astype(np.float32)
        rgb_c_u8 = np.clip(rgbd_c[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        dep_c_m = rgbd_c[..., 3]

        rgbd_f = d_out_f.to_numpy()[0].astype(np.float32)
        rgb_f_u8 = np.clip(rgbd_f[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # Downsample 2048x1152 -> 1920x1080 (Full-HD 1080p SSAA!)
        main_1080p = Image.fromarray(rgb_c_u8).resize((1920, 1080), resample=Image.Resampling.LANCZOS)

        # Crisp Picture-in-Picture cards (416x234 each) tucked cleanly in bottom-right
        pip_w, pip_h = 416, 234
        fpv_pip = np.asarray(Image.fromarray(rgb_f_u8).resize((pip_w, pip_h), resample=Image.Resampling.LANCZOS), dtype=np.uint8)
        dep_full_u8 = depth_to_turbo_outdoor(dep_c_m, d_near=2.8, d_far=185.0)
        dep_pip = np.asarray(Image.fromarray(dep_full_u8).resize((pip_w, pip_h), resample=Image.Resampling.BILINEAR), dtype=np.uint8)

        draw_pip_card(main_1080p, fpv_pip, 1920 - 2 * pip_w - 36, 1080 - pip_h - 18, "Lead-UAV Onboard FPV (Ascend AIV RGB)", (56, 189, 248))
        draw_pip_card(main_1080p, dep_pip, 1920 - pip_w - 18,     1080 - pip_h - 18, "Fused Metric Depth Z* = min(Zs, Zd)", (250, 204, 21))

        dr = ImageDraw.Draw(main_1080p)
        dr.rectangle([16, 14, 836, 48], fill=(10, 15, 28), outline=(56, 189, 248), width=1)
        dr.text(
            (26, 25),
            f"Huawei {soc} (48 AIV, 0 GPU/RT) | UE 5.8.2 BigCity Full-Lumen 1080p Ultra-HD (2x2 SSAA) | Frame {fi+1:02d}/{n_frames}",
            fill=(248, 250, 252),
        )
        frames_1080p[fi] = np.asarray(main_1080p, dtype=np.uint8)
        if (fi + 1) % 24 == 0:
            print(f"    [Mode-A 1080p] {fi+1}/{n_frames} frames done (NPU render+DMA={t_npu:.2f}s)", flush=True)

    npz_out = out_dir / "ascend910b2_uhd_bigcity_1080p.frames.npz"
    f_flat, f_offs = pack_frames_q98(frames_1080p)
    np.savez(npz_out, jpg_flat=f_flat, jpg_offs=f_offs, shape=np.array(frames_1080p.shape, dtype=np.int32), fps=np.int32(30))
    Image.fromarray(frames_1080p[32]).save(out_dir / "ascend910b2_uhd_bigcity_1080p_keyframe.png")
    dt = time.perf_counter() - t0
    print(f"  [Mode-A 1080p] Saved {npz_out} ({npz_out.stat().st_size/1e6:.1f} MB) in {dt:.1f}s (NPU={t_npu:.2f}s)", flush=True)
    return {"frames": n_frames, "res": "1920x1080 (2048x1152 SSAA)", "npu_s": round(t_npu, 3), "total_s": round(dt, 2)}


def render_uhd_720p_s1024_mode_b(rt: AscendRuntime, cap_npz_path: Path, out_dir: Path, soc: str) -> dict:
    print("\n[UHD-2/2] Rendering 1280x720 Free-Viewpoint 360 LightField (P=20, S=1024, 24MP/probe!) on Ascend 910B2...", flush=True)
    c = np.load(cap_npz_path, allow_pickle=False)
    meta = json.loads(str(c["canyon_meta_json"]))
    raw_ppos = c["probes_pos_cm"].astype(np.float64)
    P = int(raw_ppos.shape[0])
    S = int(c["face_res"])
    origin_cm = raw_ppos[P // 2].copy()
    ppos_cm = (raw_ppos - origin_cm[None, :]).astype(np.float32)

    faces_u8 = decode_packed_jpegs(c["probes_jpg_flat"], c["probes_jpg_offs"])  # [P*6, 1024, 1024, 3]
    probes_rgb_u8 = faces_u8.reshape(P, 6, S, S, 3)
    probes_rad_cm = c["probes_rad_m_f16"].astype(np.float32) * 100.0
    print(f"  Loaded S={S} Capsule: P={P}, RGB={probes_rgb_u8.nbytes/1e6:.1f} MB, Depth={probes_rad_cm.nbytes/1e6:.1f} MB", flush=True)

    mesh, ids = build_uhd_mode_b_mesh()
    print(f"  Mode-B UHD Mesh: L={mesh['L']}, V={mesh['V']}, T={mesh['T']} (100% UB-resident!)", flush=True)

    W, H = 1280, 720
    n_frames = 96

    d_vpos = NpuBuffer(rt, mesh["v_pos"])
    d_vnrm = NpuBuffer(rt, mesh["v_nrm"])
    d_vcol = NpuBuffer(rt, mesh["v_col"])
    d_vlnk = NpuBuffer(rt, mesh["v_link"])
    d_tris = NpuBuffer(rt, mesh["tris"])
    d_ppos = NpuBuffer(rt, ppos_cm)
    d_prgb = NpuBuffer(rt, np.ascontiguousarray(pack_probes_rgb_two_plane(probes_rgb_u8)))
    d_prad = NpuBuffer(rt, probes_rad_cm)

    d_pose = NpuBuffer(rt, shape=(1, mesh["L"], 7), dtype=np.float32)
    d_cam = NpuBuffer(rt, shape=(1, 6), dtype=np.float32)
    d_pv = NpuBuffer(rt, nbytes=max(64, mesh["V"] * 32))
    d_out = NpuBuffer(rt, shape=(1, H, W, 4), dtype=np.float16)

    frames_720p = np.empty((n_frames, H, W, 3), dtype=np.uint8)
    t_npu = 0.0
    t0 = time.perf_counter()

    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        pose, lead_p, _ = populate_canyon_poses(fi, n_frames, meta, origin_cm, ids, mesh["L"])

        # True 360-deg Free-Viewpoint Helicopter Orbiting Camera keeping Lead UAV + Wingmen + Street Traffic framed cleanly!
        ly_lead = -34.0 + 66.0 * u
        sp_lead = 2.0 * math.pi * (u - 0.08) / 0.60
        lx_lead = 2.1 * math.sin(sp_lead)
        orbit_ang = 2.0 * math.pi * u
        cam_lx = 0.55 * lx_lead + 1.85 * math.cos(orbit_ang)
        cam_ly = ly_lead - 4.3 + 0.85 * math.sin(orbit_ang)
        cam_lz = 5.65 + 0.75 * math.sin(orbit_ang * 1.5)
        eye_cm = canyon_local_to_recentered_cm(meta, origin_cm, cam_lx, cam_ly, cam_lz)
        tgt_cm = canyon_local_to_recentered_cm(
            meta, origin_cm,
            0.70 * lx_lead + 0.35 * math.sin(orbit_ang),
            ly_lead + 3.4,
            4.25,
        )
        cam_arr = cam_look_at(eye_cm, tgt_cm, roll_deg=7.5 * math.sin(orbit_ang))[None, :]

        tk0 = time.perf_counter()
        d_pose.copy_from_numpy(pose)
        d_cam.copy_from_numpy(cam_arr)
        rc = rt.fn_lightfield(
            d_vpos.data_ptr(), d_vnrm.data_ptr(), d_vcol.data_ptr(), d_vlnk.data_ptr(), d_tris.data_ptr(),
            d_ppos.data_ptr(), d_prgb.data_ptr(), d_prad.data_ptr(), d_pose.data_ptr(), d_cam.data_ptr(),
            0, d_pv.data_ptr(), 0, 0, d_out.data_ptr(),
            P, S, 1, mesh["V"], mesh["T"], mesh["L"], W, H, 76.0, 1.12, 0, 1, 1, rt.stream,
        )
        assert rc == 0, f"Mode-B S=1024 frame {fi} failed: {rc}"
        rt.synchronize()
        t_npu += time.perf_counter() - tk0

        rgbd = d_out.to_numpy()[0].astype(np.float32)
        rgb_u8 = np.clip(rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        dep_u8 = depth_to_turbo_outdoor(rgbd[..., 3], d_near=2.8, d_far=185.0)

        frame_im = Image.fromarray(rgb_u8)
        pip_w, pip_h = 304, 171
        dep_pip = np.asarray(Image.fromarray(dep_u8).resize((pip_w, pip_h), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
        draw_pip_card(frame_im, dep_pip, W - pip_w - 14, H - pip_h - 14, "360 Raymarched Depth Z* (S=1024)", (250, 204, 21))

        dr = ImageDraw.Draw(frame_im)
        dr.rectangle([12, 10, 796, 40], fill=(10, 15, 28), outline=(168, 85, 247), width=1)
        dr.text(
            (20, 20),
            f"Huawei {soc} | Mode-B 360 Free-Viewpoint LightField (P=20, S=1024, 24MP/probe, 720p) | Frame {fi+1:02d}/{n_frames}",
            fill=(248, 250, 252),
        )
        frames_720p[fi] = np.asarray(frame_im, dtype=np.uint8)
        if (fi + 1) % 24 == 0:
            print(f"    [Mode-B 720p S=1024] {fi+1}/{n_frames} frames done (NPU render={t_npu:.2f}s)", flush=True)

    npz_out = out_dir / "ascend910b2_uhd_bigcity_720p_s1024_lf.frames.npz"
    f_flat, f_offs = pack_frames_q98(frames_720p)
    np.savez(npz_out, jpg_flat=f_flat, jpg_offs=f_offs, shape=np.array(frames_720p.shape, dtype=np.int32), fps=np.int32(30))
    Image.fromarray(frames_720p[32]).save(out_dir / "ascend910b2_uhd_bigcity_720p_s1024_keyframe.png")
    dt = time.perf_counter() - t0
    print(f"  [Mode-B 720p S=1024] Saved {npz_out} ({npz_out.stat().st_size/1e6:.1f} MB) in {dt:.1f}s (NPU={t_npu:.2f}s)", flush=True)
    return {"frames": n_frames, "res": "1280x720 (S=1024 24MP/probe)", "npu_s": round(t_npu, 3), "total_s": round(dt, 2)}


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root.parent / "data"
    out_dir = root / "results" / "showcase_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = AscendRuntime(root / "build" / "libspatialrt_ascend910b.so", device_id=0)
    soc = rt.soc_name
    free_b, tot_b = rt.mem_info()
    print(f"Initialized Huawei {soc} (HBM Free={free_b/1e9:.2f}/{tot_b/1e9:.2f} GB)", flush=True)

    r_a = render_uhd_1080p_mode_a(rt, data_dir / "uhd_bigcity_1080p_gbuffer.npz", out_dir, soc)
    r_b = render_uhd_720p_s1024_mode_b(rt, data_dir / "uhd_canyon_s3_s1024_capsule.npz", out_dir, soc)

    summary = {"soc": soc, "mode_a_1080p_ssaa": r_a, "mode_b_720p_s1024": r_b}
    (out_dir / "uhd_bigcity_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL ULTRA-HD ASCEND 910B2 BIGCITY VIDEOS RENDERED ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
