# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch-NPU port of SpatialRT's decoupled sensor post-DR (photometric + depth).

Follows the CUDA kernel `k_apply_sensor_dr` / `eval_sensor_pixel_dr`
(`csrc/splitspace_kernels.cu:1341-1665`) and consumes the same
`VisualDRController` parameter buffers sampled by `spatialrt/ops/visual_dr.py`.
Per-pixel noise uses torch_npu generators instead of the CUDA integer hash, so
distributions/params are aligned but per-pixel RNG is not bit-identical.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


_GRID_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _grids(dev: torch.device, H: int, W: int, dtype=torch.float32):
    key = (str(dev), H, W, str(dtype))
    got = _GRID_CACHE.get(key)
    if got is None:
        yy, xx = torch.meshgrid(
            torch.arange(H, device=dev, dtype=dtype),
            torch.arange(W, device=dev, dtype=dtype),
            indexing="ij",
        )
        got = (xx, yy)
        _GRID_CACHE[key] = got
    return got


def apply_sensor_post_dr(clean_rgbd: torch.Tensor, ctrl) -> torch.Tensor:
    """Apply photometric + depth DR to `clean_rgbd [N,H,W,4]` fp16 -> degraded fp16."""
    cfg = ctrl.cfg
    dev = clean_rgbd.device
    N, H, W = int(clean_rgbd.shape[0]), int(clean_rgbd.shape[1]), int(clean_rgbd.shape[2])

    rgb = clean_rgbd[..., :3].float()          # [N,H,W,3]
    d_orig = clean_rgbd[..., 3].float()        # [N,H,W]
    d_out = d_orig

    base_seed = (int(ctrl.active_seed) * 0x9E3779B1 + int(ctrl.frame_idx) * 0x85EBCA77 + 0x5F3759DF) & 0x7FFFFFFFFFFFFFFF

    # ------------------------------------------------------------------ photo
    if cfg.enable_photometric_dr and ctrl.photo_params is not None:
        pp = ctrl.photo_params[:N].float()     # [N,12]
        # 0) 3x3 binomial blur (replicate halo), per-camera amount pp[:,8]
        if float(pp[:, 8].max().item()) > 0.0:
            x = rgb.permute(0, 3, 1, 2).contiguous()  # [N,3,H,W]
            xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
            acc = (
                4.0 * xp[:, :, 1:-1, 1:-1]
                + 2.0 * (
                    xp[:, :, 0:-2, 1:-1] + xp[:, :, 2:, 1:-1]
                    + xp[:, :, 1:-1, 0:-2] + xp[:, :, 1:-1, 2:]
                )
                + (
                    xp[:, :, 0:-2, 0:-2] + xp[:, :, 0:-2, 2:]
                    + xp[:, :, 2:, 0:-2] + xp[:, :, 2:, 2:]
                )
            ) * (1.0 / 16.0)
            ba = pp[:, 8].clamp(0.0, 1.0)[:, None, None, None]
            x = x + ba * (acc - x)
            rgb = x.permute(0, 2, 3, 1).contiguous()

        gains = pp[:, 0:3][:, None, None, :]
        bias = pp[:, 3][:, None, None, None]
        ctr = pp[:, 4][:, None, None, None]
        gam = pp[:, 5][:, None, None, None]
        sat = pp[:, 6][:, None, None, None]
        hue = pp[:, 7][:, None, None, None]
        vig = pp[:, 9][:, None, None, None]
        shot = pp[:, 10][:, None, None, None]
        read = pp[:, 11][:, None, None, None]

        r = rgb * gains + bias
        r = (r - 0.5) * ctr + 0.5

        # Rodrigues hue rotation + saturation around neutral axis
        m = r * (1.0 / 3.0)
        m_sum = m.sum(dim=-1, keepdim=True)
        cr = r[..., 0:1] - m_sum
        cg = r[..., 1:2] - m_sum
        cb = r[..., 2:3] - m_sum
        inv_s3 = 0.5773502691896258
        kr = inv_s3 * (cb - cg)
        kg = inv_s3 * (cr - cb)
        kb = inv_s3 * (cg - cr)
        ch = torch.cos(hue)
        sh = torch.sin(hue)
        r = torch.cat([
            m_sum + sat * (cr * ch + kr * sh),
            m_sum + sat * (cg * ch + kg * sh),
            m_sum + sat * (cb * ch + kb * sh),
        ], dim=-1)

        if float(vig.max().item()) > 0.0:
            xx, yy = _grids(dev, H, W, torch.float32)
            nx = (xx + 0.5 - 0.5 * W) / (0.5 * max(W, 1))
            ny = (yy + 0.5 - 0.5 * H) / (0.5 * max(H, 1))
            att = torch.clamp(1.0 - vig * 0.5 * (nx * nx + ny * ny)[None, ..., None], min=0.15)
            r = r * att

        r = r.clamp(0.0, 1.0)
        if bool((gam != 1.0).any().item()):
            r = torch.pow(r.clamp_min(0.0), gam)

        if float(shot.max().item()) > 0.0 or float(read.max().item()) > 0.0:
            g = torch.Generator(device=dev)
            g.manual_seed((base_seed ^ 0x1B873593) & 0x7FFFFFFFFFFFFFFF)
            noise = torch.randn((N, H, W, 3), generator=g, device=dev, dtype=torch.float32)
            luma = (0.2126 * r[..., 0:1] + 0.7152 * r[..., 1:2] + 0.0722 * r[..., 2:3]).clamp_min(0.0)
            std = torch.sqrt(shot * shot * luma + read * read)
            r = (r + std * noise).clamp(0.0, 1.0)

        rgb = r

    # ------------------------------------------------------------------ depth
    if cfg.enable_depth_dr and ctrl.depth_params is not None:
        dp = ctrl.depth_params[:N].float()     # [N,8]
        min_z = dp[:, 0][:, None, None]
        max_z = dp[:, 1][:, None, None]
        sig0 = dp[:, 2][:, None, None]
        sig2 = dp[:, 3][:, None, None]
        edge_thr = dp[:, 4][:, None, None]
        edge_prob = dp[:, 5][:, None, None]
        patch_z = dp[:, 6][:, None, None]
        qstep = dp[:, 7][:, None, None]

        in_range = (d_out >= min_z) & (d_out <= max_z)
        d = torch.where(in_range, d_out, torch.zeros_like(d_out))
        keep = in_range.clone()

        # 1) silhouette edge dropout using original clean depth neighbors
        if float(edge_prob.max().item()) > 0.0:
            dpad = F.pad(d_out[:, None, :, :], (1, 1, 1, 1), mode="replicate")[:, 0]
            jl = (d_out - dpad[:, 1:-1, 0:-2]).abs()
            jr = (d_out - dpad[:, 1:-1, 2:]).abs()
            ju = (d_out - dpad[:, 0:-2, 1:-1]).abs()
            jd = (d_out - dpad[:, 2:, 1:-1]).abs()
            max_jump = torch.maximum(torch.maximum(jl, jr), torch.maximum(ju, jd))
            g = torch.Generator(device=dev)
            g.manual_seed((base_seed ^ 0x2545F491) & 0x7FFFFFFFFFFFFFFF)
            ru = torch.rand((N, H, W), generator=g, device=dev, dtype=torch.float32)
            edge_drop = (edge_prob > 0.0) & (
                max_jump > edge_thr * torch.clamp(d_out, min=0.15)
            ) & (ru < edge_prob)
            d = torch.where(edge_drop, torch.zeros_like(d), d)
            keep = keep & (~edge_drop)

        # 2) 7x7-cell bilinear Gaussian patch dropout
        if bool((patch_z > -50.0).any().item()):
            g = torch.Generator(device=dev)
            g.manual_seed((base_seed ^ 0x94D049BB) & 0x7FFFFFFFFFFFFFFF)
            sy = (H - 1) // 7 + 2
            sx = (W - 1) // 7 + 2
            grid = torch.randn((N, sy, sx), generator=g, device=dev, dtype=torch.float32)
            xx, yy = _grids(dev, H, W, torch.float32)
            gx = xx / 7.0
            gy = yy / 7.0
            ix = torch.floor(gx).to(torch.long)
            iy = torch.floor(gy).to(torch.long)
            fx = gx - ix.float()
            fy = gy - iy.float()
            g00 = grid[:, iy, ix]
            g10 = grid[:, iy, ix + 1]
            g01 = grid[:, iy + 1, ix]
            g11 = grid[:, iy + 1, ix + 1]
            wx0 = 1.0 - fx
            wx1 = fx
            wy0 = 1.0 - fy
            wy1 = fy
            interp = (wx0 * g00 + wx1 * g10) * wy0 + (wx0 * g01 + wx1 * g11) * wy1
            var_x = wx0 * wx0 + wx1 * wx1
            var_y = wy0 * wy0 + wy1 * wy1
            field = interp * torch.rsqrt((var_x * var_y).clamp_min(1e-6))
            patch_drop = (patch_z > -50.0) & (field < patch_z)
            d = torch.where(patch_drop, torch.zeros_like(d), d)
            keep = keep & (~patch_drop)

        # 3) stereo quadratic depth error
        if float(sig0.max().item()) > 0.0 or float(sig2.max().item()) > 0.0:
            g = torch.Generator(device=dev)
            g.manual_seed((base_seed ^ 0xD6E8FEB8) & 0x7FFFFFFFFFFFFFFF)
            nz = torch.randn((N, H, W), generator=g, device=dev, dtype=torch.float32)
            sig = sig0 + sig2 * d * d
            dn = torch.clamp(d + sig * nz, min=0.0)
            out_of_range = (dn < min_z) | (dn > max_z)
            dn = torch.where(out_of_range, torch.zeros_like(dn), dn)
            d = torch.where(keep, dn, d)

        # 4) discrete quantization
        if float(qstep.max().item()) > 0.0:
            qsafe = torch.where(qstep > 0.0, qstep, torch.ones_like(qstep))
            dq = torch.floor(d / qsafe + 0.5) * qstep
            d = torch.where((qstep > 0.0) & keep, dq, d)

        d_out = torch.where(keep, d, torch.zeros_like(d_out))

    obs = torch.cat([rgb.clamp(0.0, 1.0), d_out.unsqueeze(-1)], dim=-1).to(torch.float16)
    return obs.contiguous()
