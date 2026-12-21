// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Shared DaVinci AI Vector Core (dav-c220-vec) Math, Shading, Cubemap & UB Helpers

#pragma once

#include "kernel_operator.h"
#include "splitspace_ascend910b.h"

namespace spatialrt_ascend_dev {

constexpr int MAX_UB_VERTS = 1536;     // 48 KB in UB SRAM
constexpr int MAX_UB_VIS_TRIS = 1536;  // 12 KB in UB SRAM
constexpr int MAX_STRIP_PIXELS = 4096; // 32 KB in UB SRAM

struct AscFloat3 {
    float x, y, z;
};

struct AscFloat4 {
    float x, y, z, w;
};

struct AscSharedTri {
    float x0, y0, z0, r0, g0, b0;
    float x1, y1, z1, r1, g1, b1;
    float x2, y2, z2, r2, g2, b2;
    float inv_area;
    float mat;
};

__aicore__ inline float asc_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

__aicore__ inline float asc_fminf(float a, float b) {
    return (a < b) ? a : b;
}

__aicore__ inline float asc_fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

__aicore__ inline int32_t asc_imin(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

__aicore__ inline int32_t asc_imax(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

__aicore__ inline float u8_to_f32(uint8_t v) {
    return static_cast<float>(static_cast<int32_t>(v));
}

__aicore__ inline uint8_t f32_to_u8(float v) {
    int32_t iv = static_cast<int32_t>(asc_fminf(asc_fmaxf(v, 0.0f), 255.0f));
    return static_cast<uint8_t>(iv);
}

__aicore__ inline float asc_floorf(float x) {
    if (asc_fabsf(x) >= 8388608.0f) {
        return x;
    }
    int32_t i = static_cast<int32_t>(x);
    float fi = static_cast<float>(i);
    return (x < fi) ? (fi - 1.0f) : fi;
}

__aicore__ inline float asc_sqrtf(float x) {
    return sqrt(asc_fmaxf(x, 0.0f));
}

__aicore__ inline float asc_rsqrtf(float x) {
    return 1.0f / sqrt(asc_fmaxf(x, 1e-12f));
}

__aicore__ inline void asc_sincosf(float x, float& s_out, float& c_out) {
    constexpr float INV_PIO2 = 0.63661977236758134308f;
    constexpr float PIO2_HI  = 1.5707962512969970703125f;
    constexpr float PIO2_LO  = 7.54978941586159635335e-8f;

    float kf = asc_floorf(x * INV_PIO2 + 0.5f);
    int32_t k = static_cast<int32_t>(kf);
    float r = (x - kf * PIO2_HI) - kf * PIO2_LO;
    float r2 = r * r;

    float sr = r + r * r2 * (-1.6666667163e-1f + r2 * (8.3333337680e-3f + r2 * (-1.9841270114e-4f + r2 * 2.7557314297e-6f)));
    float cr = 1.0f + r2 * (-0.5f + r2 * (4.1666667908e-2f + r2 * (-1.3888889225e-3f + r2 * 2.4801587642e-5f)));

    int32_t q = k & 3;
    if (q == 0) {
        s_out = sr;  c_out = cr;
    } else if (q == 1) {
        s_out = cr;  c_out = -sr;
    } else if (q == 2) {
        s_out = -sr; c_out = -cr;
    } else {
        s_out = -cr; c_out = sr;
    }
}

__aicore__ inline float asc_sinf(float x) {
    float s, c;
    asc_sincosf(x, s, c);
    return s;
}

__aicore__ inline float asc_tanf(float x) {
    float s, c;
    asc_sincosf(x, s, c);
    float denom = (asc_fabsf(c) < 1e-7f) ? ((c >= 0.0f) ? 1e-7f : -1e-7f) : c;
    return s / denom;
}

__aicore__ inline float asc_expf(float x) {
    x = asc_fminf(asc_fmaxf(x, -87.3f), 88.7f);
    constexpr float INV_LN2 = 1.4426950408889634074f;
    constexpr float LN2_HI  = 0.693145751953125f;
    constexpr float LN2_LO  = 1.428606765330187045e-6f;

    float kf = asc_floorf(x * INV_LN2 + 0.5f);
    int32_t k = static_cast<int32_t>(kf);
    float r = (x - kf * LN2_HI) - kf * LN2_LO;

    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (1.6666666667e-1f + r * (4.1666666667e-2f + r * (8.3333333333e-3f + r * 1.3888888889e-3f)))));
    union {
        uint32_t u;
        float f;
    } scale;
    scale.u = static_cast<uint32_t>((k + 127) << 23);
    return poly * scale.f;
}

__aicore__ inline float asc_lnf(float x) {
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = asc_fmaxf(x, 1e-37f);
    int32_t exp2 = static_cast<int32_t>((bits.u >> 23) & 0xFF) - 127;
    bits.u = (bits.u & 0x007FFFFFu) | 0x3F800000u;
    float m = bits.f;
    if (m > 1.41421356f) {
        m *= 0.5f;
        exp2 += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f + t2 * (0.3333333333f + t2 * (0.2f + t2 * (0.1428571429f + t2 * 0.1111111111f))));
    return static_cast<float>(exp2) * 0.6931471805599453f + ln_m;
}

__aicore__ inline float asc_powf(float x, float y) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    return asc_expf(y * asc_lnf(x));
}

__aicore__ inline void store_pv(
    __ubuf__ float* ub_pv_f,
    __gm__ float* gm_pv_f,
    bool use_ub,
    int32_t idx,
    const SpatialRTAscendProjVert& pv
) {
    const size_t base = size_t(idx) * 8;
    if (use_ub) {
        ub_pv_f[base + 0] = pv.sx;
        ub_pv_f[base + 1] = pv.sy;
        ub_pv_f[base + 2] = pv.inv_z;
        ub_pv_f[base + 3] = pv.z_cm;
        ub_pv_f[base + 4] = pv.r;
        ub_pv_f[base + 5] = pv.g;
        ub_pv_f[base + 6] = pv.b;
        ub_pv_f[base + 7] = pv.pad;
    } else {
        gm_pv_f[base + 0] = pv.sx;
        gm_pv_f[base + 1] = pv.sy;
        gm_pv_f[base + 2] = pv.inv_z;
        gm_pv_f[base + 3] = pv.z_cm;
        gm_pv_f[base + 4] = pv.r;
        gm_pv_f[base + 5] = pv.g;
        gm_pv_f[base + 6] = pv.b;
        gm_pv_f[base + 7] = pv.pad;
    }
}

__aicore__ inline SpatialRTAscendProjVert load_pv(
    __ubuf__ const float* ub_pv_f,
    __gm__ const float* gm_pv_f,
    bool use_ub,
    int32_t idx
) {
    const size_t base = size_t(idx) * 8;
    SpatialRTAscendProjVert pv;
    if (use_ub) {
        pv.sx = ub_pv_f[base + 0];
        pv.sy = ub_pv_f[base + 1];
        pv.inv_z = ub_pv_f[base + 2];
        pv.z_cm = ub_pv_f[base + 3];
        pv.r = ub_pv_f[base + 4];
        pv.g = ub_pv_f[base + 5];
        pv.b = ub_pv_f[base + 6];
        pv.pad = ub_pv_f[base + 7];
    } else {
        pv.sx = gm_pv_f[base + 0];
        pv.sy = gm_pv_f[base + 1];
        pv.inv_z = gm_pv_f[base + 2];
        pv.z_cm = gm_pv_f[base + 3];
        pv.r = gm_pv_f[base + 4];
        pv.g = gm_pv_f[base + 5];
        pv.b = gm_pv_f[base + 6];
        pv.pad = gm_pv_f[base + 7];
    }
    return pv;
}

__aicore__ inline void store_tri_ub(__ubuf__ float* ub_tri_f, int32_t idx, const AscSharedTri& t) {
    const size_t b = size_t(idx) * 20;
    ub_tri_f[b + 0] = t.x0; ub_tri_f[b + 1] = t.y0; ub_tri_f[b + 2] = t.z0;
    ub_tri_f[b + 3] = t.r0; ub_tri_f[b + 4] = t.g0; ub_tri_f[b + 5] = t.b0;
    ub_tri_f[b + 6] = t.x1; ub_tri_f[b + 7] = t.y1; ub_tri_f[b + 8] = t.z1;
    ub_tri_f[b + 9] = t.r1; ub_tri_f[b + 10] = t.g1; ub_tri_f[b + 11] = t.b1;
    ub_tri_f[b + 12] = t.x2; ub_tri_f[b + 13] = t.y2; ub_tri_f[b + 14] = t.z2;
    ub_tri_f[b + 15] = t.r2; ub_tri_f[b + 16] = t.g2; ub_tri_f[b + 17] = t.b2;
    ub_tri_f[b + 18] = t.inv_area;
    ub_tri_f[b + 19] = t.mat;
}

__aicore__ inline AscSharedTri load_tri_ub(__ubuf__ const float* ub_tri_f, int32_t idx) {
    const size_t b = size_t(idx) * 20;
    AscSharedTri t;
    t.x0 = ub_tri_f[b + 0]; t.y0 = ub_tri_f[b + 1]; t.z0 = ub_tri_f[b + 2];
    t.r0 = ub_tri_f[b + 3]; t.g0 = ub_tri_f[b + 4]; t.b0 = ub_tri_f[b + 5];
    t.x1 = ub_tri_f[b + 6]; t.y1 = ub_tri_f[b + 7]; t.z1 = ub_tri_f[b + 8];
    t.r1 = ub_tri_f[b + 9]; t.g1 = ub_tri_f[b + 10]; t.b1 = ub_tri_f[b + 11];
    t.x2 = ub_tri_f[b + 12]; t.y2 = ub_tri_f[b + 13]; t.z2 = ub_tri_f[b + 14];
    t.r2 = ub_tri_f[b + 15]; t.g2 = ub_tri_f[b + 16]; t.b2 = ub_tri_f[b + 17];
    t.inv_area = ub_tri_f[b + 18];
    t.mat = ub_tri_f[b + 19];
    return t;
}

__aicore__ inline AscFloat3 f3_add(AscFloat3 a, AscFloat3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__aicore__ inline AscFloat3 f3_sub(AscFloat3 a, AscFloat3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__aicore__ inline AscFloat3 f3_mul(AscFloat3 a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}
__aicore__ inline float f3_dot(AscFloat3 a, AscFloat3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__aicore__ inline AscFloat3 f3_cross(AscFloat3 a, AscFloat3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
__aicore__ inline AscFloat3 f3_norm(AscFloat3 v) {
    return f3_mul(v, asc_rsqrtf(f3_dot(v, v)));
}

__aicore__ inline AscFloat3 spatialrt_quat_rotate(AscFloat4 q, AscFloat3 v) {
    AscFloat3 qv = {q.x, q.y, q.z};
    AscFloat3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.w), f3_cross(qv, tt)));
}

__aicore__ inline float aces_tonemap_srgb(float x, float exp_scale) {
    x = asc_fmaxf(x * exp_scale, 0.0f);
    float num = x * (2.51f * x + 0.03f);
    float den = x * (2.43f * x + 0.59f) + 0.14f;
    float lin = asc_fminf(asc_fmaxf(num / den, 0.0f), 1.0f);
    return asc_powf(lin, 1.0f / 2.2f);
}

__aicore__ inline float hash2d_oak(float x, float y) {
    float h = asc_sinf(x * 127.1f + y * 311.7f) * 43758.5453f;
    return h - asc_floorf(h);
}

__aicore__ inline float vnoise2d_oak(float x, float y) {
    float ix = asc_floorf(x), iy = asc_floorf(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash2d_oak(ix, iy);
    float b = hash2d_oak(ix + 1.0f, iy);
    float c = hash2d_oak(ix, iy + 1.0f);
    float d = hash2d_oak(ix + 1.0f, iy + 1.0f);
    return (a * (1.0f - ux) + b * ux) * (1.0f - uy) + (c * (1.0f - ux) + d * ux) * uy;
}

__aicore__ inline AscFloat3 eval_natural_oak_wood_srgb(float wx_cm, float wy_cm, float shade_mul) {
    float u = wx_cm + 30.0f;
    float v = wy_cm + 140.0f;
    float plank_w = 24.0f;
    float pid = asc_floorf(v / plank_w);
    float v_loc = v - pid * plank_w - 0.5f * plank_w;

    float p_seed = hash2d_oak(pid * 3.7f, 1.9f);
    float u_off = u + p_seed * 95.0f;
    float n1 = vnoise2d_oak(u_off * 0.048f, v * 0.20f);
    float n2 = vnoise2d_oak(u_off * 0.16f, v * 0.65f);
    float n3 = vnoise2d_oak(u_off * 0.72f, v * 5.20f);
    float n4 = vnoise2d_oak(u_off * 2.10f, v * 16.5f);
    float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;

    float cx_arch = (p_seed - 0.5f) * 9.5f;
    float rad = asc_sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
    float ring_wave = 0.5f + 0.5f * asc_sinf(rad * 3.45f);
    float ring = asc_powf(asc_fminf(asc_fmaxf(ring_wave, 0.0f), 1.0f), 0.60f);
    float fine_fibers = 0.5f + 0.5f * asc_sinf(v * 10.5f + warp * 3.4f + n3 * 2.1f);
    float micro_pores = (n4 < 0.24f) ? (0.72f + 1.15f * n4) : 1.0f;
    float grain_t = asc_fminf(asc_fmaxf(0.68f * ring + 0.20f * fine_fibers + 0.12f * n2, 0.0f), 1.0f);

    float plank_tint = (0.985f + 0.03f * p_seed) * (0.94f + 0.06f * micro_pores);
    float r = (0.66f + (0.86f - 0.66f) * grain_t) * plank_tint * shade_mul;
    float g = (0.49f + (0.72f - 0.49f) * grain_t) * plank_tint * shade_mul;
    float b = (0.30f + (0.52f - 0.30f) * grain_t) * plank_tint * shade_mul;
    return {
        asc_fminf(asc_fmaxf(r, 0.0f), 1.0f),
        asc_fminf(asc_fmaxf(g, 0.0f), 1.0f),
        asc_fminf(asc_fmaxf(b, 0.0f), 1.0f)
    };
}

__aicore__ inline float asc_linear_to_srgb(float x) {
    x = asc_fminf(asc_fmaxf(x, 0.0f), 1.0f);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * asc_powf(x, 1.0f / 2.4f) - 0.055f);
}

// Visual-DR per-link material modifier shared by the scalar (L>32) and SIMD vertex paths.
// mw >= 0: override albedo/roughness; mw < 0: multiplicative tint + roughness delta.
__aicore__ inline void apply_link_material_dr(
    float mw,
    __gm__ const float* lm,
    float& base_r,
    float& base_g,
    float& base_b,
    float& rough
) {
    if (mw >= 0.0f) {
        base_r = asc_fminf(asc_fmaxf(lm[0], 0.0f), 1.0f);
        base_g = asc_fminf(asc_fmaxf(lm[1], 0.0f), 1.0f);
        base_b = asc_fminf(asc_fmaxf(lm[2], 0.0f), 1.0f);
        if (rough >= 0.0f) {
            rough = asc_fminf(asc_fmaxf(mw, 0.03f), 0.98f);
        } else {
            base_r = asc_linear_to_srgb(base_r);
            base_g = asc_linear_to_srgb(base_g);
            base_b = asc_linear_to_srgb(base_b);
        }
    } else {
        base_r = asc_fminf(asc_fmaxf(base_r * lm[0], 0.0f), 1.0f);
        base_g = asc_fminf(asc_fmaxf(base_g * lm[1], 0.0f), 1.0f);
        base_b = asc_fminf(asc_fmaxf(base_b * lm[2], 0.0f), 1.0f);
        if (rough >= 0.0f) {
            rough = asc_fminf(asc_fmaxf(rough + (-mw - 1.0f), 0.03f), 0.98f);
        }
    }
}

// Truncating remainder for finite inputs (C fmod semantics for y != 0; callers use y > 0).
__aicore__ inline float asc_fmodf(float x, float y) {
    if (y == 0.0f) return 0.0f;
    float ay = asc_fabsf(y);
    float r = asc_fabsf(x) - ay * asc_floorf(asc_fabsf(x) / ay);
    return (x < 0.0f) ? -r : r;
}

__aicore__ inline AscFloat3 eval_dr_tabletop_srgb(float wx_cm, float wy_cm, float shade_mul, __gm__ const float* tbl_dr) {
    int32_t style = static_cast<int32_t>(tbl_dr[0] + 0.5f);
    float off_u = tbl_dr[1];
    float off_v = tbl_dr[2];
    float sc = asc_fmaxf(tbl_dr[3], 0.20f);
    AscFloat3 c_base = {tbl_dr[4], tbl_dr[5], tbl_dr[6]};
    float contrast = asc_fminf(asc_fmaxf(tbl_dr[7], 0.05f), 1.6f);

    float theta = (hash2d_oak(off_u * 0.037f, off_v * 0.053f) - 0.5f) * 3.14159265f;
    float st, ct;
    asc_sincosf(theta, st, ct);
    float ru = (wx_cm * ct - wy_cm * st) * sc + off_u;
    float rv = (wx_cm * st + wy_cm * ct) * sc + off_v;

    AscFloat3 rgb = c_base;
    if (style == 0) {
        float plank_w = 22.0f;
        float pid = asc_floorf(rv / plank_w);
        float v_loc = rv - pid * plank_w - 0.5f * plank_w;
        float p_seed = hash2d_oak(pid * 3.7f + off_u * 0.01f, 1.9f);
        float u_off = ru + p_seed * 95.0f;
        float n1 = vnoise2d_oak(u_off * 0.048f, rv * 0.20f);
        float n2 = vnoise2d_oak(u_off * 0.16f, rv * 0.65f);
        float n3 = vnoise2d_oak(u_off * 0.72f, rv * 5.20f);
        float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;
        float cx_arch = (p_seed - 0.5f) * 9.5f;
        float rad = asc_sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
        float ring = asc_powf(asc_fminf(asc_fmaxf(0.5f + 0.5f * asc_sinf(rad * 3.45f), 0.0f), 1.0f), 0.60f);
        float fibers = 0.5f + 0.5f * asc_sinf(rv * 10.5f + warp * 3.4f + n3 * 2.1f);
        float grain_t = asc_fminf(asc_fmaxf(0.68f * ring + 0.20f * fibers + 0.12f * n2, 0.0f), 1.0f);
        float plank_tint = 0.96f + 0.07f * p_seed;
        float lo = asc_fmaxf(0.15f, 1.0f - 0.26f * contrast);
        float hi = 1.0f + 0.22f * contrast;
        float m = (lo + (hi - lo) * grain_t) * plank_tint;
        rgb = {c_base.x * m, c_base.y * m, c_base.z * m};
    } else if (style == 1) {
        float micro = vnoise2d_oak(ru * 1.65f, rv * 1.65f);
        float macro = vnoise2d_oak(ru * 0.055f, rv * 0.055f);
        float m = 1.0f + contrast * (0.09f * (micro - 0.5f) + 0.14f * (macro - 0.5f));
        rgb = {c_base.x * m, c_base.y * m, c_base.z * m};
    } else if (style == 2) {
        float cell_cm = 11.0f;
        float gx = ru / cell_cm;
        float gy = rv / cell_cm;
        float fx = gx - asc_floorf(gx);
        float fy = gy - asc_floorf(gy);
        float ax = asc_fminf(fx, 1.0f - fx);
        float ay = asc_fminf(fy, 1.0f - fy);
        float edge = asc_fminf(asc_fmaxf(asc_fminf(ax, ay) * 18.0f, 0.0f), 1.0f);
        float parity = asc_fmodf(asc_fabsf(asc_floorf(gx) + asc_floorf(gy)), 2.0f);
        float pat = 0.5f + (parity - 0.5f) * edge;
        float grain = 0.97f + 0.06f * vnoise2d_oak(ru * 1.1f, rv * 1.1f);
        float lo = asc_fmaxf(0.10f, 1.0f - 0.45f * contrast);
        float hi = 1.0f + 0.30f * contrast;
        float m = (lo + (hi - lo) * pat) * grain;
        rgb = {c_base.x * m, c_base.y * m, c_base.z * m};
    } else {
        float n1 = vnoise2d_oak(ru * 0.22f, rv * 0.22f);
        float n2 = vnoise2d_oak(ru * 0.85f, rv * 0.85f);
        float n3 = vnoise2d_oak(ru * 2.90f, rv * 2.90f);
        float fbm = 0.50f * n1 + 0.32f * n2 + 0.18f * n3;
        float chip_hi = (n3 > 0.78f) ? 0.22f : 0.0f;
        float chip_lo = (n2 < 0.20f && n3 < 0.35f) ? -0.20f : 0.0f;
        float m = 1.0f + contrast * ((fbm - 0.5f) * 0.45f + chip_hi + chip_lo);
        rgb = {c_base.x * m, c_base.y * m, c_base.z * m};
    }

    return {
        asc_fminf(asc_fmaxf(rgb.x * shade_mul, 0.0f), 1.0f),
        asc_fminf(asc_fmaxf(rgb.y * shade_mul, 0.0f), 1.0f),
        asc_fminf(asc_fmaxf(rgb.z * shade_mul, 0.0f), 1.0f)
    };
}

__aicore__ inline SpatialRTAscendCam build_camera_inline(
    __gm__ const float* cam_deg,
    __gm__ const int32_t* bg_indices,
    int32_t cam_i,
    int32_t W,
    int32_t H,
    float fov_deg,
    int32_t cams_per_world,
    __gm__ const float* cam_intrinsics
) {
    __gm__ const float* c = cam_deg + size_t(cam_i) * 6;
    constexpr float deg2rad = 3.14159265358979323846f / 180.0f;
    float sp, cp, sy, cy, sr, cr;
    asc_sincosf(c[3] * deg2rad, sp, cp);
    asc_sincosf(c[4] * deg2rad, sy, cy);
    asc_sincosf(c[5] * deg2rad, sr, cr);

    SpatialRTAscendCam oc;
    oc.eye[0] = c[0];
    oc.eye[1] = c[1];
    oc.eye[2] = c[2];
    oc.pad0 = 0.0f;

    oc.fwd[0] = cp * cy;
    oc.fwd[1] = cp * sy;
    oc.fwd[2] = sp;
    oc.pad1 = 0.0f;

    oc.right[0] = sr * sp * cy - cr * sy;
    oc.right[1] = sr * sp * sy + cr * cy;
    oc.right[2] = -sr * cp;
    oc.pad2 = 0.0f;

    oc.up[0] = -(cr * sp * cy + sr * sy);
    oc.up[1] = cy * sr - cr * sp * sy;
    oc.up[2] = cr * cp;

    oc.focal = 0.5f * static_cast<float>(W) / asc_tanf(0.5f * fov_deg * deg2rad);
    oc.bg_idx = bg_indices ? bg_indices[cam_i] : 0;
    oc.world_idx = (cams_per_world > 1) ? (cam_i / cams_per_world) : cam_i;
    oc.cx = 0.5f * static_cast<float>(W);
    oc.cy = 0.5f * static_cast<float>(H);
    if (cam_intrinsics != nullptr) {
        __gm__ const float* it = cam_intrinsics + size_t(cam_i) * 3u;
        oc.focal = it[0];
        oc.cx = it[1];
        oc.cy = it[2];
    }
    return oc;
}

__aicore__ inline SpatialRTAscendProjVert project_and_shade_one_vert(
    int32_t vid,
    __gm__ const float* v_pos,
    __gm__ const float* v_nrm,
    __gm__ const float* v_col,
    __gm__ const int32_t* v_link,
    __gm__ const float* poses,
    __gm__ const float* link_mat_dr,
    __gm__ const float* world_light_dr,
    const SpatialRTAscendCam& cam,
    int32_t L,
    int32_t W,
    int32_t H,
    float exp_scale
) {
    int32_t world_i = cam.world_idx;
    int32_t lid = v_link[vid];
    __gm__ const float* tf = poses + (size_t(world_i) * size_t(L) + size_t(lid)) * 7;
    AscFloat3 p_link = {tf[0], tf[1], tf[2]};
    AscFloat4 q_link = {tf[3], tf[4], tf[5], tf[6]};

    AscFloat3 lp = {v_pos[vid * 3 + 0], v_pos[vid * 3 + 1], v_pos[vid * 3 + 2]};
    AscFloat3 ln = {v_nrm[vid * 3 + 0], v_nrm[vid * 3 + 1], v_nrm[vid * 3 + 2]};

    AscFloat3 wp = f3_add(p_link, spatialrt_quat_rotate(q_link, lp));
    AscFloat3 wn = f3_norm(spatialrt_quat_rotate(q_link, ln));

    AscFloat3 eye = {cam.eye[0], cam.eye[1], cam.eye[2]};
    AscFloat3 fwd = {cam.fwd[0], cam.fwd[1], cam.fwd[2]};
    AscFloat3 right = {cam.right[0], cam.right[1], cam.right[2]};
    AscFloat3 up = {cam.up[0], cam.up[1], cam.up[2]};

    AscFloat3 rel = f3_sub(wp, eye);
    float z_cm = f3_dot(rel, fwd);

    SpatialRTAscendProjVert pv;
    pv.z_cm = z_cm;
    if (z_cm > 1.2f) {
        float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = cam.cx + cam.focal * f3_dot(rel, right) * inv_z;
        pv.sy = cam.cy - cam.focal * f3_dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = -1e5f;
        pv.sy = -1e5f;
    }

    AscFloat3 v_dir = f3_norm(f3_mul(rel, -1.0f));
    if (f3_dot(wn, v_dir) < 0.0f) {
        wn = f3_mul(wn, -1.0f);
    }

    AscFloat3 base_c = {v_col[vid * 4 + 0], v_col[vid * 4 + 1], v_col[vid * 4 + 2]};
    float rough = v_col[vid * 4 + 3];

    if (rough < -1.5f) {
        pv.r = base_c.x;
        pv.g = base_c.y;
        pv.b = base_c.z;
        pv.pad = -2.0f;
        return pv;
    }
    if (link_mat_dr != nullptr) {
        __gm__ const float* lm = link_mat_dr + (size_t(world_i) * size_t(L) + size_t(lid)) * 4u;
        apply_link_material_dr(lm[3], lm, base_c.x, base_c.y, base_c.z, rough);
    }

    if (rough < 0.0f) {
        pv.r = asc_fminf(asc_fmaxf(base_c.x, 0.0f), 1.0f);
        pv.g = asc_fminf(asc_fmaxf(base_c.y, 0.0f), 1.0f);
        pv.b = asc_fminf(asc_fmaxf(base_c.z, 0.0f), 1.0f);
        pv.pad = 0.0f;
        return pv;
    }

    AscFloat3 l_sun = f3_norm({-0.48f, -0.36f, 0.80f});
    float exp_eff = exp_scale;
    if (world_light_dr != nullptr) {
        __gm__ const float* wl = world_light_dr + size_t(world_i) * 4u;
        l_sun = f3_norm({wl[0], wl[1], wl[2]});
        exp_eff = exp_scale * wl[3];
    }
    AscFloat3 l_fill = f3_norm({0.42f, 0.55f, 0.72f});

    float ndl1 = asc_fmaxf(f3_dot(wn, l_sun), 0.0f);
    float ndl2 = asc_fmaxf(f3_dot(wn, l_fill), 0.0f);
    float hemi = 0.5f * wn.z + 0.5f;

    AscFloat3 amb = {
        0.30f + 0.16f * hemi + 0.08f * (1.0f - hemi),
        0.31f + 0.16f * hemi + 0.06f * (1.0f - hemi),
        0.33f + 0.17f * hemi + 0.03f * (1.0f - hemi)
    };
    float diff1 = 0.68f * ndl1;
    float diff2 = 0.28f * ndl2;

    AscFloat3 h1 = f3_norm(f3_add(l_sun, v_dir));
    float spec_pow = asc_fmaxf(8.0f, 96.0f * (1.0f - rough));
    float spec = (0.06f + 0.12f * (1.0f - rough)) * asc_powf(asc_fmaxf(f3_dot(wn, h1), 0.0f), spec_pow);

    float lin_r = base_c.x * (amb.x + diff1 * 1.04f + diff2 * 0.94f) + spec;
    float lin_g = base_c.y * (amb.y + diff1 * 1.00f + diff2 * 0.97f) + spec;
    float lin_b = base_c.z * (amb.z + diff1 * 0.94f + diff2 * 1.04f) + spec;

    pv.r = aces_tonemap_srgb(lin_r, exp_eff);
    pv.g = aces_tonemap_srgb(lin_g, exp_eff);
    pv.b = aces_tonemap_srgb(lin_b, exp_eff);
    pv.pad = 0.0f;
    return pv;
}

__aicore__ inline AscSharedTri make_shared_tri(
    const SpatialRTAscendProjVert& a_in,
    const SpatialRTAscendProjVert& b_in,
    const SpatialRTAscendProjVert& c_in
) {
    SpatialRTAscendProjVert a = a_in;
    SpatialRTAscendProjVert b = b_in;
    SpatialRTAscendProjVert c = c_in;
    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
    if (area < 0.0f) {
        SpatialRTAscendProjVert tmp = b; b = c; c = tmp;
        area = -area;
    }
    AscSharedTri st;
    st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
    st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
    st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
    st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
    st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
    return st;
}

__aicore__ inline void apply_oak_material_if_needed(
    int32_t px,
    int32_t py,
    int32_t W,
    int32_t H,
    int32_t L,
    int32_t world_i,
    const SpatialRTAscendCam& cam,
    __gm__ const float* poses,
    __gm__ const float* world_table_dr,
    float best_z,
    float best_mat,
    float& best_r,
    float& best_g,
    float& best_b
) {
    if (best_mat < -1.5f && best_z < 1e7f) {
        float rx_o = (static_cast<float>(px) + 0.5f - cam.cx) / cam.focal;
        float ry_o = (cam.cy - (static_cast<float>(py) + 0.5f)) / cam.focal;
        AscFloat3 hit_w = {
            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
        };
        float ao = 1.0f;
        if (L >= 2) {
            __gm__ const float* env_tf = poses + size_t(world_i) * size_t(L) * 7;
            int32_t l_max = (L > 2) ? (L - 1) : L;
            for (int32_t lid = 1; lid < l_max; ++lid) {
                __gm__ const float* ctf = env_tf + size_t(lid) * 7;
                float dz_above = ctf[2] - hit_w.z;
                if (dz_above > 0.35f && dz_above < 16.0f) {
                    float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                    float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                    float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                    if (d2_o < 3.0f) {
                        float h_w = asc_expf(-dz_above * 0.13f);
                        ao *= (1.0f - 0.17f * h_w * asc_expf(-d2_o));
                    }
                }
            }
            ao = asc_fmaxf(ao, 0.68f);
        }
        float vign = 1.03f - 0.0005f * asc_sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
        vign = asc_fminf(asc_fmaxf(vign, 0.88f), 1.04f);
        AscFloat3 oak_c = (world_table_dr != nullptr)
            ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8u)
            : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
        best_r = oak_c.x;
        best_g = oak_c.y;
        best_b = oak_c.z;
    }
}

__aicore__ inline void prefilter_cam_triangles_ub(
    int32_t T,
    int32_t W,
    int32_t H,
    int32_t tiles_x,
    int32_t tiles_y,
    __gm__ const int32_t* tris,
    __ubuf__ const float* ub_pv_f,
    __gm__ const float* gm_pv_f,
    bool use_ub_pv,
    __ubuf__ int32_t* ub_vis_tid,
    __ubuf__ uint32_t* ub_vis_bbox,
    int32_t& out_vis_cnt
) {
    int32_t cnt = 0;
    const float fW = static_cast<float>(W);
    const float fH = static_cast<float>(H);
    for (int32_t tid = 0; tid < T; ++tid) {
        int32_t i0 = tris[tid * 3 + 0];
        int32_t i1 = tris[tid * 3 + 1];
        int32_t i2 = tris[tid * 3 + 2];
        SpatialRTAscendProjVert v0 = load_pv(ub_pv_f, gm_pv_f, use_ub_pv, i0);
        SpatialRTAscendProjVert v1 = load_pv(ub_pv_f, gm_pv_f, use_ub_pv, i1);
        SpatialRTAscendProjVert v2 = load_pv(ub_pv_f, gm_pv_f, use_ub_pv, i2);
        if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) continue;

        float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
        if (asc_fabsf(area) < 1e-4f) continue;

        float min_x = asc_fminf(v0.sx, asc_fminf(v1.sx, v2.sx));
        float max_x = asc_fmaxf(v0.sx, asc_fmaxf(v1.sx, v2.sx));
        float min_y = asc_fminf(v0.sy, asc_fminf(v1.sy, v2.sy));
        float max_y = asc_fmaxf(v0.sy, asc_fmaxf(v1.sy, v2.sy));
        if (max_x < 0.0f || min_x >= fW || max_y < 0.0f || min_y >= fH) continue;

        uint32_t tx0 = static_cast<uint32_t>(asc_imax(0, static_cast<int32_t>(asc_floorf(min_x)) / SPATIALRT_ASCEND_TILE_SZ));
        uint32_t tx1 = static_cast<uint32_t>(asc_imin(tiles_x - 1, static_cast<int32_t>(asc_floorf(max_x)) / SPATIALRT_ASCEND_TILE_SZ));
        uint32_t ty0 = static_cast<uint32_t>(asc_imax(0, static_cast<int32_t>(asc_floorf(min_y)) / SPATIALRT_ASCEND_TILE_SZ));
        uint32_t ty1 = static_cast<uint32_t>(asc_imin(tiles_y - 1, static_cast<int32_t>(asc_floorf(max_y)) / SPATIALRT_ASCEND_TILE_SZ));

        if (cnt < MAX_UB_VIS_TRIS) {
            ub_vis_tid[cnt] = tid;
            ub_vis_bbox[cnt] = (tx0 & 0xFFu) | ((tx1 & 0xFFu) << 8) | ((ty0 & 0xFFu) << 16) | ((ty1 & 0xFFu) << 24);
            ++cnt;
        }
    }
    out_vis_cnt = cnt;
}

}  // namespace spatialrt_ascend_dev
