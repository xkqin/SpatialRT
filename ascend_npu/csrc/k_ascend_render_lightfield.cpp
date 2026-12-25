// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Mode B Ascend C Kernel (v3.0 Extreme-Throughput Engine — Co-Architected with Gemini 4 Carbon):
//  - Persistent UB-Bound CMPMASK Single-Issue 256-Lane Compare/Select (`vcmpv_*` + `vsel` Mode 2)
//  - Dual-Slot 128 KB LRU FP32 Depth Cubemap Cache + Exact 6-Bit `vor` Active Face Mask (<184 KB strict UB budget!)
//  - 1-Gather `d_init1` Pre-Seed + Primary-First (`k=0 -> k=1 -> k=2`) Converged Surface Transfer ($t_0^*$):
//    100% CUDA foreground-silhouette parity (`min(d_init0, d_init1)`) + 2+1 step co-visibility short-circuit!
//  - UB-Pinned Probe Table + Top-8 Distance Pre-Filter + Zero-Stack UB-Staged `PIPE_V` SIMD Vertex PBR/ACES Shader

#include "splitspace_ascend910b_vec_v2.h"
#include "uhd_exact_simd.h"

namespace {
using namespace spatialrt_ascend_dev;
using namespace spatialrt_ascend_v2;
using namespace spatialrt_ascend_uhd;

constexpr int32_t V2_MAX_UB_VERTS    = 296;  //  9,472 B in UB (fits 294-vert 12-link robot + table & 52-vert arena)
constexpr int32_t V2_MAX_UB_VIS_TRIS = 528;  //  3,168 B in UB (`uint16_t tid` + `uint32_t bbox`: fits all 524 tris!)
constexpr int32_t V2_MAX_UB_PROBES   = 42;   //    504 B in UB (fits P=42 UE5 capsule & P=16 arena in zero-DMA UB SRAM)

__aicore__ inline int32_t dir_to_face_fast(AscFloat3 d) {
    float ax = asc_fabsf(d.x), ay = asc_fabsf(d.y), az = asc_fabsf(d.z);
    if (ax >= ay && ax >= az) return (d.x >= 0.0f) ? 0 : 1;
    if (ay >= ax && ay >= az) return (d.y >= 0.0f) ? 2 : 3;
    return (d.z >= 0.0f) ? 4 : 5;
}

__aicore__ inline void dir_to_cubemap_uv_scalar(AscFloat3 d, int32_t S, int32_t& face, float& fx, float& fy) {
    float ax = asc_fabsf(d.x), ay = asc_fabsf(d.y), az = asc_fabsf(d.z);
    float rx, ry;
    if (ax >= ay && ax >= az) {
        float inv = 1.0f / asc_fmaxf(ax, 1e-6f);
        if (d.x >= 0.0f) { face = 0; rx =  d.y * inv; ry = d.z * inv; }
        else             { face = 1; rx = -d.y * inv; ry = d.z * inv; }
    } else if (ay >= ax && ay >= az) {
        float inv = 1.0f / asc_fmaxf(ay, 1e-6f);
        if (d.y >= 0.0f) { face = 2; rx = -d.x * inv; ry = d.z * inv; }
        else             { face = 3; rx =  d.x * inv; ry = d.z * inv; }
    } else {
        float inv = 1.0f / asc_fmaxf(az, 1e-6f);
        if (d.z >= 0.0f) { face = 4; rx =  d.y * inv; ry = -d.x * inv; }
        else             { face = 5; rx =  d.y * inv; ry =  d.x * inv; }
    }
    float hs = 0.5f * static_cast<float>(S);
    fx = asc_fminf(asc_fmaxf(hs * (1.0f + rx) - 0.5f, 0.0f), static_cast<float>(S - 1) - 1e-4f);
    fy = asc_fminf(asc_fmaxf(hs * (1.0f - ry) - 0.5f, 0.0f), static_cast<float>(S - 1) - 1e-4f);
}

__aicore__ inline float sample_probe_depth_nn_scalar(
    __gm__ const float* probes_rad_cm, int32_t p_idx, int32_t S, AscFloat3 dir
) {
    int32_t face; float fx, fy;
    dir_to_cubemap_uv_scalar(dir, S, face, fx, fy);
    int32_t ix = asc_imin(asc_imax(static_cast<int32_t>(fx + 0.5f), 0), S - 1);
    int32_t iy = asc_imin(asc_imax(static_cast<int32_t>(fy + 0.5f), 0), S - 1);
    size_t idx = ((size_t(p_idx) * 6 + size_t(face)) * size_t(S) + size_t(iy)) * size_t(S) + size_t(ix);
    return probes_rad_cm[idx];
}

__aicore__ inline float sample_probe_depth_bilin_uhd(
    __gm__ const float* probes_rad_cm, int32_t p_idx, int32_t S, AscFloat3 dir
) {
    int32_t face; float fx, fy;
    dir_to_cubemap_uv_scalar(dir, S, face, fx, fy);
    int32_t x0 = static_cast<int32_t>(fx), y0 = static_cast<int32_t>(fy);
    int32_t x1 = asc_imin(x0 + 1, S - 1), y1 = asc_imin(y0 + 1, S - 1);
    float wx = fx - static_cast<float>(x0), wy = fy - static_cast<float>(y0);
    size_t base = (size_t(p_idx) * 6 + size_t(face)) * size_t(S) * size_t(S);
    float d00 = probes_rad_cm[base + size_t(y0) * size_t(S) + size_t(x0)];
    float d10 = probes_rad_cm[base + size_t(y0) * size_t(S) + size_t(x1)];
    float d01 = probes_rad_cm[base + size_t(y1) * size_t(S) + size_t(x0)];
    float d11 = probes_rad_cm[base + size_t(y1) * size_t(S) + size_t(x1)];
    float d_min = asc_fminf(asc_fminf(d00, d10), asc_fminf(d01, d11));
    float d_max = asc_fmaxf(asc_fmaxf(d00, d10), asc_fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int32_t ix = asc_imin(asc_imax(static_cast<int32_t>(fx + 0.5f), 0), S - 1);
        int32_t iy = asc_imin(asc_imax(static_cast<int32_t>(fy + 0.5f), 0), S - 1);
        return probes_rad_cm[base + size_t(iy) * size_t(S) + size_t(ix)];
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 + (1.0f - wx) * wy * d01 + wx * wy * d11;
}

__aicore__ inline AscFloat3 sample_probe_rgb_bilin_uhd(
    __gm__ const uint8_t* probes_rgb, int32_t p_idx, int32_t S, AscFloat3 dir
) {
    int32_t face; float fx, fy;
    dir_to_cubemap_uv_scalar(dir, S, face, fx, fy);
    int32_t x0 = static_cast<int32_t>(fx), y0 = static_cast<int32_t>(fy);
    int32_t x1 = asc_imin(x0 + 1, S - 1), y1 = asc_imin(y0 + 1, S - 1);
    float wx = fx - static_cast<float>(x0), wy = fy - static_cast<float>(y0);
    size_t base = (size_t(p_idx) * 6 + size_t(face)) * size_t(S) * size_t(S);
    __gm__ const uint8_t* p00 = probes_rgb + (base + size_t(y0) * size_t(S) + size_t(x0)) * 3u;
    __gm__ const uint8_t* p10 = probes_rgb + (base + size_t(y0) * size_t(S) + size_t(x1)) * 3u;
    __gm__ const uint8_t* p01 = probes_rgb + (base + size_t(y1) * size_t(S) + size_t(x0)) * 3u;
    __gm__ const uint8_t* p11 = probes_rgb + (base + size_t(y1) * size_t(S) + size_t(x1)) * 3u;
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx * wy;
    constexpr float inv255 = 1.0f / 255.0f;
    return {
        (w00 * u8_to_f32(p00[0]) + w10 * u8_to_f32(p10[0]) + w01 * u8_to_f32(p01[0]) + w11 * u8_to_f32(p11[0])) * inv255,
        (w00 * u8_to_f32(p00[1]) + w10 * u8_to_f32(p10[1]) + w01 * u8_to_f32(p01[1]) + w11 * u8_to_f32(p11[1])) * inv255,
        (w00 * u8_to_f32(p00[2]) + w10 * u8_to_f32(p10[2]) + w01 * u8_to_f32(p01[2]) + w11 * u8_to_f32(p11[2])) * inv255
    };
}

__aicore__ inline void trace_single_probe_uhd(
    __gm__ const uint8_t* probes_rgb,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    AscFloat3 P_k,
    int32_t S,
    AscFloat3 eye,
    AscFloat3 d,
    float t_seed,
    AscFloat3& out_rgb,
    float& out_t,
    float& out_rel_err
) {
    float t = asc_fmaxf(1.5f, t_seed);
    for (int it = 0; it < 5; ++it) {
        AscFloat3 X = f3_add(eye, f3_mul(d, t));
        AscFloat3 u = f3_sub(X, P_k);
        float r_s = sample_probe_depth_bilin_uhd(probes_rad_cm, p_idx, S, u);
        AscFloat3 S_pt = f3_add(P_k, f3_mul(f3_norm(u), r_s));
        t = asc_fmaxf(1.5f, f3_dot(f3_sub(S_pt, eye), d));
    }
    AscFloat3 X_fin = f3_add(eye, f3_mul(d, t));
    AscFloat3 u_fin = f3_sub(X_fin, P_k);
    float r_act = asc_sqrtf(asc_fmaxf(f3_dot(u_fin, u_fin), 1.0f));
    float r_prb = sample_probe_depth_bilin_uhd(probes_rad_cm, p_idx, S, u_fin);
    out_rel_err = asc_fabsf(r_act - r_prb) / asc_fmaxf(asc_fminf(r_act, r_prb), 40.0f);
    out_rgb = sample_probe_rgb_bilin_uhd(probes_rgb, p_idx, S, u_fin);
    out_t = t;
}

__aicore__ inline void load_probe_pos(
    __ubuf__ const float* ub_ppos,
    __gm__ const float* gm_ppos,
    bool use_ub_ppos,
    int32_t pi,
    float& px, float& py, float& pz
) {
    if (use_ub_ppos) {
        px = ub_ppos[pi * 3 + 0];
        py = ub_ppos[pi * 3 + 1];
        pz = ub_ppos[pi * 3 + 2];
    } else {
        px = gm_ppos[pi * 3 + 0];
        py = gm_ppos[pi * 3 + 1];
        pz = gm_ppos[pi * 3 + 2];
    }
}

__aicore__ inline void select_top3_probes_fast(
    __ubuf__ const float* ub_ppos,
    __gm__ const float* gm_ppos,
    bool use_ub_ppos,
    __gm__ const float* probes_rad_cm,
    int32_t P,
    int32_t S,
    AscFloat3 eye,
    __ubuf__ uint32_t* ub_cand_scratch_16,
    int32_t& out_kcount,
    int32_t out_pidx[3],
    float out_pw[3],
    AscFloat3 out_ppos[3]
) {
    int32_t k_use = asc_imin(P, 3);
    out_kcount = k_use;

    float best_score[3] = {1e30f, 1e30f, 1e30f};
    float best_d2[3]    = {1e30f, 1e30f, 1e30f};
    int32_t best_i[3]   = {0, 0, 0};

    if (use_ub_ppos && P <= V2_MAX_UB_PROBES) {
        constexpr int32_t K_CAND = 8;
        __ubuf__ float* cand_d2   = reinterpret_cast<__ubuf__ float*>(ub_cand_scratch_16);
        __ubuf__ int32_t* cand_pi = reinterpret_cast<__ubuf__ int32_t*>(ub_cand_scratch_16 + 8);
        int32_t n_cand = 0;

        for (int32_t pi = 0; pi < P; ++pi) {
            float dx = eye.x - ub_ppos[pi * 3 + 0];
            if (asc_fabsf(dx) > 4500.0f) continue;
            float dy = eye.y - ub_ppos[pi * 3 + 1];
            if (asc_fabsf(dy) > 4500.0f) continue;
            float dz = eye.z - ub_ppos[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (n_cand == K_CAND && d2 >= cand_d2[K_CAND - 1]) continue;

            int32_t ins = (n_cand < K_CAND) ? n_cand++ : (K_CAND - 1);
            while (ins > 0 && cand_d2[ins - 1] > d2) {
                cand_d2[ins] = cand_d2[ins - 1];
                cand_pi[ins] = cand_pi[ins - 1];
                --ins;
            }
            cand_d2[ins] = d2;
            cand_pi[ins] = pi;
        }

        for (int32_t ci = 0; ci < n_cand; ++ci) {
            float d2 = cand_d2[ci];
            if (d2 >= best_score[2]) break;
            int32_t pi = cand_pi[ci];
            float dx = eye.x - ub_ppos[pi * 3 + 0];
            float dy = eye.y - ub_ppos[pi * 3 + 1];
            float dz = eye.z - ub_ppos[pi * 3 + 2];
            float dist_cm = asc_sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = sample_probe_depth_nn_scalar(probes_rad_cm, pi, S, {dx, dy, dz});
                if (dist_cm > wall_r + 12.0f) {
                    score = d2 + 1.0e9f;
                }
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
            }
        }

        if (best_score[k_use - 1] >= 1.0e9f && n_cand == K_CAND) {
            const float min_skip_d2 = cand_d2[K_CAND - 1];
            for (int32_t pi = 0; pi < P; ++pi) {
                float dx = eye.x - ub_ppos[pi * 3 + 0];
                if (asc_fabsf(dx) > 4500.0f) continue;
                float dy = eye.y - ub_ppos[pi * 3 + 1];
                if (asc_fabsf(dy) > 4500.0f) continue;
                float dz = eye.z - ub_ppos[pi * 3 + 2];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= min_skip_d2 || d2 >= best_score[2]) continue;
                bool already = false;
                for (int32_t j = 0; j < K_CAND; ++j) {
                    if (cand_pi[j] == pi) { already = true; break; }
                }
                if (already) continue;
                float dist_cm = asc_sqrtf(d2);
                float score = d2;
                if (dist_cm > 8.0f) {
                    float wall_r = sample_probe_depth_nn_scalar(probes_rad_cm, pi, S, {dx, dy, dz});
                    if (dist_cm > wall_r + 12.0f) score = d2 + 1.0e9f;
                }
                if (score < best_score[0]) {
                    best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                    best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                    best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
                } else if (score < best_score[1]) {
                    best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                    best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
                } else if (score < best_score[2]) {
                    best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
                }
            }
        }
    } else {
        for (int32_t pi = 0; pi < P; ++pi) {
            float px, py, pz;
            load_probe_pos(ub_ppos, gm_ppos, use_ub_ppos, pi, px, py, pz);
            float dx = eye.x - px;
            if (asc_fabsf(dx) > 4500.0f) continue;
            float dy = eye.y - py;
            if (asc_fabsf(dy) > 4500.0f) continue;
            float dz = eye.z - pz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= best_score[2]) continue;
            float dist_cm = asc_sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = sample_probe_depth_nn_scalar(probes_rad_cm, pi, S, {dx, dy, dz});
                if (dist_cm > wall_r + 12.0f) score = d2 + 1.0e9f;
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
            }
        }
    }

    float wsum = 0.0f;
    for (int32_t k = 0; k < 3; ++k) {
        if (k < k_use) {
            int32_t pid = best_i[k];
            out_pidx[k] = pid;
            float px, py, pz;
            load_probe_pos(ub_ppos, gm_ppos, use_ub_ppos, pid, px, py, pz);
            out_ppos[k] = {px, py, pz};
            float dist_cm = asc_sqrtf(best_d2[k]);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            out_pw[k] = wk;
            wsum += wk;
        } else {
            out_pidx[k] = 0;
            out_ppos[k] = {0.0f, 0.0f, 0.0f};
            out_pw[k]   = 0.0f;
        }
    }
    float inv_w = 1.0f / asc_fmaxf(wsum, 1e-8f);
    for (int32_t k = 0; k < k_use; ++k) {
        out_pw[k] *= inv_w;
    }
}

__aicore__ inline int32_t find_nearest_p0_fast(
    __ubuf__ const float* ub_ppos,
    __gm__ const float* gm_ppos,
    bool use_ub_ppos,
    int32_t P,
    float ex, float ey, float ez
) {
    float best_d2 = 1e30f;
    int32_t best_i = 0;
    if (use_ub_ppos) {
        for (int32_t pi = 0; pi < P; ++pi) {
            float dx = ex - ub_ppos[pi * 3 + 0];
            float dy = ey - ub_ppos[pi * 3 + 1];
            float dz = ez - ub_ppos[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; best_i = pi; }
        }
    } else {
        for (int32_t pi = 0; pi < P; ++pi) {
            float dx = ex - gm_ppos[pi * 3 + 0];
            float dy = ey - gm_ppos[pi * 3 + 1];
            float dz = ez - gm_ppos[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; best_i = pi; }
        }
    }
    return best_i;
}

__aicore__ inline void store_cam_ub(__ubuf__ float* cam_f, __ubuf__ int32_t* cam_wi, int32_t lc, const SpatialRTAscendCam& c) {
    const int32_t b = lc * 13;
    cam_f[b +  0] = c.eye[0];   cam_f[b +  1] = c.eye[1];   cam_f[b +  2] = c.eye[2];
    cam_f[b +  3] = c.fwd[0];   cam_f[b +  4] = c.fwd[1];   cam_f[b +  5] = c.fwd[2];
    cam_f[b +  6] = c.right[0]; cam_f[b +  7] = c.right[1]; cam_f[b +  8] = c.right[2];
    cam_f[b +  9] = c.up[0];    cam_f[b + 10] = c.up[1];    cam_f[b + 11] = c.up[2];
    cam_f[b + 12] = c.focal;
    cam_wi[lc]    = c.world_idx;
}

__aicore__ inline SpatialRTAscendCam load_cam_ub(
    __ubuf__ const float* cam_f,
    __ubuf__ const int32_t* cam_wi,
    int32_t lc,
    __gm__ const float* cam_intrinsics,
    int32_t global_cam_i,
    int32_t W,
    int32_t H
) {
    const int32_t b = lc * 13;
    SpatialRTAscendCam c;
    c.eye[0]   = cam_f[b +  0]; c.eye[1]   = cam_f[b +  1]; c.eye[2]   = cam_f[b +  2]; c.pad0 = 0.0f;
    c.fwd[0]   = cam_f[b +  3]; c.fwd[1]   = cam_f[b +  4]; c.fwd[2]   = cam_f[b +  5]; c.pad1 = 0.0f;
    c.right[0] = cam_f[b +  6]; c.right[1] = cam_f[b +  7]; c.right[2] = cam_f[b +  8]; c.pad2 = 0.0f;
    c.up[0]    = cam_f[b +  9]; c.up[1]    = cam_f[b + 10]; c.up[2]    = cam_f[b + 11];
    c.focal    = cam_f[b + 12];
    c.bg_idx   = 0;
    c.world_idx = cam_wi[lc];
    c.cx = 0.5f * static_cast<float>(W);
    c.cy = 0.5f * static_cast<float>(H);
    if (cam_intrinsics != nullptr) {
        __gm__ const float* it = cam_intrinsics + size_t(global_cam_i) * 3u;
        c.focal = it[0];
        c.cx = it[1];
        c.cy = it[2];
    }
    return c;
}

__aicore__ inline void prefilter_cam_triangles_v2(
    int32_t T,
    int32_t W,
    int32_t H,
    int32_t tiles_x,
    int32_t tiles_y,
    __gm__ const int32_t* tris,
    __ubuf__ const float* ub_pv_f,
    __gm__ const float* gm_pv_f,
    bool use_ub_pv,
    __ubuf__ uint16_t* ub_vis_tid_u16,
    __ubuf__ uint32_t* ub_vis_bbox,
    int32_t& out_vis_cnt,
    bool pack_ymask = false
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

        if (cnt < V2_MAX_UB_VIS_TRIS) {
            ub_vis_tid_u16[cnt] = static_cast<uint16_t>(tid);
            if (pack_ymask) {
                const uint32_t hi = (ty1 >= 15) ? 15u : static_cast<uint32_t>(ty1);
                const uint32_t hi_mask = (hi == 15u) ? 0xFFFFu : ((1u << (hi + 1u)) - 1u);
                const uint32_t lo_mask = (1u << static_cast<uint32_t>(ty0)) - 1u;
                const uint32_t ymask = (hi_mask ^ lo_mask) & 0xFFFFu;
                ub_vis_bbox[cnt] = (((tx0 & 0xFFu) | ((tx1 & 0xFFu) << 8)) << 16) | ymask;
            } else {
                ub_vis_bbox[cnt] = (tx0 & 0xFFu) | ((tx1 & 0xFFu) << 8) | ((ty0 & 0xFFu) << 16) | ((ty1 & 0xFFu) << 24);
            }
            ++cnt;
        }
    }
    out_vis_cnt = cnt;
}

}  // namespace

extern "C" __global__ __aicore__ void k_ascend_render_lightfield(
    __gm__ uint8_t* params_gm,
    __gm__ uint8_t* v_pos_gm,
    __gm__ uint8_t* v_nrm_gm,
    __gm__ uint8_t* v_col_gm,
    __gm__ uint8_t* v_link_gm,
    __gm__ uint8_t* tris_gm,
    __gm__ uint8_t* probes_pos_gm,
    __gm__ uint8_t* probes_rgb_gm,
    __gm__ uint8_t* probes_rad_gm,
    __gm__ uint8_t* poses_gm,
    __gm__ uint8_t* cam_deg_gm,
    __gm__ uint8_t* pv_scratch_gm,
    __gm__ uint8_t* tile_ws_gm,
    __gm__ uint8_t* out_frames_gm
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    dcci(static_cast<__gm__ void*>(params_gm),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));

    // Strict UB SRAM Layout: 131072 + 6144 + 25952 + 24576 = 187,744 B = 183.34 KB < 184.00 KB TMP_UB_OFFSET!
    // Scalar stack stays within the configured stack budget; UB allocation ends at 187,744 B (<192 KB UB top).
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_depth;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_tstate;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_vec;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_work;

    pipe.InitBuffer(buf_depth, 131072);
    pipe.InitBuffer(buf_tstate, 6144);
    pipe.InitBuffer(buf_vec,    VEC_SCRATCH_BYTES);
    pipe.InitBuffer(buf_work,   24576);

    AscendC::LocalTensor<float> depth_slot0 = buf_depth.GetWithOffset<float>(16384, 0u);
    AscendC::LocalTensor<float> depth_slot1 = buf_depth.GetWithOffset<float>(16384, 65536u);
    UbCubemapCache cube_cache;
    cube_cache.init(depth_slot0, depth_slot1);

    VecScratchFile sf;
    sf.init(buf_vec);

    AscendC::LocalTensor<float> ub_tstate = buf_tstate.Get<float>();
    AscendC::LocalTensor<float> ts_ar = buf_tstate.GetWithOffset<float>(VEC_N, 0u * 1024u);
    AscendC::LocalTensor<float> ts_ag = buf_tstate.GetWithOffset<float>(VEC_N, 1u * 1024u);
    AscendC::LocalTensor<float> ts_ab = buf_tstate.GetWithOffset<float>(VEC_N, 2u * 1024u);
    AscendC::LocalTensor<float> ts_aw = buf_tstate.GetWithOffset<float>(VEC_N, 3u * 1024u);
    AscendC::LocalTensor<float> ts_bt = buf_tstate.GetWithOffset<float>(VEC_N, 4u * 1024u);
    AscendC::LocalTensor<float> ts_be = buf_tstate.GetWithOffset<float>(VEC_N, 5u * 1024u);

    AscendC::LocalTensor<float> t_dx       = buf_work.GetWithOffset<float>(VEC_N, 0u * 1024u); // 0..1023
    AscendC::LocalTensor<float> t_dy       = buf_work.GetWithOffset<float>(VEC_N, 1u * 1024u); // 1024..2047
    AscendC::LocalTensor<float> t_dz       = buf_work.GetWithOffset<float>(VEC_N, 2u * 1024u); // 2048..3071
    AscendC::LocalTensor<float> t_cos      = buf_work.GetWithOffset<float>(VEC_N, 3u * 1024u); // 3072..4095 (w_b3)
    AscendC::LocalTensor<float> w_b2       = buf_work.GetWithOffset<float>(VEC_N, 4u * 1024u); // 4096..5119 (`best_z`)
    AscendC::LocalTensor<float> w_b0       = buf_work.GetWithOffset<float>(VEC_N, 5u * 1024u); // 5120..6143 (`v_sx`)
    AscendC::LocalTensor<float> w_b1       = buf_work.GetWithOffset<float>(VEC_N, 6u * 1024u); // 6144..7167
    AscendC::LocalTensor<float> w_b4       = buf_work.GetWithOffset<float>(VEC_N, 7u * 1024u); // 7168..8191 (`v_sy`)
    AscendC::LocalTensor<float> w_b3       = t_cos;
    AscendC::LocalTensor<half>  ub_out_f16 = buf_work.GetWithOffset<half>(1024, 6144u);        // 6144..8191 (drained before reuse)

    uint64_t work_phy = buf_work.Get<uint8_t>().GetPhyAddr();
    // Sequential zero-stack UB scratch aliases (strictly non-overlapping lifetimes!):
    __ubuf__ float* ub_link_mat_f      = reinterpret_cast<__ubuf__ float*>(work_phy +  5120u); //  1,536 B inside w_b0+w_b1
    __ubuf__ int32_t* ub_tile_tri_ids  = reinterpret_cast<__ubuf__ int32_t*>(work_phy + 6144u);//  1,024 B inside w_b1 (256 tris/tile)
    // Persistent UB working tables (8192..24575 = 16,384 B):
    __ubuf__ float* ub_pv_f            = reinterpret_cast<__ubuf__ float*>(work_phy +  8192u); //  9,472 B (8192..17663)
    __ubuf__ uint16_t* ub_vis_tid_u16  = reinterpret_cast<__ubuf__ uint16_t*>(work_phy + 17664u); // 1,056 B (17664..18719)
    __ubuf__ uint32_t* ub_vis_bbox     = reinterpret_cast<__ubuf__ uint32_t*>(work_phy + 18720u); // 2,112 B (18720..20831)
    __ubuf__ float* ub_sh_rig_f        = reinterpret_cast<__ubuf__ float*>(work_phy + 20832u); //    480 B (20832..21311)
    __ubuf__ int32_t* bc_pidx          = reinterpret_cast<__ubuf__ int32_t*>(work_phy + 21312u); //   96 B (21312..21407)
    __ubuf__ float* bc_pw              = reinterpret_cast<__ubuf__ float*>(work_phy + 21408u); //     96 B (21408..21503)
    __ubuf__ int32_t* bc_cam_i         = reinterpret_cast<__ubuf__ int32_t*>(work_phy + 21504u); //   32 B (21504..21535)
    __ubuf__ uint32_t* sort_keys       = reinterpret_cast<__ubuf__ uint32_t*>(work_phy + 21536u); //1,024 B (21536..22559)
    __ubuf__ uint8_t* bt_tx_u8         = reinterpret_cast<__ubuf__ uint8_t*>(work_phy + 22560u); //  256 B (22560..22815)
    __ubuf__ uint8_t* bt_ty_u8         = reinterpret_cast<__ubuf__ uint8_t*>(work_phy + 22816u); //  256 B (22816..23071)
    __ubuf__ uint8_t* bt_lc_u8         = reinterpret_cast<__ubuf__ uint8_t*>(work_phy + 23072u); //  256 B (23072..23327)
    __ubuf__ float* bc_cam_f           = reinterpret_cast<__ubuf__ float*>(work_phy + 23328u); //    416 B (23328..23743)
    __ubuf__ int32_t* bc_cam_wi        = reinterpret_cast<__ubuf__ int32_t*>(work_phy + 23744u); //   32 B (23744..23775)
    __ubuf__ float* bc_ppos_f          = reinterpret_cast<__ubuf__ float*>(work_phy + 23776u); //    288 B (23776..24063)
    __ubuf__ float* ub_probes_pos_f    = reinterpret_cast<__ubuf__ float*>(work_phy + 24064u); //    512 B (24064..24575)

    __gm__ const SpatialRTAscendParams* prm = reinterpret_cast<__gm__ const SpatialRTAscendParams*>(params_gm);
    const int32_t P = prm->P;
    const int32_t S = prm->S;
    const size_t uhd_face_bytes = size_t(S) * size_t(S) * 4u;
    const size_t uhd_rgb_bytes  = size_t(S) * size_t(S) * 3u;
    const bool uhd_full_face_fit =
        (uhd_face_bytes <= static_cast<size_t>(UHD_SCRATCH_OFFSET_BYTES)) &&
        (uhd_rgb_bytes  <= static_cast<size_t>(UHD_SCRATCH_OFFSET_BYTES)) &&
        (((S * S) & 7) == 0);
    const bool uhd_strip_ok = (S <= 256) && ((S % 32) == 0);
    const bool uhd_simd_ok = (S > 128) && (uhd_full_face_fit || uhd_strip_ok);
    UhdScratch uhd_uscr;
    if (uhd_simd_ok) {
        cube_cache.init_big(buf_depth.Get<float>());
        cube_cache.set_strip_config(!uhd_full_face_fit, UHD_SCRATCH_OFFSET_BYTES);
        uhd_uscr.init(buf_depth);
    }
    const int32_t N_cams = prm->N_cams;
    const int32_t V = prm->V;
    const int32_t T = prm->T;
    const int32_t L = prm->L;
    const int32_t W = prm->W;
    const int32_t H = prm->H;
    const int32_t tiles_x = prm->tiles_x;
    const int32_t tiles_y = prm->tiles_y;
    const int32_t shadow_mode = prm->shadow_mode;
    const int32_t mode = prm->mode;
    const int32_t cams_per_world = prm->cams_per_world;
    const float fov_deg = prm->fov_deg;
    const float exp_scale = prm->exp_scale;
    __gm__ const float* cam_intrinsics = reinterpret_cast<__gm__ const float*>(prm->cam_intrinsics_addr);
    __gm__ const float* link_mat_dr = reinterpret_cast<__gm__ const float*>(prm->link_mat_dr_addr);
    __gm__ const float* world_light_dr = reinterpret_cast<__gm__ const float*>(prm->world_light_dr_addr);
    __gm__ const float* world_table_dr = reinterpret_cast<__gm__ const float*>(prm->world_table_dr_addr);
    if (prm->cam_intrinsics_addr == 0ull) cam_intrinsics = nullptr;
    if (prm->link_mat_dr_addr == 0ull) link_mat_dr = nullptr;
    if (prm->world_light_dr_addr == 0ull) world_light_dr = nullptr;
    if (prm->world_table_dr_addr == 0ull) world_table_dr = nullptr;

    __gm__ const float* v_pos = reinterpret_cast<__gm__ const float*>(v_pos_gm);
    __gm__ const float* v_nrm = reinterpret_cast<__gm__ const float*>(v_nrm_gm);
    __gm__ const float* v_col = reinterpret_cast<__gm__ const float*>(v_col_gm);
    __gm__ const int32_t* v_link = reinterpret_cast<__gm__ const int32_t*>(v_link_gm);
    __gm__ const int32_t* tris = reinterpret_cast<__gm__ const int32_t*>(tris_gm);
    __gm__ const float* probes_pos_cm = reinterpret_cast<__gm__ const float*>(probes_pos_gm);
    __gm__ const uint8_t* probes_rgb = reinterpret_cast<__gm__ const uint8_t*>(probes_rgb_gm);
    __gm__ const float* probes_rad_cm = reinterpret_cast<__gm__ const float*>(probes_rad_gm);
    __gm__ const float* poses = reinterpret_cast<__gm__ const float*>(poses_gm);
    __gm__ const float* cam_deg = reinterpret_cast<__gm__ const float*>(cam_deg_gm);
    __gm__ float* pv_all_gm_f = reinterpret_cast<__gm__ float*>(pv_scratch_gm);

    const bool use_ub_ppos = (P > 0 && P <= V2_MAX_UB_PROBES);
    if (use_ub_ppos) {
        for (int32_t i = 0; i < P * 3; ++i) {
            ub_probes_pos_f[i] = probes_pos_cm[i];
        }
    }

    const int32_t bidx = AscendC::GetBlockIdx();
    const int32_t bnum = AscendC::GetBlockNum();
    __gm__ float* core_ws_gm = reinterpret_cast<__gm__ float*>(tile_ws_gm) +
                               size_t(bidx) * size_t(MAX_BATCH_TILES) * size_t(TILE_WS_STRIDE);

    const int32_t tiles_per_cam = tiles_x * tiles_y;
    // Row/tile-grained jobs: profiling ablation showed row jobs are bit-identical and
    // better balanced than whole-camera jobs (N64 1.38x, N128 1.08x, N1024 +3%).
    const bool whole_cam_jobs = false;
    const int32_t batch_tile_cap = (tiles_per_cam <= 100) ? 100 : MAX_BATCH_TILES;
    // Small-N batches: split each row into tile chunks to keep all AIV cores busy
    // (e.g. N=1 has only 8 row jobs otherwise -> 40/48 cores idle).
    int32_t row_chunks = 1;
    if (tiles_x > 1 && N_cams < bnum * 2) {
        int32_t best_c = 1;
        int64_t best_work = 0;
        const int32_t c_lim = asc_imin(tiles_x, 16);
        for (int32_t c = 1; c <= c_lim; ++c) {
            const size_t jobs = size_t(N_cams) * size_t(tiles_y) * size_t(c);
            const size_t max_jobs = (jobs + size_t(bnum) - 1) / size_t(bnum);
            const int32_t chunk_w = (tiles_x + c - 1) / c;
            const int64_t work = int64_t(max_jobs) * int64_t(chunk_w);
            if (c == 1 || work < best_work) { best_work = work; best_c = c; }
        }
        const size_t base_jobs = size_t(N_cams) * size_t(tiles_y);
        const size_t base_max = (base_jobs + size_t(bnum) - 1) / size_t(bnum);
        const int64_t base_work = int64_t(base_max) * int64_t(tiles_x);
        if (best_work * 100 < base_work * 95) row_chunks = best_c;
    }
    const size_t total_jobs = size_t(N_cams) * size_t(tiles_y) * size_t(row_chunks);
    const size_t jobs_per_core = (total_jobs + size_t(bnum) - 1) / size_t(bnum);
    const size_t job_begin = size_t(bidx) * jobs_per_core;
    const size_t job_end = (job_begin + jobs_per_core < total_jobs) ? (job_begin + jobs_per_core) : total_jobs;

    const bool has_dyn = (V > 0 && T > 0);
    bool has_oak_verts = false;
    if (has_dyn) {
        for (int32_t oi = 0; oi < V; ++oi) {
            if (v_col[oi * 4 + 3] < -1.5f) { has_oak_verts = true; break; }
        }
    }
    const bool use_ub_pv = (V <= V2_MAX_UB_VERTS);
    // Packed row-ymask visibility metadata (tid u16 + u32 meta) when vertical tile count <=16
    // and a spare per-core workspace slot (255) is available for the row shortlist.
    const bool use_ymask_rows = (tiles_y <= 16) && (tiles_x < 256);
    const float fW = static_cast<float>(W);
    const float fH = static_cast<float>(H);
    const int32_t k_use = asc_imin(P, 3);

    size_t cursor = job_begin;
    uint32_t win_done_mask = 0u;
    int32_t sub_tx_cursor = 0;

    int32_t active_dyn_cam_i = -1;
    int32_t vis_cnt = 0;
    int32_t cached_row_list_cam = -1;
    int32_t cached_row_list_ty = -1;
    int32_t row_list_cnt = 0;
    __gm__ uint16_t* row_scratch_tid = reinterpret_cast<__gm__ uint16_t*>(
        core_ws_gm + size_t(MAX_BATCH_TILES - 1) * size_t(TILE_WS_STRIDE));
    __gm__ uint16_t* row_scratch_xs = row_scratch_tid + V2_MAX_UB_VIS_TRIS;
    int32_t sh_rig_cnt = 0;
    int32_t active_sh_world_i = -1;
    bool out_mte3_pending = false;

    bool has_cached_eye = false;
    float cached_ex = 0.0f, cached_ey = 0.0f, cached_ez = 0.0f;
    int32_t cached_pidx[3] = {0, 0, 0};
    float cached_pw[3] = {1.0f, 0.0f, 0.0f};
    AscFloat3 cached_ppos[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

    while (cursor < job_end) {
        int32_t num_bc = 0;
        int32_t num_bt = 0;

        if (whole_cam_jobs) {
            while (cursor < job_end && (win_done_mask & 1u) != 0u) {
                ++cursor;
                win_done_mask >>= 1u;
            }
            if (cursor >= job_end) break;

            const size_t win_lim = ((job_end - cursor) < 32u) ? (job_end - cursor) : 32u;
            int32_t lead_p0 = -1;

            for (size_t wi = 0; wi < win_lim; ++wi) {
                if ((win_done_mask & (1u << static_cast<uint32_t>(wi))) != 0u) continue;
                int32_t cand_cam = static_cast<int32_t>(cursor + wi);
                __gm__ const float* cd = cam_deg + size_t(cand_cam) * 6u;
                int32_t p0_est = find_nearest_p0_fast(ub_probes_pos_f, probes_pos_cm, use_ub_ppos, P, cd[0], cd[1], cd[2]);
                if (num_bc == 0) {
                    lead_p0 = p0_est;
                } else if (p0_est != lead_p0) {
                    continue;
                }
                if (num_bc >= MAX_BATCH_CAMS || (num_bt + tiles_per_cam) > batch_tile_cap) {
                    break;
                }

                int32_t lc = num_bc++;
                win_done_mask |= (1u << static_cast<uint32_t>(wi));
                bc_cam_i[lc] = cand_cam;
                SpatialRTAscendCam c_built = build_camera_inline(cam_deg, nullptr, cand_cam, W, H, fov_deg, cams_per_world, cam_intrinsics);
                store_cam_ub(bc_cam_f, bc_cam_wi, lc, c_built);

                if (!has_cached_eye || c_built.eye[0] != cached_ex || c_built.eye[1] != cached_ey || c_built.eye[2] != cached_ez) {
                    int32_t dummy_kc = 0;
                    AscFloat3 eye_c = {c_built.eye[0], c_built.eye[1], c_built.eye[2]};
                    select_top3_probes_fast(
                        ub_probes_pos_f, probes_pos_cm, use_ub_ppos, probes_rad_cm, P, S,
                        eye_c, sort_keys, dummy_kc, cached_pidx, cached_pw, cached_ppos
                    );
                    cached_ex = c_built.eye[0];
                    cached_ey = c_built.eye[1];
                    cached_ez = c_built.eye[2];
                    has_cached_eye = true;
                }
                for (int32_t kk = 0; kk < 3; ++kk) {
                    const int32_t ps = lc * 3 + kk;
                    bc_pidx[ps] = cached_pidx[kk];
                    bc_pw[ps]   = cached_pw[kk];
                    bc_ppos_f[ps * 3 + 0] = cached_ppos[kk].x;
                    bc_ppos_f[ps * 3 + 1] = cached_ppos[kk].y;
                    bc_ppos_f[ps * 3 + 2] = cached_ppos[kk].z;
                }

                for (int32_t ty = 0; ty < tiles_y; ++ty) {
                    for (int32_t tx = 0; tx < tiles_x; ++tx) {
                        bt_lc_u8[num_bt] = static_cast<uint8_t>(lc);
                        bt_tx_u8[num_bt] = static_cast<uint8_t>(tx);
                        bt_ty_u8[num_bt] = static_cast<uint8_t>(ty);
                        ++num_bt;
                    }
                }
            }
        } else {
            const size_t row_job = cursor / size_t(row_chunks);
            const int32_t chunk_i = static_cast<int32_t>(cursor % size_t(row_chunks));
            int32_t cand_cam = static_cast<int32_t>(row_job / size_t(tiles_y));
            int32_t ty = static_cast<int32_t>(row_job % size_t(tiles_y));
            const int32_t tx_chunk_lo = (chunk_i * tiles_x) / row_chunks;
            const int32_t tx_chunk_hi = ((chunk_i + 1) * tiles_x) / row_chunks;
            num_bc = 1;
            bc_cam_i[0] = cand_cam;
            SpatialRTAscendCam c_built = build_camera_inline(cam_deg, nullptr, cand_cam, W, H, fov_deg, cams_per_world, cam_intrinsics);
            store_cam_ub(bc_cam_f, bc_cam_wi, 0, c_built);

            if (!has_cached_eye || c_built.eye[0] != cached_ex || c_built.eye[1] != cached_ey || c_built.eye[2] != cached_ez) {
                int32_t dummy_kc = 0;
                AscFloat3 eye_c = {c_built.eye[0], c_built.eye[1], c_built.eye[2]};
                select_top3_probes_fast(
                    ub_probes_pos_f, probes_pos_cm, use_ub_ppos, probes_rad_cm, P, S,
                    eye_c, sort_keys, dummy_kc, cached_pidx, cached_pw, cached_ppos
                );
                cached_ex = c_built.eye[0];
                cached_ey = c_built.eye[1];
                cached_ez = c_built.eye[2];
                has_cached_eye = true;
            }
            for (int32_t kk = 0; kk < 3; ++kk) {
                bc_pidx[kk] = cached_pidx[kk];
                bc_pw[kk]   = cached_pw[kk];
                bc_ppos_f[kk * 3 + 0] = cached_ppos[kk].x;
                bc_ppos_f[kk * 3 + 1] = cached_ppos[kk].y;
                bc_ppos_f[kk * 3 + 2] = cached_ppos[kk].z;
            }

            const int32_t tx_start = tx_chunk_lo + sub_tx_cursor;
            const int32_t tx_end = asc_imin(tx_chunk_hi, tx_start + MAX_BATCH_TILES);
            for (int32_t tx = tx_start; tx < tx_end; ++tx) {
                bt_lc_u8[num_bt] = 0u;
                bt_tx_u8[num_bt] = static_cast<uint8_t>(tx);
                bt_ty_u8[num_bt] = static_cast<uint8_t>(ty);
                ++num_bt;
            }
            if (tx_end >= tx_chunk_hi) {
                sub_tx_cursor = 0;
                ++cursor;
            } else {
                sub_tx_cursor = tx_end - tx_chunk_lo;
            }
        }

        const bool uhd_direct_cube = (S > 128);
        const int32_t active_stages = uhd_direct_cube ? 1 : k_use;

        // Pre-Seed Sweep (`k_slot = 1` 1-Gather NN lookup) whenever `k_use >= 2` so `k = 0` gets exact `min(d_init0, d_init1)`!
        const bool has_d1_preseed = (!uhd_direct_cube) && (k_use >= 2);
        if (has_d1_preseed) {
            for (int32_t bt = 0; bt < num_bt; ++bt) {
                const int32_t lc = static_cast<int32_t>(bt_lc_u8[bt]);
                const int32_t tx = static_cast<int32_t>(bt_tx_u8[bt]);
                const int32_t ty = static_cast<int32_t>(bt_ty_u8[bt]);
                const SpatialRTAscendCam c = load_cam_ub(bc_cam_f, bc_cam_wi, lc, cam_intrinsics, bc_cam_i[lc], W, H);
                const int32_t pid1 = bc_pidx[lc * 3 + 1];
                const float rx_c = (static_cast<float>(tx * 16 + 8) - c.cx) / c.focal;
                const float ry_c = (c.cy - static_cast<float>(ty * 16 + 8)) / c.focal;
                AscFloat3 dc = {
                    c.fwd[0] + rx_c * c.right[0] + ry_c * c.up[0],
                    c.fwd[1] + rx_c * c.right[1] + ry_c * c.up[1],
                    c.fwd[2] + rx_c * c.right[2] + ry_c * c.up[2]
                };
                const uint32_t fc = static_cast<uint32_t>(dir_to_face_fast(dc));
                sort_keys[bt] = (static_cast<uint32_t>(pid1 & 0xFFFu) << 15u) |
                                ((fc & 0x7u) << 8u) |
                                static_cast<uint32_t>(bt);
            }
            for (int32_t i = 1; i < num_bt; ++i) {
                uint32_t kv = sort_keys[i];
                int32_t j = i - 1;
                while (j >= 0 && sort_keys[j] > kv) {
                    sort_keys[j + 1] = sort_keys[j];
                    --j;
                }
                sort_keys[j + 1] = kv;
            }
            for (int32_t si = 0; si < num_bt; ++si) {
                const int32_t bt = static_cast<int32_t>(sort_keys[si] & 0xFFu);
                const int32_t lc = static_cast<int32_t>(bt_lc_u8[bt]);
                const int32_t tx = static_cast<int32_t>(bt_tx_u8[bt]);
                const int32_t ty = static_cast<int32_t>(bt_ty_u8[bt]);
                const SpatialRTAscendCam cam = load_cam_ub(bc_cam_f, bc_cam_wi, lc, cam_intrinsics, bc_cam_i[lc], W, H);
                const int32_t pid1 = bc_pidx[lc * 3 + 1];
                const AscFloat3 fwd   = {cam.fwd[0], cam.fwd[1], cam.fwd[2]};
                const AscFloat3 right = {cam.right[0], cam.right[1], cam.right[2]};
                const AscFloat3 up    = {cam.up[0], cam.up[1], cam.up[2]};
                const float inv_focal = 1.0f / cam.focal;

                const TileRayConeBounds cone = compute_tile_ray_cone_bounds(tx, ty, fW, fH, inv_focal, fwd, right, up, cam.cx, cam.cy);
                generate_tile_rays_256(tx, ty, fW, fH, inv_focal, fwd, right, up, t_dx, t_dy, t_dz, t_cos, sf, cam.cx, cam.cy);
                sample_probe_depth_nn_256(cube_cache, probes_rad_cm, pid1, S, cone.fmask_ray, t_dx, t_dy, t_dz, ts_ar, sf);

                AscendC::GlobalTensor<float> gm_ws;
                gm_ws.SetGlobalBuffer(core_ws_gm + size_t(bt) * size_t(TILE_WS_STRIDE) + TILE_WS_FLOATS, VEC_N);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(gm_ws, ts_ar, VEC_N);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }

        // Primary-First stage execution: st=0 (k=0), st=1 (k=1), st=2 (k=2) — matches CUDA natural tie order!
        for (int32_t st = 0; st < active_stages; ++st) {
            const int32_t k_slot = st;
            const bool is_first  = (st == 0);
            const bool is_final  = (st == active_stages - 1);

            for (int32_t bt = 0; bt < num_bt; ++bt) {
                const int32_t lc = static_cast<int32_t>(bt_lc_u8[bt]);
                const int32_t tx = static_cast<int32_t>(bt_tx_u8[bt]);
                const int32_t ty = static_cast<int32_t>(bt_ty_u8[bt]);
                const SpatialRTAscendCam c = load_cam_ub(bc_cam_f, bc_cam_wi, lc, cam_intrinsics, bc_cam_i[lc], W, H);
                const int32_t ps = lc * 3 + k_slot;
                const int32_t pid = bc_pidx[ps];
                const AscFloat3 pk = {bc_ppos_f[ps * 3 + 0], bc_ppos_f[ps * 3 + 1], bc_ppos_f[ps * 3 + 2]};

                const float rx_c = (static_cast<float>(tx * 16 + 8) - c.cx) / c.focal;
                const float ry_c = (c.cy - static_cast<float>(ty * 16 + 8)) / c.focal;
                AscFloat3 dc = {
                    c.fwd[0] + rx_c * c.right[0] + ry_c * c.up[0],
                    c.fwd[1] + rx_c * c.right[1] + ry_c * c.up[1],
                    c.fwd[2] + rx_c * c.right[2] + ry_c * c.up[2]
                };
                AscFloat3 uc = {
                    (c.eye[0] - pk.x) + 180.0f * dc.x,
                    (c.eye[1] - pk.y) + 180.0f * dc.y,
                    (c.eye[2] - pk.z) + 180.0f * dc.z
                };
                const uint32_t fc = static_cast<uint32_t>(dir_to_face_fast(uc));
                const uint32_t lc_grp = (is_final && has_dyn) ? static_cast<uint32_t>(lc) : 0u;
                sort_keys[bt] = (static_cast<uint32_t>(pid & 0xFFFu) << 15u) |
                                ((lc_grp & 0xFu) << 11u) |
                                ((fc & 0x7u) << 8u) |
                                static_cast<uint32_t>(bt);
            }

            for (int32_t i = 1; i < num_bt; ++i) {
                uint32_t kv = sort_keys[i];
                int32_t j = i - 1;
                while (j >= 0 && sort_keys[j] > kv) {
                    sort_keys[j + 1] = sort_keys[j];
                    --j;
                }
                sort_keys[j + 1] = kv;
            }

            for (int32_t si = 0; si < num_bt; ++si) {
                const int32_t bt = static_cast<int32_t>(sort_keys[si] & 0xFFu);
                const int32_t lc = static_cast<int32_t>(bt_lc_u8[bt]);
                const int32_t tx = static_cast<int32_t>(bt_tx_u8[bt]);
                const int32_t ty = static_cast<int32_t>(bt_ty_u8[bt]);
                const int32_t cam_i = bc_cam_i[lc];
                const SpatialRTAscendCam cam = load_cam_ub(bc_cam_f, bc_cam_wi, lc, cam_intrinsics, bc_cam_i[lc], W, H);
                const int32_t ps  = lc * 3 + k_slot;
                const int32_t pid = bc_pidx[ps];
                const float pw    = bc_pw[ps];
                const AscFloat3 pk = {bc_ppos_f[ps * 3 + 0], bc_ppos_f[ps * 3 + 1], bc_ppos_f[ps * 3 + 2]};

                const AscFloat3 eye   = {cam.eye[0], cam.eye[1], cam.eye[2]};
                const AscFloat3 fwd   = {cam.fwd[0], cam.fwd[1], cam.fwd[2]};
                const AscFloat3 right = {cam.right[0], cam.right[1], cam.right[2]};
                const AscFloat3 up    = {cam.up[0], cam.up[1], cam.up[2]};
                const float inv_focal = 1.0f / cam.focal;

                const TileRayConeBounds cone = compute_tile_ray_cone_bounds(
                    tx, ty, fW, fH, inv_focal, fwd, right, up, cam.cx, cam.cy
                );
                generate_tile_rays_256(
                    tx, ty, fW, fH, inv_focal, fwd, right, up,
                    t_dx, t_dy, t_dz, t_cos, sf, cam.cx, cam.cy
                );

                // Drain previous tile's 2 KB MTE3 store (~2 ns, already complete) before reusing w_b1/w_b4!
                if (out_mte3_pending) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                    out_mte3_pending = false;
                }

                if (uhd_direct_cube) {
                    const int32_t tile_w_u = asc_imin(VEC_TILE_SZ, W - tx * VEC_TILE_SZ);
                    const int32_t tile_h_u = asc_imin(VEC_TILE_SZ, H - ty * VEC_TILE_SZ);
                    bool uhd_simd_failed = false;
                    if (uhd_simd_ok) {
                        cube_cache.strip_overflow = false;
                        const int32_t p0_i = bc_pidx[lc * 3 + 0];
                        if (k_use > 1) {
                            nn_exact(cube_cache, probes_rad_cm, bc_pidx[lc * 3 + 1], S,
                                     cone.fmask_ray, t_dx, t_dy, t_dz, ts_be, sf, uhd_uscr);
                            nn_exact(cube_cache, probes_rad_cm, p0_i, S,
                                     cone.fmask_ray, t_dx, t_dy, t_dz, w_b0, sf, uhd_uscr);
                            if (cube_cache.strip_overflow) {
                                uhd_simd_failed = true;
                            } else {
                                VMin4(w_b0, w_b0, ts_be); VAdds4(w_b1, w_b0, 0.0f);
                            }
                        } else {
                            nn_exact(cube_cache, probes_rad_cm, p0_i, S,
                                     cone.fmask_ray, t_dx, t_dy, t_dz, w_b1, sf, uhd_uscr);
                            if (cube_cache.strip_overflow) uhd_simd_failed = true;
                        }
                        if (!uhd_simd_failed) {
                            for (int32_t kk = 0; kk < k_use; ++kk) {
                                if (kk == 1) {
                                    nn_exact(cube_cache, probes_rad_cm, bc_pidx[lc * 3 + 1], S,
                                             cone.fmask_ray, t_dx, t_dy, t_dz, w_b0, sf, uhd_uscr);
                                    if (cube_cache.strip_overflow) { uhd_simd_failed = true; break; }
                                    VAdds4(w_b1, w_b0, 0.0f);
                                } else if (kk == 2) {
                                    nn_exact(cube_cache, probes_rad_cm, bc_pidx[lc * 3 + 2], S,
                                             cone.fmask_ray, t_dx, t_dy, t_dz, w_b0, sf, uhd_uscr);
                                    if (cube_cache.strip_overflow) { uhd_simd_failed = true; break; }
                                    VAdds4(w_b1, w_b0, 0.0f);
                                }
                                const int32_t ps_k = lc * 3 + kk;
                                const int32_t pid_k = bc_pidx[ps_k];
                                const float pw_k = bc_pw[ps_k];
                                const AscFloat3 pk_k = {
                                    bc_ppos_f[ps_k * 3 + 0], bc_ppos_f[ps_k * 3 + 1], bc_ppos_f[ps_k * 3 + 2]
                                };
                                trace_exact(cube_cache, probes_rgb, probes_rad_cm, pid_k, pk_k, pw_k,
                                            S, eye, cone, t_dx, t_dy, t_dz, w_b1, w_b2, w_b4, w_b0, w_b3,
                                            ts_ar, ts_ag, ts_ab, ts_aw, ts_bt, ts_be, kk == 0, sf, uhd_uscr);
                                if (cube_cache.strip_overflow) { uhd_simd_failed = true; break; }
                            }
                        }
                    }
                    if (!uhd_simd_ok || uhd_simd_failed) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (int32_t ly = 0; ly < tile_h_u; ++ly) {
                        for (int32_t lx = 0; lx < tile_w_u; ++lx) {
                            const uint32_t idx = static_cast<uint32_t>(ly * 16 + lx);
                            AscFloat3 d_ray = {t_dx.GetValue(idx), t_dy.GetValue(idx), t_dz.GetValue(idx)};
                            const int32_t p0_i = bc_pidx[lc * 3 + 0];
                            float d_init0 = sample_probe_depth_nn_scalar(probes_rad_cm, p0_i, S, d_ray);
                            float d_init1 = (k_use > 1)
                                ? sample_probe_depth_nn_scalar(probes_rad_cm, bc_pidx[lc * 3 + 1], S, d_ray)
                                : d_init0;
                            float t_min_seed = asc_fminf(d_init0, d_init1);
                            float acc_w = 0.0f;
                            AscFloat3 acc_rgb = {0.0f, 0.0f, 0.0f};
                            float best_err = 1e9f;
                            float best_t_ray = d_init0;
                            for (int32_t kk = 0; kk < k_use; ++kk) {
                                const int32_t ps_k = lc * 3 + kk;
                                const int32_t pid_k = bc_pidx[ps_k];
                                const float pw_k = bc_pw[ps_k];
                                const AscFloat3 pk_k = {bc_ppos_f[ps_k * 3 + 0], bc_ppos_f[ps_k * 3 + 1], bc_ppos_f[ps_k * 3 + 2]};
                                float seed_k = (kk == 0) ? t_min_seed : ((kk == 1) ? d_init1 : sample_probe_depth_nn_scalar(probes_rad_cm, pid_k, S, d_ray));
                                AscFloat3 prgb; float pt, perr;
                                trace_single_probe_uhd(probes_rgb, probes_rad_cm, pid_k, pk_k, S, eye, d_ray, seed_k, prgb, pt, perr);
                                float vis_w = pw_k / (1.0f + 42.0f * perr * perr);
                                acc_rgb.x += vis_w * prgb.x;
                                acc_rgb.y += vis_w * prgb.y;
                                acc_rgb.z += vis_w * prgb.z;
                                acc_w += vis_w;
                                if (perr < best_err) {
                                    best_err = perr;
                                    best_t_ray = pt;
                                }
                            }
                            ts_ar.SetValue(idx, acc_rgb.x);
                            ts_ag.SetValue(idx, acc_rgb.y);
                            ts_ab.SetValue(idx, acc_rgb.z);
                            ts_aw.SetValue(idx, acc_w);
                            ts_bt.SetValue(idx, best_t_ray);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    }
                } else if (is_first) {
                    if (has_d1_preseed) {
                        AscendC::GlobalTensor<float> gm_ws;
                        gm_ws.SetGlobalBuffer(core_ws_gm + size_t(bt) * size_t(TILE_WS_STRIDE) + TILE_WS_FLOATS, VEC_N);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                        AscendC::DataCopy(w_b1, gm_ws, VEC_N);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }
                    sample_probe_depth_nn_256(
                        cube_cache, probes_rad_cm, pid, S, cone.fmask_ray,
                        t_dx, t_dy, t_dz, w_b0, sf
                    );
                    if (has_d1_preseed) {
                        VMin4(w_b0, w_b0, w_b1);
                    }
                    trace_and_accum_probe_256(
                        cube_cache, probes_rgb, probes_rad_cm, pid, pk, pw, S, 5, eye, cone,
                        t_dx, t_dy, t_dz, w_b0,
                        ts_ar, ts_ag, ts_ab, ts_aw, ts_bt, ts_be,
                        true, false,
                        w_b1, w_b2, w_b3, w_b4, w_b0, sf
                    );
                } else {
                    AscendC::GlobalTensor<float> gm_ws;
                    gm_ws.SetGlobalBuffer(core_ws_gm + size_t(bt) * size_t(TILE_WS_STRIDE), TILE_WS_FLOATS);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(ub_tstate, gm_ws, TILE_WS_FLOATS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    float e0_min, e0_max;
                    vec_min_max_256(ts_be, sf.red, e0_min, e0_max);
                    // Skip wall-occluded secondary probe (`pw < 0.0015f`) ONLY when tile already converged (`e0_max <= 0.015f`)!
                    if (pw >= 0.0015f || e0_max > 0.015f) {
                        int32_t n_iters = 5;
                        if (k_slot == 1 && has_d1_preseed) {
                            // Reload cached `d_init1` from L2 slot 6 (ZERO cubemap face eviction / ZERO gather!)
                            AscendC::GlobalTensor<float> gm_d1;
                            gm_d1.SetGlobalBuffer(core_ws_gm + size_t(bt) * size_t(TILE_WS_STRIDE) + TILE_WS_FLOATS, VEC_N);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                            AscendC::DataCopy(w_b0, gm_d1, VEC_N);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                            if (e0_max <= 0.015f) {
                                VSub4(w_b1, w_b0, ts_bt);
                                VAbs4(w_b1, w_b1);
                                float ddiff_min, ddiff_max;
                                vec_min_max_256(w_b1, sf.red, ddiff_min, ddiff_max);
                                if (ddiff_max <= 35.0f) {
                                    VAdds4(w_b0, ts_bt, 0.0f);
                                    n_iters = 1;
                                }
                            }
                        } else if (k_slot == 2 && e0_max <= 0.012f) {
                            // 3D surface X* = eye + t* * d already verified across probes 0 & 1 -> direct 0-iter reprojection!
                            VAdds4(w_b0, ts_bt, 0.0f);
                            n_iters = 0;
                        } else {
                            sample_probe_depth_nn_256(
                                cube_cache, probes_rad_cm, pid, S, cone.fmask_ray,
                                t_dx, t_dy, t_dz, w_b0, sf
                            );
                            n_iters = 5;
                        }
                        trace_and_accum_probe_256(
                            cube_cache, probes_rgb, probes_rad_cm, pid, pk, pw, S, n_iters, eye, cone,
                            t_dx, t_dy, t_dz, w_b0,
                            ts_ar, ts_ag, ts_ab, ts_aw, ts_bt, ts_be,
                            false, false,
                            w_b1, w_b2, w_b3, w_b4, w_b0, sf
                        );
                    }
                }

                if (!is_final) {
                    AscendC::GlobalTensor<float> gm_ws;
                    gm_ws.SetGlobalBuffer(core_ws_gm + size_t(bt) * size_t(TILE_WS_STRIDE), TILE_WS_FLOATS);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(gm_ws, ub_tstate, TILE_WS_FLOATS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                } else {
                    const int32_t px_start = tx * VEC_TILE_SZ;
                    const int32_t py_start = ty * VEC_TILE_SZ;
                    const int32_t tile_w = asc_imin(VEC_TILE_SZ, W - px_start);
                    const int32_t tile_h = asc_imin(VEC_TILE_SZ, H - py_start);

                    VMaxs4(w_b0, ts_aw, 1e-8f);
                    vec_rcp_nr4(w_b1, w_b0, w_b4);
                    VMul4(ts_ar, ts_ar, w_b1);
                    VMul4(ts_ag, ts_ag, w_b1);
                    VMul4(ts_ab, ts_ab, w_b1);

                    VMuls4(t_cos, t_dx, fwd.x);
                    VMuls4(w_b0,  t_dy, fwd.y); VAdd4(t_cos, t_cos, w_b0);
                    VMuls4(w_b0,  t_dz, fwd.z); VAdd4(t_cos, t_cos, w_b0);

                    const auto& best_z   = w_b2;
                    const auto& best_mat = t_cos;
                    VMul4(best_z, ts_bt, t_cos);
                    VDup4(best_mat, 0.0f);

                    if (shadow_mode == 1 && L >= 2) {
                        if (cam.world_idx != active_sh_world_i) {
                            active_sh_world_i = cam.world_idx;
                            build_shadow_rig_bounds_ub(poses, cam.world_idx, L, ub_sh_rig_f, sh_rig_cnt);
                        }
                        if (sh_rig_cnt > 0) {
                            // Inline zero-ABI-spill contact shadow (wx=w_b0, wy=w_b1, wz=w_b4 computed directly in caller!)
                            VMul4(w_b4, t_dz, ts_bt);
                            VAdds4(w_b4, w_b4, cam.eye[2]);
                            float wz_min, wz_max;
                            // r5 S1: zmx never consumed -> min-only chain (0-ULP)
                            const float zmn = vec_min_only_256(best_z, sf.red);
                            if (zmn < 2200.0f) {
                                vec_min_max_256(w_b4, sf.red, wz_min, wz_max);
                                if (wz_max > ub_sh_rig_f[4] && wz_min < ub_sh_rig_f[5]) {
                                    VMul4(w_b0, t_dx, ts_bt);
                                    VAdds4(w_b0, w_b0, cam.eye[0]);
                                    float wx_min, wx_max;
                                    vec_min_max_256(w_b0, sf.red, wx_min, wx_max);
                                    if (wx_max > ub_sh_rig_f[0] && wx_min < ub_sh_rig_f[1]) {
                                        VMul4(w_b1, t_dy, ts_bt);
                                        VAdds4(w_b1, w_b1, cam.eye[1]);
                                        float wy_min, wy_max;
                                        vec_min_max_256(w_b1, sf.red, wy_min, wy_max);
                                        if (wy_max > ub_sh_rig_f[2] && wy_min < ub_sh_rig_f[3]) {
                                            const auto& sh_atten = sf.v[3];
                                            VDup4(sh_atten, 1.0f);
                                            bool any_link = false;
                                            for (int32_t i = 0; i < sh_rig_cnt; ++i) {
                                                const int32_t base = 6 + i * 7;
                                                const float sl_tx  = ub_sh_rig_f[base + 0];
                                                const float sl_ty  = ub_sh_rig_f[base + 1];
                                                const float sl_tz  = ub_sh_rig_f[base + 2];
                                                if (wz_max <= sl_tz - 18.0f || wz_min >= sl_tz + 18.0f) continue;
                                                if (wx_max <= sl_tx - 140.0f || wx_min >= sl_tx + 140.0f) continue;
                                                if (wy_max <= sl_ty - 140.0f || wy_min >= sl_ty + 140.0f) continue;
                                                any_link = true;

                                                const float sl_m00 = ub_sh_rig_f[base + 3];
                                                const float sl_m01 = ub_sh_rig_f[base + 4];
                                                const float sl_m10 = ub_sh_rig_f[base + 5];
                                                const float sl_m11 = ub_sh_rig_f[base + 6];

                                                VAdds4(sf.v[4], w_b4, -sl_tz);
                                                VAbs4(sf.v[4], sf.v[4]);

                                                VAdds4(sf.v[5], w_b0, -sl_tx);
                                                VAdds4(sf.v[6], w_b1, -sl_ty);

                                                VMuls4(sf.v[7], sf.v[5], sl_m00);
                                                VMuls4(sf.v[8], sf.v[6], sl_m01);
                                                VAdd4(sf.v[7], sf.v[7], sf.v[8]);

                                                VMuls4(sf.v[8],  sf.v[5], sl_m10);
                                                VMuls4(sf.v[10], sf.v[6], sl_m11);
                                                VAdd4(sf.v[8], sf.v[8], sf.v[10]);

                                                VAdds4(sf.v[7], sf.v[7], -6.0f);
                                                VAbs4(sf.v[7], sf.v[7]);
                                                VAdds4(sf.v[7], sf.v[7], -19.0f);
                                                VMaxs4(sf.v[7], sf.v[7], 0.0f);
                                                VMuls4(sf.v[7], sf.v[7], 0.05f);

                                                VAdds4(sf.v[8], sf.v[8], -5.0f);
                                                VAbs4(sf.v[8], sf.v[8]);
                                                VAdds4(sf.v[8], sf.v[8], -91.0f);
                                                VMaxs4(sf.v[8], sf.v[8], 0.0f);
                                                VMuls4(sf.v[8], sf.v[8], 0.05f);

                                                VMul4(sf.v[7], sf.v[7], sf.v[7]);
                                                VMul4(sf.v[8], sf.v[8], sf.v[8]);
                                                VAdd4(sf.v[7], sf.v[7], sf.v[8]);

                                                VMins4(sf.v[8], sf.v[7], 10.0f);
                                                VMuls4(sf.v[8], sf.v[8], -1.7f);
                                                VExp4(sf.v[8], sf.v[8]);
                                                VMuls4(sf.v[8], sf.v[8], -0.36f);
                                                VAdds4(sf.v[8], sf.v[8], 1.0f);

                                                VCmpSSelBC1_4(sf, sf.v[10], sf.v[7],  2.2f, sf.v[12], AscendC::CMPMODE::LT, sf.v[8],  sf.c_one_64);
                                                VCmpSSelBC1_4(sf, sf.v[11], sf.v[4], 18.0f, sf.v[12], AscendC::CMPMODE::LT, sf.v[10], sf.c_one_64);
                                                VMul4(sh_atten, sh_atten, sf.v[11]);
                                            }
                                            if (any_link) {
                                                VMuls4(sf.v[5], sh_atten, 0.97f);
                                                VAdds4(sf.v[5], sf.v[5], 0.03f);
                                                AscendC::Duplicate<float, false>(sf.v[7], 2200.0f, 64ull, 1, 1, 8);
                                                VCmpBC1_4(sf, best_z, sf.v[7], AscendC::CMPMODE::LT);
                                                VSelBC1_4(sf.v[4], sh_atten, sf.c_one_64);
                                                VSelBC1_4(sf.v[6], sf.v[5],  sf.c_one_64);

                                                VMul4(ts_ar, ts_ar, sf.v[4]);
                                                VMul4(ts_ag, ts_ag, sf.v[4]);
                                                VMul4(ts_ab, ts_ab, sf.v[6]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (has_dyn) {
                        __gm__ float* cam_pv_gm_f = pv_all_gm_f + size_t(cam_i) * size_t(V) * 8u;
                        if (cam_i != active_dyn_cam_i) {
                            active_dyn_cam_i = cam_i;
                            // `ub_link_mat_f` uses `w_b0 + w_b1` (5120..6655) — `best_z` is in `w_b2` (4096..5119)!
                            project_and_shade_verts_simd(
                                V, L, W, H, exp_scale, cam,
                                v_pos, v_nrm, v_col, v_link, poses,
                                link_mat_dr, world_light_dr,
                                ub_pv_f, cam_pv_gm_f, use_ub_pv, ub_link_mat_f, sf
                            );
                            prefilter_cam_triangles_v2(
                                T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,
                                ub_vis_tid_u16, ub_vis_bbox, vis_cnt, use_ymask_rows
                            );
                        }

                        if (vis_cnt > 0) {
                            uint16_t loc_tile_tri_ids[256];
                            int32_t tile_tri_cnt = 0;
                            if (use_ymask_rows) {
                                // Row-level ymask filter: scan vis list once per row (not per tile),
                                // then per tile only scan the row subset by x-span. Preserves original
                                // tid order => bit-identical rasterization.
                                if (cam_i != cached_row_list_cam || ty != cached_row_list_ty) {
                                    cached_row_list_cam = cam_i;
                                    cached_row_list_ty = ty;
                                    const uint32_t rbit = 1u << static_cast<uint32_t>(ty);
                                    int32_t cnt = 0;
                                    for (int32_t vi = 0; vi < vis_cnt; ++vi) {
                                        const uint32_t meta = ub_vis_bbox[vi];
                                        if ((meta & 0xFFFFu) & rbit) {
                                            row_scratch_tid[cnt] = ub_vis_tid_u16[vi];
                                            row_scratch_xs[cnt] = static_cast<uint16_t>((meta >> 16) & 0xFFFFu);
                                            ++cnt;
                                        }
                                    }
                                    row_list_cnt = cnt;
                                }
                                for (int32_t ri = 0; ri < row_list_cnt; ++ri) {
                                    const uint16_t xs = row_scratch_xs[ri];
                                    const int32_t tx0 = static_cast<int32_t>(xs & 0xFFu);
                                    const int32_t tx1 = static_cast<int32_t>((xs >> 8u) & 0xFFu);
                                    if (tx >= tx0 && tx <= tx1) {
                                        if (tile_tri_cnt < 256) {
                                            loc_tile_tri_ids[tile_tri_cnt++] = row_scratch_tid[ri];
                                        }
                                    }
                                }
                            } else {
                                for (int32_t vi = 0; vi < vis_cnt; ++vi) {
                                    uint32_t bb = ub_vis_bbox[vi];
                                    int32_t tx0 = static_cast<int32_t>(bb & 0xFFu);
                                    int32_t tx1 = static_cast<int32_t>((bb >> 8) & 0xFFu);
                                    int32_t ty0 = static_cast<int32_t>((bb >> 16) & 0xFFu);
                                    int32_t ty1 = static_cast<int32_t>((bb >> 24) & 0xFFu);
                                    if (tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1) {
                                        if (tile_tri_cnt < 256) {
                                            loc_tile_tri_ids[tile_tri_cnt++] = ub_vis_tid_u16[vi];
                                        }
                                    }
                                }
                            }
                            if (tile_tri_cnt > 0) {
                                const auto& v_sx = w_b0;
                                const auto& v_sy = w_b4;
                                VAdds4(v_sx, sf.lx_base, static_cast<float>(px_start));
                                VAdds4(v_sy, sf.ly_base, static_cast<float>(py_start));

                                rasterize_tile_triangles_256(
                                    tile_tri_cnt, loc_tile_tri_ids,
                                    tris, ub_pv_f, cam_pv_gm_f, use_ub_pv, px_start, py_start,
                                    v_sx, v_sy, best_z, ts_ar, ts_ag, ts_ab, best_mat, sf
                                );

                                if (has_oak_verts) {
                                    apply_oak_material_tile_256(
                                        px_start, py_start, tile_w, tile_h, W, H, L, cam.world_idx, cam, poses,
                                        world_table_dr,
                                        best_z, best_mat, ts_ar, ts_ag, ts_ab, sf
                                    );
                                }
                            }
                        }
                    }

                    write_tile_output_256(
                        mode, cam_i, px_start, py_start, tile_w, tile_h, W, H,
                        ts_ar, ts_ag, ts_ab, best_z, ub_out_f16, out_frames_gm, sf, out_mte3_pending
                    );
                }
            }
        }
    }

    if (out_mte3_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        out_mte3_pending = false;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci(static_cast<__gm__ void*>(out_frames_gm),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));
}

extern "C" void ascend_launch_lightfield_internal(
    uint32_t block_dim,
    void* stream,
    uint8_t* params_gm,
    uint8_t* v_pos_gm,
    uint8_t* v_nrm_gm,
    uint8_t* v_col_gm,
    uint8_t* v_link_gm,
    uint8_t* tris_gm,
    uint8_t* probes_pos_gm,
    uint8_t* probes_rgb_gm,
    uint8_t* probes_rad_gm,
    uint8_t* poses_gm,
    uint8_t* cam_deg_gm,
    uint8_t* pv_scratch_gm,
    uint8_t* tile_ws_gm,
    uint8_t* out_frames_gm
) {
    k_ascend_render_lightfield<<<block_dim, nullptr, stream>>>(
        params_gm, v_pos_gm, v_nrm_gm, v_col_gm, v_link_gm, tris_gm,
        probes_pos_gm, probes_rgb_gm, probes_rad_gm, poses_gm, cam_deg_gm,
        pv_scratch_gm, tile_ws_gm, out_frames_gm
    );
}
