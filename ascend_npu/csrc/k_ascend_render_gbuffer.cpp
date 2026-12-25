// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Mode A Ascend C Kernel (v3.0 Extreme-Throughput Engine — Co-Architected with Gemini 4 Carbon):
//  - Row-Grained Job Scheduling + UB-Staged `PIPE_V` SIMD Vertex Transform/PBR/ACES Shader
//  - Full-Strip Contiguous MTE2 G-Buffer Depth & RGB Burst (ZERO `16 x 64B` row loop, ZERO `PipeBarrier<PIPE_ALL>()`)
//  - Y-Bitmask Row-Filtered Triangle Shortlists (up to 1,024 tris/row, zero truncation!) + 4-Caster Shadow AABB Early-Out

#include "splitspace_ascend910b_vec_v2.h"

namespace {
using namespace spatialrt_ascend_dev;
using namespace spatialrt_ascend_v2;

constexpr int32_t GB_MAX_UB_VERTS     = 1024; // 32,768 B in UB
constexpr int32_t GB_MAX_UB_VIS_TRIS  = 1024; // Zero truncation up to 1,024 visible triangles per camera/row/tile!
constexpr int32_t GB_MAX_STRIP_W      = 256;  // Full-strip MTE2 burst up to 256px wide (16 KB depth + 12 KB RGB)
constexpr int32_t GB_TILEIDX_CAP      = 4096; //  8,192 B per-cam tile-partition index in UB (r3 L-F)
constexpr int32_t GB_TILEIDX_MAX_TPC  = 256;   // tile buckets only when tiles_per_cam <= 256 (stack offsets)

__aicore__ inline void prefilter_cam_triangles_ymask_gb(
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
    __ubuf__ uint16_t* ub_vis_xspan,
    __ubuf__ uint32_t* ub_vis_ymask,
    int32_t& out_vis_cnt,
    __ubuf__ uint16_t* ub_vis_yspan = nullptr,
    uint16_t* tile_cnt = nullptr,
    int32_t* out_mem_total = nullptr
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

        uint16_t tx0 = static_cast<uint16_t>(asc_imax(0, static_cast<int32_t>(asc_floorf(min_x)) / SPATIALRT_ASCEND_TILE_SZ));
        uint16_t tx1 = static_cast<uint16_t>(asc_imin(tiles_x - 1, static_cast<int32_t>(asc_floorf(max_x)) / SPATIALRT_ASCEND_TILE_SZ));
        int32_t ty0  = asc_imax(0, static_cast<int32_t>(asc_floorf(min_y)) / SPATIALRT_ASCEND_TILE_SZ);
        int32_t ty1  = asc_imin(tiles_y - 1, static_cast<int32_t>(asc_floorf(max_y)) / SPATIALRT_ASCEND_TILE_SZ);

        uint32_t ymask = 0u;
        if (ty0 < 32) {
            int32_t hi = asc_imin(ty1, 31);
            uint32_t hi_mask = (hi == 31) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(hi + 1)) - 1u);
            uint32_t lo_mask = (1u << static_cast<uint32_t>(ty0)) - 1u;
            ymask = hi_mask ^ lo_mask;
        }

        if (cnt < GB_MAX_UB_VIS_TRIS) {
            // r3 L-E/L-F: xspan = tx0|dtx<<8, yspan = ty0|dty<<8 (span re-derivation
            // without ctz/clz over ymask)
            ub_vis_tid[cnt]   = tid;
            ub_vis_xspan[cnt] = static_cast<uint16_t>((tx0 & 0xFFu) | (((tx1 - tx0) & 0xFFu) << 8u));
            ub_vis_ymask[cnt] = ymask;
            if (ub_vis_yspan != nullptr) {
                ub_vis_yspan[cnt] = static_cast<uint16_t>((ty0 & 0xFFu) | (((ty1 - ty0) & 0xFFu) << 8u));
            }
            if (tile_cnt != nullptr) {
                // r3 L-F counting: exact tile-span membership (same predicate the
                // legacy row+tile scans apply, so bucket slices reproduce the same
                // short lists in the same ascending-vis order)
                for (int32_t cty = ty0; cty <= ty1; ++cty) {
                    const int32_t base = cty * tiles_x;
                    for (int32_t ctx = tx0; ctx <= tx1; ++ctx) ++tile_cnt[base + ctx];
                }
                if (out_mem_total != nullptr) *out_mem_total += (ty1 - ty0 + 1) * (tx1 - tx0 + 1);
            }
            ++cnt;
        }
    }
    out_vis_cnt = cnt;
}

}  // namespace

extern "C" __global__ __aicore__ void k_ascend_render_gbuffer(
    __gm__ uint8_t* params_gm,
    __gm__ uint8_t* v_pos_gm,
    __gm__ uint8_t* v_nrm_gm,
    __gm__ uint8_t* v_col_gm,
    __gm__ uint8_t* v_link_gm,
    __gm__ uint8_t* tris_gm,
    __gm__ uint8_t* bg_rgb_gm,
    __gm__ uint8_t* bg_depth_gm,
    __gm__ uint8_t* bg_indices_gm,
    __gm__ uint8_t* poses_gm,
    __gm__ uint8_t* cam_deg_gm,
    __gm__ uint8_t* pv_scratch_gm,
    __gm__ uint8_t* out_frames_gm
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    dcci(static_cast<__gm__ void*>(params_gm),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));

    // UB SRAM Layout: 25,952 + 40,960 + 32,768 + 22,016 + 8,192 + 2,048 = 131,936 B (<184 KB TMP_UB_OFFSET)
    // Scalar stack: tile_cnt_s/tile_off/tile_cur add ~2.5 KB; still well inside the configured 32 KB stack.
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_vec;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_tile;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_pv;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_vis;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_tileidx; // r3 L-F per-cam tile partition
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_yspan;   // r3 L-F per-vis ty0|dty<<8

    pipe.InitBuffer(buf_vec,  VEC_SCRATCH_BYTES);
    pipe.InitBuffer(buf_tile, 40960);
    pipe.InitBuffer(buf_pv,   GB_MAX_UB_VERTS * 32);
    pipe.InitBuffer(buf_vis,  22016);
    // r3 L-F: replaced 5,120 B buf_tris with +8,192 + 2,048 B -> UB total 131,936 B < 184 KB TMP_UB_OFFSET
    pipe.InitBuffer(buf_tileidx, GB_TILEIDX_CAP * 2);
    pipe.InitBuffer(buf_yspan,   GB_MAX_UB_VIS_TRIS * 2);

    VecScratchFile sf;
    sf.init(buf_vec);

    AscendC::LocalTensor<float> best_r         = buf_tile.GetWithOffset<float>(VEC_N, 0);
    AscendC::LocalTensor<float> best_g         = buf_tile.GetWithOffset<float>(VEC_N, 1024);
    AscendC::LocalTensor<float> best_b         = buf_tile.GetWithOffset<float>(VEC_N, 2048);
    AscendC::LocalTensor<float> best_z         = buf_tile.GetWithOffset<float>(VEC_N, 3072);
    AscendC::LocalTensor<float> best_mat       = buf_tile.GetWithOffset<float>(VEC_N, 4096);
    AscendC::LocalTensor<float> v_sx           = buf_tile.GetWithOffset<float>(VEC_N, 5120);
    AscendC::LocalTensor<float> v_sy           = buf_tile.GetWithOffset<float>(VEC_N, 6144);
    AscendC::LocalTensor<half> ub_out_f16      = buf_tile.GetWithOffset<half>(1024, 7168);
    AscendC::LocalTensor<int32_t> idx_base_w   = buf_tile.GetWithOffset<int32_t>(VEC_N, 9216);
    AscendC::LocalTensor<int32_t> idx_tile     = buf_tile.GetWithOffset<int32_t>(VEC_N, 10240);
    AscendC::LocalTensor<uint32_t> off_dep     = buf_tile.GetWithOffset<uint32_t>(VEC_N, 11264);
    AscendC::LocalTensor<float> ub_strip_dep   = buf_tile.GetWithOffset<float>(16 * GB_MAX_STRIP_W, 12288); // 16,384 B (12288..28671)
    AscendC::LocalTensor<uint8_t> ub_strip_rgb = buf_tile.GetWithOffset<uint8_t>(12288, 28672);             // 12,288 B (28672..40959)

    __ubuf__ float* ub_pv_f           = reinterpret_cast<__ubuf__ float*>(buf_pv.Get<uint8_t>().GetPhyAddr());
    uint64_t vis_phy                  = buf_vis.Get<uint8_t>().GetPhyAddr();
    __ubuf__ int32_t* ub_vis_tid      = reinterpret_cast<__ubuf__ int32_t*>(vis_phy +     0u); //  4,096 B (0..4095)
    __ubuf__ uint16_t* ub_vis_xspan   = reinterpret_cast<__ubuf__ uint16_t*>(vis_phy + 4096u); //  2,048 B (4096..6143)
    __ubuf__ uint32_t* ub_vis_ymask   = reinterpret_cast<__ubuf__ uint32_t*>(vis_phy + 6144u); //  4,096 B (6144..10239)
    __ubuf__ int32_t* ub_row_tid      = reinterpret_cast<__ubuf__ int32_t*>(vis_phy + 10240u); //  4,096 B (10240..14335)
    __ubuf__ uint16_t* ub_row_xspan   = reinterpret_cast<__ubuf__ uint16_t*>(vis_phy + 14336u);//  2,048 B (14336..16383)
    __ubuf__ int32_t* ub_tile_tri_ids = reinterpret_cast<__ubuf__ int32_t*>(vis_phy + 16384u); //  4,096 B (16384..20479)
    __ubuf__ float* ub_link_mat_f     = reinterpret_cast<__ubuf__ float*>(vis_phy + 20480u);   //  1,536 B (20480..22015)
    __ubuf__ uint16_t* ub_tileidx     = reinterpret_cast<__ubuf__ uint16_t*>(buf_tileidx.Get<uint8_t>().GetPhyAddr()); // r3 L-F
    __ubuf__ uint16_t* ub_vis_yspan   = reinterpret_cast<__ubuf__ uint16_t*>(buf_yspan.Get<uint8_t>().GetPhyAddr());   // r3 L-F

    __gm__ const SpatialRTAscendParams* prm = reinterpret_cast<__gm__ const SpatialRTAscendParams*>(params_gm);
    const int32_t N_cams = prm->N_cams;
    const int32_t V = prm->V;
    const int32_t T = prm->T;
    const int32_t L = prm->L;
    const int32_t W = prm->W;
    const int32_t H = prm->H;
    const int32_t tiles_x = prm->tiles_x;
    const int32_t tiles_y = prm->tiles_y;
    const int32_t mode = prm->mode;
    const int32_t cams_per_world = prm->cams_per_world;
    const float fov_deg = prm->fov_deg;
    const float exp_scale = prm->exp_scale;

    for (uint32_t i = 0; i < VEC_N; ++i) {
        uint32_t ly = i >> 4u;
        uint32_t lx = i & 15u;
        idx_base_w.SetValue(i, static_cast<int32_t>(ly * static_cast<uint32_t>(W) + lx));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    __gm__ const float* v_pos = reinterpret_cast<__gm__ const float*>(v_pos_gm);
    __gm__ const float* v_nrm = reinterpret_cast<__gm__ const float*>(v_nrm_gm);
    __gm__ const float* v_col = reinterpret_cast<__gm__ const float*>(v_col_gm);
    __gm__ const int32_t* v_link = reinterpret_cast<__gm__ const int32_t*>(v_link_gm);
    __gm__ const int32_t* tris = reinterpret_cast<__gm__ const int32_t*>(tris_gm);
    __gm__ const uint8_t* bg_rgb = reinterpret_cast<__gm__ const uint8_t*>(bg_rgb_gm);
    __gm__ const float* bg_depth_cm = reinterpret_cast<__gm__ const float*>(bg_depth_gm);
    __gm__ const int32_t* bg_indices = reinterpret_cast<__gm__ const int32_t*>(bg_indices_gm);
    __gm__ const float* poses = reinterpret_cast<__gm__ const float*>(poses_gm);
    __gm__ const float* cam_deg = reinterpret_cast<__gm__ const float*>(cam_deg_gm);
    __gm__ float* pv_all_gm_f = reinterpret_cast<__gm__ float*>(pv_scratch_gm);

    const int32_t bidx = AscendC::GetBlockIdx();
    const int32_t bnum = AscendC::GetBlockNum();

    // Row-grained jobs (profiling ablation: bit-identical and better balanced; N64 +8%).
    const bool whole_cam_jobs = false;
    const size_t total_jobs = size_t(N_cams) * size_t(tiles_y);
    const size_t jobs_per_core = (total_jobs + size_t(bnum) - 1) / size_t(bnum);
    const size_t job_begin = size_t(bidx) * jobs_per_core;
    const size_t job_end = (job_begin + jobs_per_core < total_jobs) ? (job_begin + jobs_per_core) : total_jobs;

    int32_t cached_cam_i = -1;
    SpatialRTAscendCam cam;
    int32_t vis_cnt = 0;
    const bool has_dyn = (V > 0 && T > 0);
    bool has_oak_verts = false;
    if (has_dyn) {
        for (int32_t oi = 0; oi < V; ++oi) {
            if (v_col[oi * 4 + 3] < -1.5f) { has_oak_verts = true; break; }
        }
    }
    const bool use_ub_pv = (V <= GB_MAX_UB_VERTS);
    // r3 L-F per-cam tile partition state (full ty domain when tiles_y <= 32)
    uint16_t tile_cnt_s[GB_TILEIDX_MAX_TPC];  // counting (prefilter), stack
    int32_t tile_off[GB_TILEIDX_MAX_TPC + 1];
    int32_t tile_cur[GB_TILEIDX_MAX_TPC];
    bool tile_part = false;
    const bool fast_full_strip = (W <= GB_MAX_STRIP_W) && ((W & 7) == 0);
    const float fW = static_cast<float>(W);
    const float fH = static_cast<float>(H);
    bool out_mte3_pending = false;

    int32_t cached_sh_world = -1;
    float sh_cx[4] = {0, 0, 0, 0}, sh_cy[4] = {0, 0, 0, 0}, sh_cz[4] = {0, 0, 0, 0};
    float sh_xmin = 1e20f, sh_xmax = -1e20f, sh_ymin = 1e20f, sh_ymax = -1e20f, sh_zmin = 1e20f, sh_zmax = -1e20f;

    for (size_t job = job_begin; job < job_end; ++job) {
        const int32_t cam_i  = whole_cam_jobs ? static_cast<int32_t>(job) : static_cast<int32_t>(job / size_t(tiles_y));
        const int32_t ty_beg = whole_cam_jobs ? 0 : static_cast<int32_t>(job % size_t(tiles_y));
        const int32_t ty_end = whole_cam_jobs ? tiles_y : (ty_beg + 1);
        __gm__ float* cam_pv_gm_f = pv_all_gm_f + size_t(cam_i) * size_t(V) * 8u;

        if (cam_i != cached_cam_i) {
            cached_cam_i = cam_i;
            cam = build_camera_inline(cam_deg, bg_indices, cam_i, W, H, fov_deg, cams_per_world, nullptr);
            if (has_dyn) {
                project_and_shade_verts_simd(
                    V, L, W, H, exp_scale, cam,
                    v_pos, v_nrm, v_col, v_link, poses,
                    nullptr, nullptr,
                    ub_pv_f, cam_pv_gm_f, use_ub_pv, ub_link_mat_f, sf
                );
                // r3 L-F: tile-partition the vis list. Membership predicate is the
                // exact same (ty in [ty0,ty1]) && (tx in [tx0,tx1]) the legacy
                // row-scan + tile-scan chain applies; stable scatter by ascending
                // vis index keeps each bucket in the identical order, so bucket
                // slices ARE the legacy tile short lists -> 0-ULP.
                tile_part = false;
                const bool tile_part_ok = (tiles_y <= 32) &&
                                          (tiles_x * tiles_y <= GB_TILEIDX_MAX_TPC);
                int32_t mem_total = 0;
                if (tile_part_ok) {
                    for (int32_t tt = 0; tt < tiles_x * tiles_y; ++tt) tile_cnt_s[tt] = 0u;
                }
                prefilter_cam_triangles_ymask_gb(
                    T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,
                    ub_vis_tid, ub_vis_xspan, ub_vis_ymask, vis_cnt,
                    tile_part_ok ? ub_vis_yspan : nullptr,
                    tile_part_ok ? tile_cnt_s : nullptr,
                    &mem_total
                );
                if (tile_part_ok && vis_cnt > 0 && mem_total <= GB_TILEIDX_CAP) {
                    // prefix: counts -> starts (tile_off) + scatter cursors (tile_cur)
                    int32_t acc = 0;
                    const int32_t tpc = tiles_x * tiles_y;
                    for (int32_t tt = 0; tt < tpc; ++tt) {
                        tile_off[tt] = acc;
                        tile_cur[tt] = acc;
                        acc += static_cast<int32_t>(tile_cnt_s[tt]);
                    }
                    tile_off[tpc] = acc;  // end sentinel
                    // stable scatter (ascending vis index)
                    for (int32_t vi = 0; vi < vis_cnt; ++vi) {
                        const uint16_t xs = ub_vis_xspan[vi];
                        const uint16_t ys = ub_vis_yspan[vi];
                        const int32_t tx0 = static_cast<int32_t>(xs & 0xFFu);
                        const int32_t dtx = static_cast<int32_t>(xs >> 8u);
                        const int32_t ty0 = static_cast<int32_t>(ys & 0xFFu);
                        const int32_t dty = static_cast<int32_t>(ys >> 8u);
                        for (int32_t cty = ty0; cty <= ty0 + dty; ++cty) {
                            const int32_t base = cty * tiles_x;
                            for (int32_t ctx = tx0; ctx <= tx0 + dtx; ++ctx) {
                                // Store the triangle ID (same as legacy row path), not vis index vi.
                                ub_tileidx[tile_cur[base + ctx]++] = static_cast<uint16_t>(ub_vis_tid[vi]);
                            }
                        }
                    }
                    tile_part = true;
                }
            } else {
                vis_cnt = 0;
            }

            if (L >= 12 && cam.world_idx != cached_sh_world) {
                cached_sh_world = cam.world_idx;
                __gm__ const float* env_tf = poses + size_t(cam.world_idx) * size_t(L) * 7u;
                const int32_t caster_ids[4] = {0, 6, 8, 11};
                sh_xmin = 1e20f; sh_xmax = -1e20f;
                sh_ymin = 1e20f; sh_ymax = -1e20f;
                sh_zmin = 1e20f; sh_zmax = -1e20f;
                for (int ci = 0; ci < 4; ++ci) {
                    __gm__ const float* ctf = env_tf + size_t(caster_ids[ci]) * 7u;
                    sh_cx[ci] = ctf[0]; sh_cy[ci] = ctf[1]; sh_cz[ci] = ctf[2];
                    sh_xmin = asc_fminf(sh_xmin, sh_cx[ci] - 28.0f);
                    sh_xmax = asc_fmaxf(sh_xmax, sh_cx[ci] + 40.0f);
                    sh_ymin = asc_fminf(sh_ymin, sh_cy[ci] - 28.0f);
                    sh_ymax = asc_fmaxf(sh_ymax, sh_cy[ci] + 36.0f);
                    sh_zmin = asc_fminf(sh_zmin, sh_cz[ci] - 55.0f);
                    sh_zmax = asc_fmaxf(sh_zmax, sh_cz[ci] + 1.5f);
                }
            }
        }

        const int32_t world_i = cam.world_idx;
        const int32_t bg_i = cam.bg_idx;
        const float inv_focal = 1.0f / cam.focal;

        for (int32_t ty = ty_beg; ty < ty_end; ++ty) {
            const int32_t py_start = ty * VEC_TILE_SZ;
            const int32_t tile_h = asc_imin(VEC_TILE_SZ, H - py_start);
            const bool strip_dma_ok = fast_full_strip && (tile_h == 16);

            // One single contiguous MTE2 burst loads the entire 16 x W G-Buffer strip
            if (strip_dma_ok) {
                const size_t strip_px_off = (size_t(bg_i) * size_t(H) + size_t(py_start)) * size_t(W);
                const uint32_t dep_elems = static_cast<uint32_t>(16 * W);
                const uint32_t rgb_bytes = (static_cast<uint32_t>(16 * W * 3) + 31u) & ~31u;

                AscendC::GlobalTensor<float> gm_dep;
                gm_dep.SetGlobalBuffer(const_cast<__gm__ float*>(bg_depth_cm + strip_px_off), dep_elems);
                AscendC::GlobalTensor<uint8_t> gm_rgb;
                gm_rgb.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(bg_rgb + strip_px_off * 3u), rgb_bytes);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::DataCopy(ub_strip_dep, gm_dep, dep_elems);
                AscendC::DataCopy(ub_strip_rgb, gm_rgb, rgb_bytes);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }

            VAdds4(v_sy, sf.ly_base, static_cast<float>(py_start));

            // Pre-filter row shortlist once per `ty` strip in UB (supports up to 1,024 tris/row — zero truncation!)
            // r3 L-F: when tile_part, bucket slices replace both the row list and the
            // per-tile list — this whole stage is skipped.
            int32_t row_tri_cnt = 0;
            if (!tile_part && has_dyn && vis_cnt > 0 && ty < 32) {
                const uint32_t rbit = (1u << static_cast<uint32_t>(ty));
                for (int32_t vi = 0; vi < vis_cnt; ++vi) {
                    if ((ub_vis_ymask[vi] & rbit) != 0u) {
                        ub_row_tid[row_tri_cnt]   = ub_vis_tid[vi];
                        ub_row_xspan[row_tri_cnt] = ub_vis_xspan[vi];
                        ++row_tri_cnt;
                    }
                }
            }

            for (int32_t tx = 0; tx < tiles_x; ++tx) {
                const int32_t px_start = tx * VEC_TILE_SZ;
                const int32_t tile_w = asc_imin(VEC_TILE_SZ, W - px_start);

                VAdds4(v_sx, sf.lx_base, static_cast<float>(px_start));
                VDup4(best_mat, 0.0f);

                // 1) Extract 16x16 G-Buffer depth & RGB directly from UB strip buffer (0 HBM DMAs inside tx loop!)
                if (strip_dma_ok && tile_w == 16) {
                    VAddsI4(idx_tile, idx_base_w, px_start);
                    VShlI4(off_dep.ReinterpretCast<int32_t>(), idx_tile, 2);
                    AscendC::Gather(best_z, ub_strip_dep, off_dep, 0u, 64ull, 4, 8);

                    gather_rgb_texels_256(
                        ub_strip_rgb, idx_tile, best_r, best_g, best_b,
                        sf.v[0], sf.v[1], sf.v[2], sf.v[3], sf
                    );
                    VMuls4(best_r, best_r, 1.0f / 255.0f);
                    VMuls4(best_g, best_g, 1.0f / 255.0f);
                    VMuls4(best_b, best_b, 1.0f / 255.0f);

                    VDup4(sf.v[0], 1e9f);
                    VCmpSSel4(sf, best_z, best_z, 1.0f, sf.v[2], AscendC::CMPMODE::GT, best_z, sf.v[0]);
                } else {
                    for (int32_t ly = 0; ly < tile_h; ++ly) {
                        for (int32_t lx = 0; lx < tile_w; ++lx) {
                            const uint32_t idx = static_cast<uint32_t>(ly * 16 + lx);
                            const size_t bg_px = (size_t(bg_i) * size_t(H) + size_t(py_start + ly)) * size_t(W) + size_t(px_start + lx);
                            best_r.SetValue(idx, u8_to_f32(bg_rgb[bg_px * 3 + 0]) * (1.0f / 255.0f));
                            best_g.SetValue(idx, u8_to_f32(bg_rgb[bg_px * 3 + 1]) * (1.0f / 255.0f));
                            best_b.SetValue(idx, u8_to_f32(bg_rgb[bg_px * 3 + 2]) * (1.0f / 255.0f));
                            float dz = bg_depth_cm[bg_px];
                            best_z.SetValue(idx, (dz > 1.0f) ? dz : 1e9f);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }

                // 2) Vectorized 4-Caster Contact Shadow with World-Space AABB Early-Out
                if (L >= 12) {
                    // r5 S1: zmx never consumed -> min-only chain (0-ULP)
                    const float zmn = vec_min_only_256(best_z, sf.red);
                    if (zmn < 380.0f) {
                        VAdds4(sf.v[0], v_sx, -cam.cx);
                        VMuls4(sf.v[0], sf.v[0], inv_focal);
                        VMuls4(sf.v[1], v_sy, -1.0f);
                        VAdds4(sf.v[1], sf.v[1], cam.cy);
                        VMuls4(sf.v[1], sf.v[1], inv_focal);

                        const auto& wx = sf.v[2];
                        const auto& wy = sf.v[3];
                        const auto& wz = sf.v[4];
                        VMuls4(wx, sf.v[0], cam.right[0]);
                        VMuls4(sf.v[5], sf.v[1], cam.up[0]);
                        VAdd4(wx, wx, sf.v[5]);
                        VAdds4(wx, wx, cam.fwd[0]);
                        VMul4(wx, wx, best_z);
                        VAdds4(wx, wx, cam.eye[0]);

                        VMuls4(wy, sf.v[0], cam.right[1]);
                        VMuls4(sf.v[5], sf.v[1], cam.up[1]);
                        VAdd4(wy, wy, sf.v[5]);
                        VAdds4(wy, wy, cam.fwd[1]);
                        VMul4(wy, wy, best_z);
                        VAdds4(wy, wy, cam.eye[1]);

                        VMuls4(wz, sf.v[0], cam.right[2]);
                        VMuls4(sf.v[5], sf.v[1], cam.up[2]);
                        VAdd4(wz, wz, sf.v[5]);
                        VAdds4(wz, wz, cam.fwd[2]);
                        VMul4(wz, wz, best_z);
                        VAdds4(wz, wz, cam.eye[2]);

                        float bmin, bmax;
                        vec_min_max_256(wz, sf.red, bmin, bmax);
                        if (bmax > sh_zmin && bmin < sh_zmax) {
                            vec_min_max_256(wx, sf.red, bmin, bmax);
                            if (bmax > sh_xmin && bmin < sh_xmax) {
                                vec_min_max_256(wy, sf.red, bmin, bmax);
                                if (bmax > sh_ymin && bmin < sh_ymax) {
                                    const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
                                    const auto& sh_atten = sf.v[5];
                                    VDup4(sh_atten, 1.0f);

                                    for (int ci = 0; ci < 4; ++ci) {
                                        const float cx = sh_cx[ci], cy = sh_cy[ci], cz = sh_cz[ci];

                                        VMuls4(sf.v[6], wz, -1.0f);
                                        VAdds4(sf.v[6], sf.v[6], cz);

                                        VMaxs4(sf.v[7], sf.v[6], 0.0f);
                                        VMuls4(sf.v[8], sf.v[7], -0.22f);
                                        VAdds4(sf.v[8], sf.v[8], -cx);
                                        VAdd4(sf.v[8], wx, sf.v[8]);

                                        VMuls4(sf.v[9], sf.v[7], -0.16f);
                                        VAdds4(sf.v[9], sf.v[9], -cy);
                                        VAdd4(sf.v[9], wy, sf.v[9]);

                                        VMul4(sf.v[8], sf.v[8], sf.v[8]);
                                        VMul4(sf.v[9], sf.v[9], sf.v[9]);
                                        VAdd4(sf.v[8], sf.v[8], sf.v[9]);

                                        VMuls4(sf.v[9], sf.v[7], 0.14f);
                                        VAdds4(sf.v[9], sf.v[9], caster_rad[ci]);
                                        VMul4(sf.v[9], sf.v[9], sf.v[9]);
                                        vec_rcp_nr4(sf.v[10], sf.v[9], sf.v[11]);
                                        VMul4(sf.v[8], sf.v[8], sf.v[10]);

                                        VMins4(sf.v[9], sf.v[8], 10.0f);
                                        VMuls4(sf.v[9], sf.v[9], -1.6f);
                                        VExp4(sf.v[9], sf.v[9]);
                                        VMuls4(sf.v[9], sf.v[9], (ci == 3 ? 0.34f : 0.22f));

                                        VMuls4(sf.v[10], sf.v[7], 0.03f);
                                        VAdds4(sf.v[10], sf.v[10], 1.0f);
                                        vec_rcp_nr4(sf.v[11], sf.v[10], sf.v[13]);
                                        VMul4(sf.v[9], sf.v[9], sf.v[11]);
                                        VMuls4(sf.v[9], sf.v[9], -1.0f);
                                        VAdds4(sf.v[9], sf.v[9], 1.0f);

                                        VCmpSSelBC1_4(sf, sf.v[13], sf.v[8],  1.8f, sf.v[11], AscendC::CMPMODE::LT, sf.v[9],  sf.c_one_64);
                                        VCmpSSelBC1_4(sf, sf.v[14], sf.v[6], 55.0f, sf.v[11], AscendC::CMPMODE::LT, sf.v[13], sf.c_one_64);
                                        VCmpSSelBC1_4(sf, sf.v[15], sf.v[6], -1.5f, sf.v[11], AscendC::CMPMODE::GT, sf.v[14], sf.c_one_64);

                                        VMul4(sh_atten, sh_atten, sf.v[15]);
                                    }

                                    VMuls4(sf.v[7], sh_atten, 0.98f);
                                    VAdds4(sf.v[7], sf.v[7], 0.02f);
                                    AscendC::Duplicate<float, false>(sf.v[9], 380.0f, 64ull, 1, 1, 8);
                                    VCmpBC1_4(sf, best_z, sf.v[9], AscendC::CMPMODE::LT);
                                    VSelBC1_4(sf.v[6], sh_atten, sf.c_one_64);
                                    VSelBC1_4(sf.v[8], sf.v[7],  sf.c_one_64);

                                    VMul4(best_r, best_r, sf.v[6]);
                                    VMul4(best_g, best_g, sf.v[6]);
                                    VMul4(best_b, best_b, sf.v[8]);
                                }
                            }
                        }
                    }
                }

                // 3) Row-Filtered Vectorized Dynamic Mesh Z-Buffer Rasterization + Oak Material
                // r3 L-F: tile_part bucket slice IS the legacy short list (same
                // membership predicate, same ascending-vis order) -> rasterize reads
                // it directly, no per-tile list build.
                if (tile_part) {
                    const int32_t tt = ty * tiles_x + tx;
                    const int32_t tile_tri_cnt = tile_off[tt + 1] - tile_off[tt];
                    if (tile_tri_cnt > 0) {
                        // r4 L1: preload bypass — prof_r4 (s25/s31/s38) measured the UB staging
                        // round-trip as a net loss (build 4.55 + reload 3.4 vs direct 5.7
                        // cycles/iter) because each bucket tri is consumed exactly once.
                        // rasterize builds each tri in-loop via the identical
                        // load_pv + make_shared_tri sequence (0-ULP; same order).
                        rasterize_tile_triangles_256(
                            tile_tri_cnt, &ub_tileidx[tile_off[tt]],
                            tris, ub_pv_f, cam_pv_gm_f, use_ub_pv, px_start, py_start,
                            v_sx, v_sy, best_z, best_r, best_g, best_b, best_mat, sf
                        );

                        if (has_oak_verts) {
                            apply_oak_material_tile_256(
                                px_start, py_start, tile_w, tile_h, W, H, L, world_i, cam, poses,
                                nullptr,
                                best_z, best_mat, best_r, best_g, best_b, sf
                            );
                        }
                    }
                } else if (row_tri_cnt > 0) {
                    int32_t tile_tri_cnt = 0;
                    for (int32_t ri = 0; ri < row_tri_cnt; ++ri) {
                        uint16_t xs = ub_row_xspan[ri];
                        int32_t tx0 = static_cast<int32_t>(xs & 0xFFu);
                        // xspan is encoded as tx0 | dtx<<8 by prefilter (r3 L-E)
                        int32_t tx1 = tx0 + static_cast<int32_t>((xs >> 8u) & 0xFFu);
                        if (tx >= tx0 && tx <= tx1) {
                            ub_tile_tri_ids[tile_tri_cnt++] = ub_row_tid[ri];
                        }
                    }
                    if (tile_tri_cnt > 0) {
                        // r4 L1: preload bypass (same rationale as the tile_part site)
                        rasterize_tile_triangles_256(
                            tile_tri_cnt, ub_tile_tri_ids,
                            tris, ub_pv_f, cam_pv_gm_f, use_ub_pv, px_start, py_start,
                            v_sx, v_sy, best_z, best_r, best_g, best_b, best_mat, sf
                        );

                        if (has_oak_verts) {
                            apply_oak_material_tile_256(
                                px_start, py_start, tile_w, tile_h, W, H, L, world_i, cam, poses,
                                nullptr,
                                best_z, best_mat, best_r, best_g, best_b, sf
                            );
                        }
                    }
                } else if (has_dyn && vis_cnt > 0 && ty >= 32) {
                    int32_t tile_tri_cnt = 0;
                    for (int32_t tid = 0; tid < T; ++tid) {
                        SpatialRTAscendProjVert v0 = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 0]);
                        SpatialRTAscendProjVert v1 = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 1]);
                        SpatialRTAscendProjVert v2 = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 2]);
                        if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) continue;
                        float min_x = asc_fminf(v0.sx, asc_fminf(v1.sx, v2.sx));
                        float max_x = asc_fmaxf(v0.sx, asc_fmaxf(v1.sx, v2.sx));
                        float min_y = asc_fminf(v0.sy, asc_fminf(v1.sy, v2.sy));
                        float max_y = asc_fmaxf(v0.sy, asc_fmaxf(v1.sy, v2.sy));
                        if (max_x < static_cast<float>(px_start) || min_x >= static_cast<float>(px_start + 16) ||
                            max_y < static_cast<float>(py_start) || min_y >= static_cast<float>(py_start + 16)) continue;
                        if (tile_tri_cnt < GB_MAX_UB_VIS_TRIS) ub_tile_tri_ids[tile_tri_cnt++] = tid;
                    }
                    if (tile_tri_cnt > 0) {
                        rasterize_tile_triangles_256(
                            tile_tri_cnt, ub_tile_tri_ids,
                            tris, ub_pv_f, cam_pv_gm_f, use_ub_pv, px_start, py_start,
                            v_sx, v_sy, best_z, best_r, best_g, best_b, best_mat, sf
                        );
                        if (has_oak_verts) {
                            apply_oak_material_tile_256(
                                px_start, py_start, tile_w, tile_h, W, H, L, world_i, cam, poses,
                                nullptr,
                                best_z, best_mat, best_r, best_g, best_b, sf
                            );
                        }
                    }
                }

                // 4) Hardware Cast + Gather<half> AoS Interleave + 2D Strided Async MTE3 Tile DMA
                write_tile_output_256(
                    mode, cam_i, px_start, py_start, tile_w, tile_h, W, H,
                    best_r, best_g, best_b, best_z, ub_out_f16, out_frames_gm, sf, out_mte3_pending
                );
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

extern "C" void ascend_launch_gbuffer_internal(
    uint32_t block_dim,
    void* stream,
    uint8_t* params_gm,
    uint8_t* v_pos_gm,
    uint8_t* v_nrm_gm,
    uint8_t* v_col_gm,
    uint8_t* v_link_gm,
    uint8_t* tris_gm,
    uint8_t* bg_rgb_gm,
    uint8_t* bg_depth_gm,
    uint8_t* bg_indices_gm,
    uint8_t* poses_gm,
    uint8_t* cam_deg_gm,
    uint8_t* pv_scratch_gm,
    uint8_t* out_frames_gm
) {
    k_ascend_render_gbuffer<<<block_dim, nullptr, stream>>>(
        params_gm, v_pos_gm, v_nrm_gm, v_col_gm, v_link_gm, tris_gm,
        bg_rgb_gm, bg_depth_gm, bg_indices_gm, poses_gm, cam_deg_gm,
        pv_scratch_gm, out_frames_gm
    );
}
