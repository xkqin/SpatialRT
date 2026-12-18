// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Host AscendCL C-ABI Wrapper & Async Ring-Buffered Parameter Dispatcher for SpatialRT Ascend 910B/C

#include "splitspace_ascend910b.h"
#include "acl/acl.h"

#include <atomic>
#include <mutex>

extern "C" void ascend_launch_lightfield_internal(
    uint32_t block_dim, void* stream,
    uint8_t* params_gm, uint8_t* v_pos_gm, uint8_t* v_nrm_gm, uint8_t* v_col_gm,
    uint8_t* v_link_gm, uint8_t* tris_gm, uint8_t* probes_pos_gm, uint8_t* probes_rgb_gm,
    uint8_t* probes_rad_gm, uint8_t* poses_gm, uint8_t* cam_deg_gm, uint8_t* pv_scratch_gm,
    uint8_t* tile_ws_gm, uint8_t* out_frames_gm
);

extern "C" void ascend_launch_gbuffer_internal(
    uint32_t block_dim, void* stream,
    uint8_t* params_gm, uint8_t* v_pos_gm, uint8_t* v_nrm_gm, uint8_t* v_col_gm,
    uint8_t* v_link_gm, uint8_t* tris_gm, uint8_t* bg_rgb_gm, uint8_t* bg_depth_gm,
    uint8_t* bg_indices_gm, uint8_t* poses_gm, uint8_t* cam_deg_gm, uint8_t* pv_scratch_gm,
    uint8_t* out_frames_gm
);

namespace {

constexpr uint32_t DEFAULT_AIV_CORES = 48;
constexpr size_t PARAM_RING_SLOTS = 256;
// 48 AIV cores * 256 batch tiles * 7 * 256 floats * 4 B = 84.0 MiB O(1) L2-resident tile workspace
constexpr size_t TILE_WS_TOTAL_BYTES = size_t(DEFAULT_AIV_CORES) * 256u * 1792u * sizeof(float);

std::mutex g_init_mtx;
bool g_acl_inited = false;
uint8_t* g_param_ring_dev = nullptr;
uint8_t* g_dummy_zero_dev = nullptr;
uint8_t* g_tile_ws_dev = nullptr;
aclrtStream g_default_stream = nullptr;
std::atomic<uint64_t> g_ring_counter{0};

int ensure_param_ring(aclrtStream& io_stream) {
    if (g_param_ring_dev == nullptr) {
        std::lock_guard<std::mutex> lk(g_init_mtx);
        if (g_param_ring_dev == nullptr) {
            void* p = nullptr;
            aclError err = aclrtMalloc(&p, PARAM_RING_SLOTS * sizeof(SpatialRTAscendParams), ACL_MEM_MALLOC_HUGE_FIRST);
            if (err != ACL_SUCCESS) return int(err);
            g_param_ring_dev = reinterpret_cast<uint8_t*>(p);

            void* z = nullptr;
            err = aclrtMalloc(&z, 4096, ACL_MEM_MALLOC_HUGE_FIRST);
            if (err != ACL_SUCCESS) return int(err);
            aclrtMemset(z, 4096, 0, 4096);
            g_dummy_zero_dev = reinterpret_cast<uint8_t*>(z);

            void* ws = nullptr;
            err = aclrtMalloc(&ws, TILE_WS_TOTAL_BYTES, ACL_MEM_MALLOC_HUGE_FIRST);
            if (err != ACL_SUCCESS) return int(err);
            g_tile_ws_dev = reinterpret_cast<uint8_t*>(ws);
        }
    }
    if (io_stream == nullptr) {
        if (g_default_stream == nullptr) {
            std::lock_guard<std::mutex> lk(g_init_mtx);
            if (g_default_stream == nullptr) {
                aclError err = aclrtCreateStream(&g_default_stream);
                if (err != ACL_SUCCESS) return int(err);
            }
        }
        io_stream = g_default_stream;
    }
    return 0;
}

inline uint8_t* nz_ptr(const void* p) {
    return p ? const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(p)) : g_dummy_zero_dev;
}

}  // namespace

SPATIALRT_ASCEND_API int spatialrt_ascend_kernel_version() {
    return 0x000300;
}

SPATIALRT_ASCEND_API int spatialrt_ascend_init(int device_id) {
    std::lock_guard<std::mutex> lk(g_init_mtx);
    if (!g_acl_inited) {
        aclError err = aclInit(nullptr);
        // Ignore ACL_ERROR_REPEAT_INITIALIZE (100002) when torch_npu already initialized ACL
        if (err != ACL_SUCCESS && err != 100002) {
            return int(err);
        }
        g_acl_inited = true;
    }
    aclError derr = aclrtSetDevice(device_id);
    return int(derr);
}

SPATIALRT_ASCEND_API const char* spatialrt_ascend_soc_name() {
    const char* name = aclrtGetSocName();
    return name ? name : "Ascend910B";
}

SPATIALRT_ASCEND_API int spatialrt_ascend_malloc(void** dev_ptr, size_t size_bytes) {
    size_t aligned = ((size_bytes < 64 ? 64 : size_bytes) + 63u) & ~size_t(63u);
    return int(aclrtMalloc(dev_ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_free(void* dev_ptr) {
    if (!dev_ptr) return 0;
    return int(aclrtFree(dev_ptr));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_memcpy_h2d(void* dst_dev, const void* src_host, size_t size_bytes) {
    if (size_bytes == 0) return 0;
    return int(aclrtMemcpy(dst_dev, size_bytes, src_host, size_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_memcpy_d2h(void* dst_host, const void* src_dev, size_t size_bytes) {
    if (size_bytes == 0) return 0;
    return int(aclrtMemcpy(dst_host, size_bytes, src_dev, size_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_stream_create(void** out_stream) {
    aclrtStream s = nullptr;
    aclError err = aclrtCreateStream(&s);
    *out_stream = reinterpret_cast<void*>(s);
    return int(err);
}

SPATIALRT_ASCEND_API int spatialrt_ascend_stream_sync(void* stream) {
    aclrtStream s = stream ? reinterpret_cast<aclrtStream>(stream) : g_default_stream;
    if (!s) return 0;
    return int(aclrtSynchronizeStream(s));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_stream_destroy(void* stream) {
    if (!stream) return 0;
    return int(aclrtDestroyStream(reinterpret_cast<aclrtStream>(stream)));
}

SPATIALRT_ASCEND_API int spatialrt_ascend_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return int(aclrtGetMemInfo(ACL_HBM_MEM, free_bytes, total_bytes));
}

static int render_lightfield_impl(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int32_t* v_link,
    const int32_t* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const float* poses,
    const float* cam_deg,
    SpatialRTAscendCam* /*cam_scratch*/,
    SpatialRTAscendProjVert* pv_scratch,
    int32_t* /*tile_counts_scratch*/,
    int32_t* /*tile_lists_scratch*/,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    const float* cam_intrinsics,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    void* stream_ptr
) {
    // Fail-closed argument validation BEFORE device allocation / stream query / kernel launch.
    // Author L1 contract #3: out-of-range requests must be rejected with no allocation and no
    // output-buffer modification. Hard caps: P<=42, V<=296, T<=528 (Mode B), L>=0, valid dims.
    if (N_cams <= 0 || N_cams > 65535 || W <= 0 || H <= 0 || P <= 0 || S <= 0 ||
        V < 0 || T < 0 || L < 0 || V > 296 || T > 528 || P > 42) {
        return -1;
    }
    if (mode != 0 && mode != 1) return -1;
    if (!out_frames || !probes_pos_cm || !probes_rgb || !probes_rad_cm || !cam_deg) return -1;
    if (V > 0 && (!v_pos || !v_nrm || !v_col || !v_link || !tris || !poses)) return -1;

    aclrtStream stream = reinterpret_cast<aclrtStream>(stream_ptr);
    int rc = ensure_param_ring(stream);
    if (rc != 0) return rc;

    const int32_t tiles_x = (W + SPATIALRT_ASCEND_TILE_SZ - 1) / SPATIALRT_ASCEND_TILE_SZ;
    const int32_t tiles_y = (H + SPATIALRT_ASCEND_TILE_SZ - 1) / SPATIALRT_ASCEND_TILE_SZ;
    // Launch all AIV cores: kernel uses row/tile-chunked jobs (small N can split rows
    // into tile chunks to fill the device; idle blocks exit immediately).
    const uint32_t launch_cores = DEFAULT_AIV_CORES;

    SpatialRTAscendParams prm{};
    prm.P = P;
    prm.S = S;
    prm.N_cams = N_cams;
    prm.V = V;
    prm.T = T;
    prm.L = L;
    prm.W = W;
    prm.H = H;
    prm.tiles_x = tiles_x;
    prm.tiles_y = tiles_y;
    prm.shadow_mode = shadow_mode;
    prm.mode = mode;
    prm.cams_per_world = (cams_per_world > 1) ? cams_per_world : 1;
    prm.aiv_cores = int32_t(launch_cores);
    prm.fov_deg = fov_deg;
    prm.exp_scale = exp_scale;
    prm.cam_intrinsics_addr = cam_intrinsics ? reinterpret_cast<uint64_t>(cam_intrinsics) : 0ull;
    prm.link_mat_dr_addr = link_mat_dr ? reinterpret_cast<uint64_t>(link_mat_dr) : 0ull;
    prm.world_light_dr_addr = world_light_dr ? reinterpret_cast<uint64_t>(world_light_dr) : 0ull;
    prm.world_table_dr_addr = world_table_dr ? reinterpret_cast<uint64_t>(world_table_dr) : 0ull;

    uint64_t slot = g_ring_counter.fetch_add(1, std::memory_order_relaxed) % PARAM_RING_SLOTS;
    uint8_t* d_prm = g_param_ring_dev + slot * sizeof(SpatialRTAscendParams);
    aclError err = aclrtMemcpyAsync(d_prm, sizeof(prm), &prm, sizeof(prm), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return int(err);

    ascend_launch_lightfield_internal(
        launch_cores,
        reinterpret_cast<void*>(stream),
        d_prm,
        nz_ptr(v_pos),
        nz_ptr(v_nrm),
        nz_ptr(v_col),
        nz_ptr(v_link),
        nz_ptr(tris),
        nz_ptr(probes_pos_cm),
        nz_ptr(probes_rgb),
        nz_ptr(probes_rad_cm),
        nz_ptr(poses),
        nz_ptr(cam_deg),
        nz_ptr(pv_scratch),
        g_tile_ws_dev,
        nz_ptr(out_frames)
    );

    if (stream_ptr == nullptr) {
        return int(aclrtSynchronizeStream(stream));
    }
    return 0;
}

SPATIALRT_ASCEND_API int spatialrt_ascend_render_lightfield_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int32_t* v_link,
    const int32_t* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const float* poses,
    const float* cam_deg,
    SpatialRTAscendCam* cam_scratch,
    SpatialRTAscendProjVert* pv_scratch,
    int32_t* tile_counts_scratch,
    int32_t* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
) {
    return render_lightfield_impl(
        v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
        poses, cam_deg, cam_scratch, pv_scratch, tile_counts_scratch, tile_lists_scratch,
        out_frames, P, S, N_cams, V, T, L, W, H, fov_deg, exp_scale, shadow_mode, mode,
        cams_per_world, nullptr, nullptr, nullptr, nullptr, stream_ptr
    );
}

SPATIALRT_ASCEND_API int spatialrt_ascend_render_lightfield_batch_dr(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int32_t* v_link,
    const int32_t* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const float* poses,
    const float* cam_deg,
    SpatialRTAscendCam* cam_scratch,
    SpatialRTAscendProjVert* pv_scratch,
    int32_t* tile_counts_scratch,
    int32_t* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    const float* cam_intrinsics,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    void* stream_ptr
) {
    return render_lightfield_impl(
        v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
        poses, cam_deg, cam_scratch, pv_scratch, tile_counts_scratch, tile_lists_scratch,
        out_frames, P, S, N_cams, V, T, L, W, H, fov_deg, exp_scale, shadow_mode, mode,
        cams_per_world, cam_intrinsics, link_mat_dr, world_light_dr, world_table_dr, stream_ptr
    );
}

SPATIALRT_ASCEND_API int spatialrt_ascend_render_gbuffer_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int32_t* v_link,
    const int32_t* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int32_t* bg_indices,
    SpatialRTAscendCam* /*cam_scratch*/,
    SpatialRTAscendProjVert* pv_scratch,
    int32_t* /*tile_counts_scratch*/,
    int32_t* /*tile_lists_scratch*/,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
) {
    // Fail-closed argument validation BEFORE device allocation / stream query / kernel launch.
    // Hard caps: Mode A G-buffer V<=1024, T<=1024.
    if (N_cams <= 0 || N_cams > 65535 || W <= 0 || H <= 0 || V < 0 || T < 0 || L < 0 || V > 1024 || T > 1024) {
        return -1;
    }
    if (mode != 0 && mode != 1) return -1;
    if (!out_frames || !bg_rgb || !bg_depth_cm || !cam_deg) return -1;
    if (V > 0 && (!v_pos || !v_nrm || !v_col || !v_link || !tris || !poses)) return -1;

    aclrtStream stream = reinterpret_cast<aclrtStream>(stream_ptr);
    int rc = ensure_param_ring(stream);
    if (rc != 0) return rc;

    const int32_t tiles_x = (W + SPATIALRT_ASCEND_TILE_SZ - 1) / SPATIALRT_ASCEND_TILE_SZ;
    const int32_t tiles_y = (H + SPATIALRT_ASCEND_TILE_SZ - 1) / SPATIALRT_ASCEND_TILE_SZ;
    const size_t total_strips = size_t(N_cams) * size_t(tiles_y);
    const uint32_t launch_cores = (total_strips < DEFAULT_AIV_CORES) ? uint32_t(total_strips) : DEFAULT_AIV_CORES;

    SpatialRTAscendParams prm{};
    prm.P = 0;
    prm.S = 0;
    prm.N_cams = N_cams;
    prm.V = V;
    prm.T = T;
    prm.L = L;
    prm.W = W;
    prm.H = H;
    prm.tiles_x = tiles_x;
    prm.tiles_y = tiles_y;
    prm.shadow_mode = 0;
    prm.mode = mode;
    prm.cams_per_world = (cams_per_world > 1) ? cams_per_world : 1;
    prm.aiv_cores = int32_t(launch_cores);
    prm.fov_deg = fov_deg;
    prm.exp_scale = exp_scale;

    uint64_t slot = g_ring_counter.fetch_add(1, std::memory_order_relaxed) % PARAM_RING_SLOTS;
    uint8_t* d_prm = g_param_ring_dev + slot * sizeof(SpatialRTAscendParams);
    aclError err = aclrtMemcpyAsync(d_prm, sizeof(prm), &prm, sizeof(prm), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) return int(err);

    ascend_launch_gbuffer_internal(
        launch_cores,
        reinterpret_cast<void*>(stream),
        d_prm,
        nz_ptr(v_pos),
        nz_ptr(v_nrm),
        nz_ptr(v_col),
        nz_ptr(v_link),
        nz_ptr(tris),
        nz_ptr(bg_rgb),
        nz_ptr(bg_depth_cm),
        bg_indices ? nz_ptr(bg_indices) : g_dummy_zero_dev,
        nz_ptr(poses),
        nz_ptr(cam_deg),
        nz_ptr(pv_scratch),
        nz_ptr(out_frames)
    );

    if (stream_ptr == nullptr) {
        return int(aclrtSynchronizeStream(stream));
    }
    return 0;
}
