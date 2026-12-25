// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone Huawei Ascend 910B / 910C (DaVinci c220 AI Vector Core) SplitSpace Operator Header
// Brand-new standalone NPU port — zero modification to original CUDA operator files.

#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #define SPATIALRT_ASCEND_API extern "C" __declspec(dllexport)
#else
  #define SPATIALRT_ASCEND_API extern "C" __attribute__((visibility("default")))
#endif

#define SPATIALRT_ASCEND_TILE_SZ 16
#define SPATIALRT_ASCEND_MAX_TILE_TRIS 4096

// NOTE: Do NOT attach alignas(16) to device value structs: DaVinci c220 AIV scalar codegen
// miscompiles 16-byte aligned struct copies by duplicating the upper 64 bits into the lower 64 bits.
struct SpatialRTAscendCam {
    float eye[3];
    float pad0;
    float fwd[3];
    float pad1;
    float right[3];
    float pad2;
    float up[3];
    float focal;
    int32_t bg_idx;
    int32_t world_idx;
    float cx;
    float cy;
};

struct SpatialRTAscendProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

// Packed 64-byte kernel launch parameter descriptor (32-byte aligned for MTE2 UB DMA)
struct alignas(64) SpatialRTAscendParams {
    int32_t P;
    int32_t S;
    int32_t N_cams;
    int32_t V;
    int32_t T;
    int32_t L;
    int32_t W;
    int32_t H;
    int32_t tiles_x;
    int32_t tiles_y;
    int32_t shadow_mode;
    int32_t mode;
    int32_t cams_per_world;
    int32_t aiv_cores;
    float fov_deg;
    float exp_scale;
    uint64_t cam_intrinsics_addr;
    uint64_t link_mat_dr_addr;
    uint64_t world_light_dr_addr;
    uint64_t world_table_dr_addr;
};

SPATIALRT_ASCEND_API int spatialrt_ascend_kernel_version();

// Mode B: Standalone 360-Degree Spherical Light-Field + Dynamic Articulated Mesh SplitSpace Operator (Ascend 910B/C)
// probes_rgb layout contract:
//   * S <= 128: packed two-plane uint16 per face: plane0 = R | (G<<8), plane1 = B, each padded
//     to 16 uint16 (32 B); face stride = 4 * ((S*S + 15) & ~15) bytes, plane order per face.
//     Use `pack_probes_rgb_two_plane` from spatialrt_ascend.py to build this layout.
//   * S > 128: original packed 3-byte RGB layout (S*S*3 bytes per face).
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
);

// Mode B with optional Visual DR buffers (per-cam intrinsics, per-world link material/light/tabletop)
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
);

// Mode A: Live G-Buffer SplitSpace Compositor (Ascend 910B/C)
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
    SpatialRTAscendCam* cam_scratch,
    SpatialRTAscendProjVert* pv_scratch,
    int32_t* tile_counts_scratch,
    int32_t* tile_lists_scratch,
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
);

// Lightweight AscendCL runtime helpers for zero-dependency standalone Python / C++ execution
SPATIALRT_ASCEND_API int spatialrt_ascend_init(int device_id);
SPATIALRT_ASCEND_API const char* spatialrt_ascend_soc_name();
SPATIALRT_ASCEND_API int spatialrt_ascend_malloc(void** dev_ptr, size_t size_bytes);
SPATIALRT_ASCEND_API int spatialrt_ascend_free(void* dev_ptr);
SPATIALRT_ASCEND_API int spatialrt_ascend_memcpy_h2d(void* dst_dev, const void* src_host, size_t size_bytes);
SPATIALRT_ASCEND_API int spatialrt_ascend_memcpy_d2h(void* dst_host, const void* src_dev, size_t size_bytes);
SPATIALRT_ASCEND_API int spatialrt_ascend_stream_create(void** out_stream);
SPATIALRT_ASCEND_API int spatialrt_ascend_stream_sync(void* stream);
SPATIALRT_ASCEND_API int spatialrt_ascend_stream_destroy(void* stream);
SPATIALRT_ASCEND_API int spatialrt_ascend_mem_info(size_t* free_bytes, size_t* total_bytes);
