// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native Metal compute backend for SplitSpace. All public entry points are C ABI
// so Python can use the renderer without a PyTorch C++/Objective-C++ extension.

#pragma once

#include <stdint.h>

#if defined(__APPLE__)
#define SPATIALRT_METAL_API extern "C" __attribute__((visibility("default")))
#else
#define SPATIALRT_METAL_API extern "C"
#endif

typedef void* SpatialRTMetalRenderer;

// Render calls are synchronous and must be serialized per renderer. Inputs may be
// modified between calls. Static probe inputs use zero-copy when page-aligned
// with backing storage rounded up to a full page; other inputs are refreshed by
// copy. For zero-copy output, out_frames must satisfy the same alignment/padding
// rule. All no-copy storage must outlive its binding or renderer destruction.

SPATIALRT_METAL_API int spatialrt_metal_kernel_version(void);
SPATIALRT_METAL_API SpatialRTMetalRenderer spatialrt_metal_create(const char* shader_path);
SPATIALRT_METAL_API void spatialrt_metal_destroy(SpatialRTMetalRenderer renderer);
SPATIALRT_METAL_API const char* spatialrt_metal_last_error(SpatialRTMetalRenderer renderer);
SPATIALRT_METAL_API const char* spatialrt_metal_device_name(SpatialRTMetalRenderer renderer);
SPATIALRT_METAL_API double spatialrt_metal_last_gpu_time_ms(SpatialRTMetalRenderer renderer);
SPATIALRT_METAL_API uint64_t spatialrt_metal_recommended_working_set(SpatialRTMetalRenderer renderer);

SPATIALRT_METAL_API int spatialrt_metal_render_lightfield_batch(
    SpatialRTMetalRenderer renderer,
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const float* poses,
    const float* cam_deg,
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
    int cams_per_world
);

SPATIALRT_METAL_API int spatialrt_metal_render_gbuffer_batch(
    SpatialRTMetalRenderer renderer,
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    void* out_frames,
    int N_cams,
    int B_bg,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world
);
