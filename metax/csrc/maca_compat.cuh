// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace spatialrt_maca {

// Match CUDA early exits independently in each 32-lane half of a MACA warp.
__device__ __forceinline__ bool render_group_all(bool predicate) {
    const auto active = __activemask();
    if (warpSize == 64) {
        const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
        const uint64_t group = 0xffffffffULL << (tid & 32u);
        const auto votes = __ballot_sync(active, predicate);
        return (votes & group) == (active & group);
    }
    return __all_sync(active, predicate);
}

}  // namespace spatialrt_maca
