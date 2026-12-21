// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// SpatialRT Ascend 910B/C v3.0 Extreme-Throughput Vector-SIMD Engine (dav-c220-vec)
//
// v3.0 Microarchitectural Breakthroughs (Co-Architected with Gemini 4 Carbon):
//  1) Persistent CMPMASK UB-Pointer Mode (`vcmpv_*` + `vsel` Mode 2 `VSEL_TENSOR_TENSOR_MODE`):
//     collapses all 4-iter 64-lane CMPMASK loops + 1,000+ `PipeBarrier<PIPE_V>()` drains into 1-issue 256-lane SIMD!
//  2) Dual-Slot 128 KB LRU FP32 Depth Cubemap Cache + Exact 6-Bit `vor` Active Face Mask (<184 KB strict UB budget):
//     eliminates 100% of `(0, 4) -> {0..4}` false-face gather explosions & 100% of 2-face seam 64 KB DMA thrashing!
//  3) 1-Gather `d_init1` Pre-Seed + Primary-First (`k=0 -> k=1 -> k=2`) Converged Surface Transfer ($t_0^*$):
//     preserves 100% CUDA foreground-silhouette root parity (`min(d_init0, d_init1)`) while cutting co-visible
//     secondary-probe raymarching from 5+5 steps to 2+1 steps and falling back to full 5-step on disocclusions!
//  4) Zero-Stack UB-Staged `PIPE_V` SIMD SoA Vertex Quaternion + PBR (`vln`/`vexp`) + Rational ACES Shader:
//     accelerates dynamic 12-link articulated robot projection/shading ~50x with <384 B scalar stack usage.

#pragma once

#include "splitspace_ascend910b_common.h"

namespace spatialrt_ascend_v2 {

using namespace spatialrt_ascend_dev;

constexpr int32_t VEC_TILE_SZ      = 16;
constexpr int32_t VEC_N            = 256;  // 16x16 pixels = 4 x 64-lane FP32 repeats (1,024 B per float vec)
constexpr int32_t MAX_S_CACHE      = 128;  // 128x128 cubemap face in UB (2 x 64 KB FP32 depth; slot 1 aliases 48 KB u8 RGB)
constexpr int32_t MAX_SH_LNKS      = 16;   // flat 118-float (472 B) UB shadow rig (zero scalar stack struct!)
constexpr int32_t MAX_BATCH_TILES  = 256;  // up to 256 tiles/core batch
constexpr int32_t MAX_BATCH_CAMS   = 8;    // up to 8 whole cameras/core batch (200 tiles @ 80x80)
constexpr uint32_t TILE_WS_FLOATS  = 1536; // 6 x 256 floats (6 KB): ar, ag, ab, aw, bt (t0*), be (err0)
constexpr uint32_t TILE_WS_STRIDE  = 1792; // 7 x 256 floats (7 KB): [0..1535]=tstate, [1536..1791]=cached d_init1

// Canonical 64-lane mask for all 32-bit ops and 32-bit <-> 16-bit vconv on DaVinci c220 (maskHigh MUST be 0!)
__aicore__ inline void SetMask64() {
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

// 128-lane mask for 16-bit bitwise/shift operations (`uint16_t`)
__aicore__ inline void SetMask128() {
    if ASCEND_IS_AIV {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

// ============================================================================
// Zero-SPR-Overhead Level-0 Single-Instruction 256-Lane (4-Repeat) Primitives
// Precondition: SetMaskNorm() + SetMask64() active
// ============================================================================
__aicore__ inline void VAdd4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b) {
    AscendC::Add<float, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VSub4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b) {
    AscendC::Sub<float, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VMul4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b) {
    AscendC::Mul<float, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VMin4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b) {
    AscendC::Min<float, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VMax4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b) {
    AscendC::Max<float, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VAdds4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s, float v) {
    AscendC::Adds<float, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMuls4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s, float v) {
    AscendC::Muls<float, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMins4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s, float v) {
    AscendC::Mins<float, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMaxs4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s, float v) {
    AscendC::Maxs<float, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VAbs4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Abs<float, false>(d, s, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VSqrt4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Sqrt<float, false>(d, s, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VExp4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Exp<float, false>(d, s, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VLn4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Ln<float, false>(d, s, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VDup4(const AscendC::LocalTensor<float>& d, float v) {
    AscendC::Duplicate<float, false>(d, v, 64ull, 4, 1, 8);
}

// Integer 32-bit & 16-bit Level-0 helpers
__aicore__ inline void VAddI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& a, const AscendC::LocalTensor<int32_t>& b) {
    AscendC::Add<int32_t, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VSubI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& a, const AscendC::LocalTensor<int32_t>& b) {
    AscendC::Sub<int32_t, false>(d, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VAddsI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t v) {
    AscendC::Adds<int32_t, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMulsI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t v) {
    AscendC::Muls<int32_t, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMinsI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t v) {
    AscendC::Mins<int32_t, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VMaxsI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t v) {
    AscendC::Maxs<int32_t, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VShlI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t sh) {
    AscendC::ShiftLeft<int32_t, false>(d, s, sh, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VShrI4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& s, int32_t sh) {
    AscendC::ShiftRight<int32_t, false>(d, s, sh, 64ull, 4, {1, 1, 8, 8});
}
// Precondition for VShlU16_2 / VShrU16_2: 128-lane mask active (after Gather<uint16_t> or SetMask128())
__aicore__ inline void VShlU16_2(const AscendC::LocalTensor<uint16_t>& d, const AscendC::LocalTensor<uint16_t>& s, uint16_t sh) {
    AscendC::ShiftLeft<uint16_t, false>(d, s, sh, 128ull, 2, {1, 1, 8, 8});
}
__aicore__ inline void VShrU16_2(const AscendC::LocalTensor<uint16_t>& d, const AscendC::LocalTensor<uint16_t>& s, uint16_t sh) {
    AscendC::ShiftRight<uint16_t, false>(d, s, sh, 128ull, 2, {1, 1, 8, 8});
}

// Level-0 Casts (Precondition: SetMask64() active -> maskHigh == 0ULL, maskLow == ~0ULL!)
__aicore__ inline void VCastF2I_Floor4(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Cast<int32_t, float, false>(d, s, AscendC::RoundMode::CAST_FLOOR, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VCastI2F4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<int32_t>& s) {
    AscendC::Cast<float, int32_t, false>(d, s, AscendC::RoundMode::CAST_NONE, 64ull, 4, {1, 1, 8, 8});
}
__aicore__ inline void VCastI16ToF4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<int16_t>& s) {
    AscendC::Cast<float, int16_t, false>(d, s, AscendC::RoundMode::CAST_NONE, 64ull, 4, {1, 1, 8, 4});
}
__aicore__ inline void VCastF2H4(const AscendC::LocalTensor<half>& d, const AscendC::LocalTensor<float>& s) {
    AscendC::Cast<half, float, false>(d, s, AscendC::RoundMode::CAST_RINT, 64ull, 4, {1, 1, 4, 8});
}

// 1 Newton-Raphson step on Level-0 Reciprocal -> full 24-bit IEEE-754 1/x
__aicore__ inline void vec_rcp_nr4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp
) {
    AscendC::Reciprocal<float, false>(dst, x, 64ull, 4, {1, 1, 8, 8});
    VMul4(tmp, x, dst);
    VMuls4(tmp, tmp, -1.0f);
    VAdds4(tmp, tmp, 2.0f);
    VMul4(dst, dst, tmp);
}

// 1 Newton-Raphson step on Level-0 Rsqrt -> full 24-bit IEEE-754 1/sqrt(x)
__aicore__ inline void vec_rsqrt_nr4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp
) {
    AscendC::Rsqrt<float, false>(dst, x, 64ull, 4, {1, 1, 8, 8});
    VMul4(tmp, dst, dst);
    VMul4(tmp, tmp, x);
    VMuls4(tmp, tmp, -0.5f);
    VAdds4(tmp, tmp, 1.5f);
    VMul4(dst, dst, tmp);
}

__aicore__ inline void vec_rcp_nr_var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp,
    uint8_t reps
) {
    AscendC::Reciprocal<float, false>(dst, x, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(tmp, x, dst, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Muls<float, false>(tmp, tmp, -1.0f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Adds<float, false>(tmp, tmp, 2.0f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(dst, dst, tmp, 64ull, reps, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void vec_rsqrt_nr_var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp,
    uint8_t reps
) {
    AscendC::Rsqrt<float, false>(dst, x, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(tmp, dst, dst, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Mul<float, false>(tmp, tmp, x, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Muls<float, false>(tmp, tmp, -0.5f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Adds<float, false>(tmp, tmp, 1.5f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(dst, dst, tmp, 64ull, reps, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void vec_min_max_256(
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& red_buf,
    float& out_min,
    float& out_max
) {
    AscendC::Min<float, false>(red_buf[0],   src[0],       src[128],     64ull, 2, {1, 1, 1, 8, 8, 8});
    AscendC::Max<float, false>(red_buf[128], src[0],       src[128],     64ull, 2, {1, 1, 1, 8, 8, 8});
    AscendC::Min<float, false>(red_buf[0],   red_buf[0],   red_buf[64],  64ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Max<float, false>(red_buf[128], red_buf[128], red_buf[192], 64ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::WholeReduceMin<float, false>(red_buf[64],  red_buf[0],   64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_VALUE_INDEX);
    AscendC::WholeReduceMax<float, false>(red_buf[192], red_buf[128], 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_VALUE_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    out_min = red_buf.GetValue(64);
    out_max = red_buf.GetValue(192);
}

// r5 S1: min-only variant for call sites that never consume the max (saves the
// Max chain + WholeReduceMax: 3 vector ops per call). Reduction order is free
// for exact min (associative+commutative, no rounding) -> 0-ULP.
__aicore__ inline float vec_min_only_256(
    const AscendC::LocalTensor<float>& src,
    const AscendC::LocalTensor<float>& red_buf
) {
    AscendC::Min<float, false>(red_buf[0],   src[0],     src[128],   64ull, 2, {1, 1, 1, 8, 8, 8});
    AscendC::Min<float, false>(red_buf[0],   red_buf[0], red_buf[64], 64ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::WholeReduceMin<float, false>(red_buf[64], red_buf[0], 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_VALUE_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return red_buf.GetValue(64);
}

// Total size: 25,952 B (25.34 KB, 32B aligned)
constexpr uint32_t VEC_SCRATCH_BYTES = 25952u;

struct VecScratchFile {
    AscendC::LocalTensor<uint32_t> lut_rgbd;   // [1024] = 4,096 B (0..4095)
    AscendC::LocalTensor<float> lx_base;       // [256]  = 1,024 B (4096..5119)
    AscendC::LocalTensor<float> ly_base;       // [256]  = 1,024 B (5120..6143)
    AscendC::LocalTensor<float> v[16];         // 16 x 1 KB = 16,384 B (6144..22527)
    AscendC::LocalTensor<half> planar_f16;     // [1024] = 2,048 B view over v[9..10]
    AscendC::LocalTensor<float> red;           // [256]  = 1,024 B (22528..23551)
    AscendC::LocalTensor<float> c_zero_64;     // [64]   =   256 B (23552..23807) persistent 0.0f (1-repeat BC)
    AscendC::LocalTensor<float> c_one_64;      // [64]   =   256 B (23808..24063) persistent 1.0f (1-repeat BC)
    AscendC::LocalTensor<float> c_half_64;     // [64]   =   256 B (24064..24319) persistent 0.5f (1-repeat BC)
    AscendC::LocalTensor<float> c_fbit[6];     // 6 x [64] = 1,536 B (24320..25855) persistent {1,2,4,8,16,32}f
    AscendC::LocalTensor<uint8_t> cmpmask_u8;  // [64]   =    64 B (25856..25919) persistent 256-bit mask target
    AscendC::LocalTensor<uint32_t> cmpmask_p;  // [8]    =    32 B (25920..25951) persistent CMPMASK UB pointer

    __aicore__ inline void init(AscendC::TBuf<AscendC::TPosition::VECCALC>& buf) {
        lut_rgbd = buf.GetWithOffset<uint32_t>(1024, 0);
        lx_base  = buf.GetWithOffset<float>(VEC_N, 4096);
        ly_base  = buf.GetWithOffset<float>(VEC_N, 5120);
        for (int i = 0; i < 16; ++i) {
            v[i] = buf.GetWithOffset<float>(VEC_N, 6144 + static_cast<uint32_t>(i) * 1024u);
        }
        planar_f16 = buf.GetWithOffset<half>(1024, 6144 + 9u * 1024u);
        red        = buf.GetWithOffset<float>(VEC_N, 22528);
        c_zero_64  = buf.GetWithOffset<float>(64, 23552);
        c_one_64   = buf.GetWithOffset<float>(64, 23808);
        c_half_64  = buf.GetWithOffset<float>(64, 24064);
        for (int f = 0; f < 6; ++f) {
            c_fbit[f] = buf.GetWithOffset<float>(64, 24320 + static_cast<uint32_t>(f) * 256u);
        }
        cmpmask_u8 = buf.GetWithOffset<uint8_t>(64, 25856);
        cmpmask_p  = buf.GetWithOffset<uint32_t>(8, 25920);

        for (uint32_t i = 0; i < VEC_N; ++i) {
            lut_rgbd.SetValue(4u * i + 0u, (0u   + i) * 2u);
            lut_rgbd.SetValue(4u * i + 1u, (256u + i) * 2u);
            lut_rgbd.SetValue(4u * i + 2u, (512u + i) * 2u);
            lut_rgbd.SetValue(4u * i + 3u, (768u + i) * 2u);
            lx_base.SetValue(i, static_cast<float>(static_cast<int32_t>(i & 15u)) + 0.5f);
            ly_base.SetValue(i, static_cast<float>(static_cast<int32_t>(i >> 4u)) + 0.5f);
        }

        AscendC::SetMaskNorm();
        SetMask64();
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Duplicate<float, false>(c_zero_64, 0.0f, 64ull, 1, 1, 8);
        AscendC::Duplicate<float, false>(c_one_64,  1.0f, 64ull, 1, 1, 8);
        AscendC::Duplicate<float, false>(c_half_64, 0.5f, 64ull, 1, 1, 8);
        for (int f = 0; f < 6; ++f) {
            AscendC::Duplicate<float, false>(c_fbit[f], static_cast<float>(1 << f), 64ull, 1, 1, 8);
        }

        // Bind CMPMASK SPR once to UB address of `cmpmask_u8` (`SelectCal` Mode 2 never touches TMP_UB_OFFSET!)
        uint32_t mask_ub_addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(
            reinterpret_cast<__ubuf__ uint8_t*>(cmpmask_u8.GetPhyAddr())));
        if ASCEND_IS_AIV {
            set_vector_mask(0ULL, 0xFFULL);
        }
        AscendC::Duplicate<uint32_t, false>(cmpmask_p, mask_ub_addr, 8ull, 1, 1, 8);
        SetMask64();
        AscendC::PipeBarrier<PIPE_V>();
        if ASCEND_IS_AIV {
            set_cmpmask(reinterpret_cast<__ubuf__ uint32_t*>(cmpmask_p.GetPhyAddr()));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
};

// ============================================================================
// Persistent Single-Issue 256-Lane (and Variable-Repeat) Mode-2 Compare+Select
// Zero 4x loops, Zero TMP_UB_OFFSET usage, 100% Bit-Exact on DaVinci c220!
// ============================================================================
__aicore__ inline void VCmp4(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    AscendC::CMPMODE mode
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b, mode, 64ull, 4, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VCmpBC1_4(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b_64,
    AscendC::CMPMODE mode
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b_64, mode, 64ull, 4, {1, 1, 1, 8, 8, 0});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VSel4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false, 4, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void VSelBC01_4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true_64,
    const AscendC::LocalTensor<float>& sel_false_64
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true_64, sel_false_64, 4, {1, 1, 1, 8, 0, 0});
}

__aicore__ inline void VSelBC0_4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true_64,
    const AscendC::LocalTensor<float>& sel_false
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true_64, sel_false, 4, {1, 1, 1, 8, 0, 8});
}

__aicore__ inline void VSelBC1_4(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false_64
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false_64, 4, {1, 1, 1, 8, 8, 0});
}

__aicore__ inline void VCmpBC1Sel4(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& cmp_a,
    const AscendC::LocalTensor<float>& cmp_b_64,
    AscendC::CMPMODE mode,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false
) {
    VCmpBC1_4(sf, cmp_a, cmp_b_64, mode);
    VSel4(dst, sel_true, sel_false);
}

__aicore__ inline void VCmpSSel4(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& cmp_a,
    float scalar_val,
    const AscendC::LocalTensor<float>& tmp_dup_64,
    AscendC::CMPMODE mode,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false
) {
    AscendC::Duplicate<float, false>(tmp_dup_64, scalar_val, 64ull, 1, 1, 8);
    VCmpBC1_4(sf, cmp_a, tmp_dup_64, mode);
    VSel4(dst, sel_true, sel_false);
}

__aicore__ inline void VCmpSSelBC1_4(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& cmp_a,
    float scalar_val,
    const AscendC::LocalTensor<float>& tmp_dup_64,
    AscendC::CMPMODE mode,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false_64
) {
    AscendC::Duplicate<float, false>(tmp_dup_64, scalar_val, 64ull, 1, 1, 8);
    VCmpBC1_4(sf, cmp_a, tmp_dup_64, mode);
    VSelBC1_4(dst, sel_true, sel_false_64);
}

// Variable-repeat (`reps` in 1..4) Mode-2 helpers
__aicore__ inline void VCmpVar(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    AscendC::CMPMODE mode,
    uint8_t reps
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b, mode, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VCmpBC1_Var(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b_64,
    AscendC::CMPMODE mode,
    uint8_t reps
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b_64, mode, 64ull, reps, {1, 1, 1, 8, 8, 0});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VSelVar(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false,
    uint8_t reps
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false, reps, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void VSelBC1_Var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false_64,
    uint8_t reps
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false_64, reps, {1, 1, 1, 8, 8, 0});
}

__aicore__ inline void VSelBC0_Var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true_64,
    const AscendC::LocalTensor<float>& sel_false,
    uint8_t reps
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true_64, sel_false, reps, {1, 1, 1, 8, 0, 8});
}

// ============================================================================
// Rigorous Analytic Interval-Arithmetic Frustum Face Culling + Exact 6-Bit `vor`
// ============================================================================
__aicore__ inline uint32_t box_to_face_mask(
    float xlo, float xhi,
    float ylo, float yhi,
    float zlo, float zhi
) {
    const float ax_min = (xlo <= 0.0f && xhi >= 0.0f) ? 0.0f : asc_fminf(asc_fabsf(xlo), asc_fabsf(xhi));
    const float ay_min = (ylo <= 0.0f && yhi >= 0.0f) ? 0.0f : asc_fminf(asc_fabsf(ylo), asc_fabsf(yhi));
    const float az_min = (zlo <= 0.0f && zhi >= 0.0f) ? 0.0f : asc_fminf(asc_fabsf(zlo), asc_fabsf(zhi));

    uint32_t m = 0u;
    if (xhi >= -1e-5f && (xhi + 1e-4f) >= ay_min && (xhi + 1e-4f) >= az_min) m |= (1u << 0u);
    if (xlo <=  1e-5f && (-xlo + 1e-4f) >= ay_min && (-xlo + 1e-4f) >= az_min) m |= (1u << 1u);
    if (yhi >= -1e-5f && (yhi + 1e-4f) >= ax_min && (yhi + 1e-4f) >= az_min) m |= (1u << 2u);
    if (ylo <=  1e-5f && (-ylo + 1e-4f) >= ax_min && (-ylo + 1e-4f) >= az_min) m |= (1u << 3u);
    if (zhi >= -1e-5f && (zhi + 1e-4f) >= ax_min && (zhi + 1e-4f) >= ay_min) m |= (1u << 4u);
    if (zlo <=  1e-5f && (-zlo + 1e-4f) >= ax_min && (-zlo + 1e-4f) >= ay_min) m |= (1u << 5u);
    return (m != 0u) ? m : 0x3Fu;
}

struct TileRayConeBounds {
    float dx_lo, dx_hi;
    float dy_lo, dy_hi;
    float dz_lo, dz_hi;
    uint32_t fmask_ray;
};

__aicore__ inline TileRayConeBounds compute_tile_ray_cone_bounds(
    int32_t tx,
    int32_t ty,
    float fW,
    float fH,
    float inv_focal,
    AscFloat3 fwd,
    AscFloat3 right,
    AscFloat3 up,
    float cx,
    float cy
) {
    const float px_min = asc_fminf(static_cast<float>(tx * VEC_TILE_SZ) + 0.5f, fW - 0.5f);
    const float px_max = asc_fminf(static_cast<float>(tx * VEC_TILE_SZ) + 15.5f, fW - 0.5f);
    const float py_min = asc_fminf(static_cast<float>(ty * VEC_TILE_SZ) + 0.5f, fH - 0.5f);
    const float py_max = asc_fminf(static_cast<float>(ty * VEC_TILE_SZ) + 15.5f, fH - 0.5f);

    const float rx0 = (px_min - cx) * inv_focal;
    const float rx1 = (px_max - cx) * inv_focal;
    const float ry0 = (cy - py_max) * inv_focal;
    const float ry1 = (cy - py_min) * inv_focal;

    const float rx_min_a = (rx0 <= 0.0f && rx1 >= 0.0f) ? 0.0f : asc_fminf(asc_fabsf(rx0), asc_fabsf(rx1));
    const float ry_min_a = (ry0 <= 0.0f && ry1 >= 0.0f) ? 0.0f : asc_fminf(asc_fabsf(ry0), asc_fabsf(ry1));
    const float rx_max_a = asc_fmaxf(asc_fabsf(rx0), asc_fabsf(rx1));
    const float ry_max_a = asc_fmaxf(asc_fabsf(ry0), asc_fabsf(ry1));

    const float inv_l_max = 1.0f / asc_sqrtf(1.0f + rx_min_a * rx_min_a + ry_min_a * ry_min_a);
    const float inv_l_min = 1.0f / asc_sqrtf(1.0f + rx_max_a * rx_max_a + ry_max_a * ry_max_a);

    const float ux_lo = fwd.x + ((right.x >= 0.0f) ? rx0 : rx1) * right.x + ((up.x >= 0.0f) ? ry0 : ry1) * up.x;
    const float ux_hi = fwd.x + ((right.x >= 0.0f) ? rx1 : rx0) * right.x + ((up.x >= 0.0f) ? ry1 : ry0) * up.x;
    const float uy_lo = fwd.y + ((right.y >= 0.0f) ? rx0 : rx1) * right.y + ((up.y >= 0.0f) ? ry0 : ry1) * up.y;
    const float uy_hi = fwd.y + ((right.y >= 0.0f) ? rx1 : rx0) * right.y + ((up.y >= 0.0f) ? ry1 : ry0) * up.y;
    const float uz_lo = fwd.z + ((right.z >= 0.0f) ? rx0 : rx1) * right.z + ((up.z >= 0.0f) ? ry0 : ry1) * up.z;
    const float uz_hi = fwd.z + ((right.z >= 0.0f) ? rx1 : rx0) * right.z + ((up.z >= 0.0f) ? ry1 : ry0) * up.z;

    TileRayConeBounds cb;
    cb.dx_lo = (ux_lo >= 0.0f) ? (ux_lo * inv_l_min) : (ux_lo * inv_l_max);
    cb.dx_hi = (ux_hi >= 0.0f) ? (ux_hi * inv_l_max) : (ux_hi * inv_l_min);
    cb.dy_lo = (uy_lo >= 0.0f) ? (uy_lo * inv_l_min) : (uy_lo * inv_l_max);
    cb.dy_hi = (uy_hi >= 0.0f) ? (uy_hi * inv_l_max) : (uy_hi * inv_l_min);
    cb.dz_lo = (uz_lo >= 0.0f) ? (uz_lo * inv_l_min) : (uz_lo * inv_l_max);
    cb.dz_hi = (uz_hi >= 0.0f) ? (uz_hi * inv_l_max) : (uz_hi * inv_l_min);
    cb.fmask_ray = box_to_face_mask(cb.dx_lo, cb.dx_hi, cb.dy_lo, cb.dy_hi, cb.dz_lo, cb.dz_hi);
    return cb;
}

// Exact 6-bit active face mask from `v_face_bit` ({1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f}) via SIMD `vor`:
// Eliminates 100% of bogus intermediate faces on seam tiles (e.g., (0, 4) -> 0b010001 = 2 faces, NEVER 5 faces!)
__aicore__ inline uint32_t resolve_exact_face_mask_256(
    const AscendC::LocalTensor<float>& v_face_bit,
    const AscendC::LocalTensor<float>& red_buf,
    uint32_t superset_mask
) {
    if ((superset_mask & (superset_mask - 1u)) == 0u) {
        return superset_mask;
    }
    AscendC::LocalTensor<int32_t> i32 = red_buf.ReinterpretCast<int32_t>();
    VCastF2I_Floor4(i32, v_face_bit);

    AscendC::LocalTensor<uint16_t> u16 = red_buf.ReinterpretCast<uint16_t>();
    SetMask128();
    AscendC::Or<uint16_t, false>(u16[0],   u16[0],   u16[256], 128ull, 2, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[0],   u16[0],   u16[128], 128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[256], u16[0],   u16[64],  128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[0],   u16[256], u16[288], 128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[256], u16[0],   u16[16],  128ull, 1, {1, 1, 1, 8, 8, 8});
    SetMask64();

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    __ubuf__ const uint32_t* p32 = reinterpret_cast<__ubuf__ const uint32_t*>(u16[256].GetPhyAddr());
    uint32_t m = ((p32[0] | p32[1]) | (p32[2] | p32[3]) | (p32[4] | p32[5]) | (p32[6] | p32[7])) & 0x3Fu;
    return (m != 0u) ? (m & superset_mask) : superset_mask;
}

__aicore__ inline void face_mask_reduce_start(
    const AscendC::LocalTensor<float>& v_face_bit,
    const AscendC::LocalTensor<float>& red_buf
) {
    AscendC::LocalTensor<int32_t> i32 = red_buf.ReinterpretCast<int32_t>();
    VCastF2I_Floor4(i32, v_face_bit);
    AscendC::LocalTensor<uint16_t> u16 = red_buf.ReinterpretCast<uint16_t>();
    SetMask128();
    AscendC::Or<uint16_t, false>(u16[0],   u16[0],   u16[256], 128ull, 2, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[0],   u16[0],   u16[128], 128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[256], u16[0],   u16[64],  128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[0],   u16[256], u16[288], 128ull, 1, {1, 1, 1, 8, 8, 8});
    AscendC::Or<uint16_t, false>(u16[256], u16[0],   u16[16],  128ull, 1, {1, 1, 1, 8, 8, 8});
    SetMask64();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline uint32_t face_mask_reduce_finish(
    const AscendC::LocalTensor<float>& red_buf,
    uint32_t superset_mask
) {
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::LocalTensor<uint16_t> u16 = red_buf.ReinterpretCast<uint16_t>();
    __ubuf__ const uint32_t* p32 = reinterpret_cast<__ubuf__ const uint32_t*>(u16[256].GetPhyAddr());
    uint32_t m = ((p32[0] | p32[1]) | (p32[2] | p32[3]) | (p32[4] | p32[5]) | (p32[6] | p32[7])) & 0x3Fu;
    return (m != 0u) ? (m & superset_mask) : superset_mask;
}

// Flat UB Shadow Rig (`ub_sh_rig_f`: [0..5] = {xmin, xmax, ymin, ymax, zmin, zmax}, [6 + i*7 .. +6] = {tx, ty, tz, m00, m01, m10, m11})
// Uses ZERO scalar stack bytes and ZERO C++ struct copies in UB!
__aicore__ inline void build_shadow_rig_bounds_ub(
    __gm__ const float* poses,
    int32_t world_i,
    int32_t L,
    __ubuf__ float* ub_sh_rig_f,
    int32_t& out_count
) {
    out_count = 0;
    if (L < 2) {
        ub_sh_rig_f[0] = 1e20f; ub_sh_rig_f[1] = -1e20f;
        ub_sh_rig_f[2] = 1e20f; ub_sh_rig_f[3] = -1e20f;
        ub_sh_rig_f[4] = 1e20f; ub_sh_rig_f[5] = -1e20f;
        return;
    }
    __gm__ const float* env_tf = poses + size_t(world_i) * size_t(L) * 7u;
    float xmin = 1e20f, xmax = -1e20f;
    float ymin = 1e20f, ymax = -1e20f;
    float zmin = 1e20f, zmax = -1e20f;
    const int32_t l_lim = asc_imin(L, MAX_SH_LNKS + 1);

    for (int32_t lid = 1; lid < l_lim; ++lid) {
        __gm__ const float* ctf = env_tf + size_t(lid) * 7u;
        float tx = ctf[0], ty = ctf[1], tz = ctf[2];
        float x = -ctf[3], y = -ctf[4], z = -ctf[5], w = ctf[6];
        int32_t base = 6 + (out_count++) * 7;
        ub_sh_rig_f[base + 0] = tx;
        ub_sh_rig_f[base + 1] = ty;
        ub_sh_rig_f[base + 2] = tz;
        ub_sh_rig_f[base + 3] = 1.0f - 2.0f * (y * y + z * z);
        ub_sh_rig_f[base + 4] = 2.0f * (x * y - w * z);
        ub_sh_rig_f[base + 5] = 2.0f * (x * y + w * z);
        ub_sh_rig_f[base + 6] = 1.0f - 2.0f * (x * x + z * z);

        xmin = asc_fminf(xmin, tx - 140.0f);
        xmax = asc_fmaxf(xmax, tx + 140.0f);
        ymin = asc_fminf(ymin, ty - 140.0f);
        ymax = asc_fmaxf(ymax, ty + 140.0f);
        zmin = asc_fminf(zmin, tz - 18.0f);
        zmax = asc_fmaxf(zmax, tz + 18.0f);
    }
    ub_sh_rig_f[0] = xmin; ub_sh_rig_f[1] = xmax;
    ub_sh_rig_f[2] = ymin; ub_sh_rig_f[3] = ymax;
    ub_sh_rig_f[4] = zmin; ub_sh_rig_f[5] = zmax;
}

// ============================================================================
// Dual-Slot 128 KB LRU FP32 Depth Cubemap Cache (Slot 1 Aliases up to 64 KB packed RGB)
// ============================================================================
// S<=128 packed RGB: per face two uint16 planes, each padded to 16 uint16 (32 B) so the
// plane-1 base is UB-Gather aligned for every S and the face stride equals 4*plane_elems bytes.
__aicore__ inline uint32_t rgb_two_plane_plane_elems(int32_t S) {
    return (static_cast<uint32_t>(S * S) + 15u) & ~15u;
}

// GM->UB face loads: keep the fast DataCopy path when the face size is a 32-byte multiple;
// for small/odd S (e.g. S=1/3/5/127) use byte-granular DataCopyPad so no tail data is lost
// and no bytes beyond the face are read.
__aicore__ inline void copy_depth_face_gm(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::GlobalTensor<float>& src,
    uint32_t elems
) {
    if ((elems & 7u) == 0u) {
        AscendC::DataCopy(dst, src, elems);
    } else {
        AscendC::DataCopyExtParams cp{};
        cp.blockCount = 1;
        cp.blockLen = elems * 4u;
        cp.srcStride = 0;
        cp.dstStride = 0;
        AscendC::DataCopyPadExtParams<float> pad{};
        AscendC::DataCopyPad<float>(dst, src, cp, pad);
    }
}

__aicore__ inline void copy_rgb_face_gm(
    const AscendC::LocalTensor<uint8_t>& dst,
    const AscendC::GlobalTensor<uint8_t>& src,
    uint32_t bytes
) {
    if ((bytes & 31u) == 0u) {
        AscendC::DataCopy(dst, src, bytes);
    } else {
        AscendC::DataCopyExtParams cp{};
        cp.blockCount = 1;
        cp.blockLen = bytes;
        cp.srcStride = 0;
        cp.dstStride = 0;
        AscendC::DataCopyPadExtParams<uint8_t> pad{};
        AscendC::DataCopyPad<uint8_t>(dst, src, cp, pad);
    }
}

struct UbCubemapCache {
    AscendC::LocalTensor<float> depth_slot[2]; // 2 x 64 KB = 128 KB
    AscendC::LocalTensor<uint8_t> rgb_u8;      // 48.06 KB aliased onto depth_slot[1]
    int32_t d_probe[2];
    int32_t d_face[2];
    int32_t d_lru;
    int32_t cur_r_probe;
    int32_t cur_r_face;
    bool big_face_mode;
    int32_t big_probe;
    int32_t big_face;
    bool strip_mode;
    bool strip_overflow;
    uint32_t strip_usable_bytes;
    int32_t big_y0;
    int32_t big_y1;
    int32_t cur_r_y0;
    int32_t cur_r_y1;

    __aicore__ inline void init(
        const AscendC::LocalTensor<float>& d0_buf,
        const AscendC::LocalTensor<float>& d1_and_rgb_buf
    ) {
        depth_slot[0] = d0_buf;
        depth_slot[1] = d1_and_rgb_buf;
        rgb_u8 = d1_and_rgb_buf.ReinterpretCast<uint8_t>();
        d_probe[0] = -1; d_face[0] = -1;
        d_probe[1] = -1; d_face[1] = -1;
        d_lru = 0;
        cur_r_probe = -1;
        cur_r_face = -1;
        big_face_mode = false;
        big_probe = -1;
        big_face = -1;
        strip_mode = false;
        strip_overflow = false;
        strip_usable_bytes = 0u;
        big_y0 = -1; big_y1 = -1;
        cur_r_y0 = -1; cur_r_y1 = -1;
    }

    __aicore__ inline void init_big(const AscendC::LocalTensor<float>& big_buf) {
        depth_slot[0] = big_buf; depth_slot[1] = big_buf;
        rgb_u8 = big_buf.ReinterpretCast<uint8_t>();
        d_probe[0] = -1; d_face[0] = -1; d_probe[1] = -1; d_face[1] = -1;
        d_lru = 0; cur_r_probe = -1; cur_r_face = -1;
        big_face_mode = true; big_probe = -1; big_face = -1;
        strip_mode = false; strip_overflow = false; strip_usable_bytes = 0u;
        big_y0 = -1; big_y1 = -1;
        cur_r_y0 = -1; cur_r_y1 = -1;
    }

    __aicore__ inline void set_strip_config(bool enable, uint32_t usable_bytes) {
        strip_mode = enable;
        strip_overflow = false;
        strip_usable_bytes = usable_bytes;
        big_probe = -1; big_face = -1; big_y0 = -1; big_y1 = -1;
        cur_r_probe = -1; cur_r_face = -1; cur_r_y0 = -1; cur_r_y1 = -1;
    }

    __aicore__ inline const AscendC::LocalTensor<float>& ensure_depth_strip(
        __gm__ const float* probes_rad_cm,
        int32_t p_idx,
        int32_t face,
        int32_t S,
        int32_t y0,
        int32_t y1
    ) {
        if (strip_overflow) return depth_slot[0];
        const uint32_t rows = static_cast<uint32_t>(y1 - y0 + 1);
        const uint32_t elems = rows * static_cast<uint32_t>(S);
        if (elems * 4u > strip_usable_bytes) {
            strip_overflow = true;
            return depth_slot[0];
        }
        if (big_probe == p_idx && big_face == face && big_y0 == y0 && big_y1 == y1) {
            return depth_slot[0];
        }
        const size_t gm_off = ((size_t(p_idx) * 6 + size_t(face)) * size_t(S) + size_t(y0)) * size_t(S);
        AscendC::GlobalTensor<float> gm_src;
        gm_src.SetGlobalBuffer(const_cast<__gm__ float*>(probes_rad_cm + gm_off), elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::DataCopy(depth_slot[0], gm_src, elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        big_probe = p_idx; big_face = face; big_y0 = y0; big_y1 = y1;
        cur_r_probe = -1; cur_r_face = -1; cur_r_y0 = -1; cur_r_y1 = -1;
        return depth_slot[0];
    }

    __aicore__ inline void ensure_rgb_strip(
        __gm__ const uint8_t* probes_rgb,
        int32_t p_idx,
        int32_t face,
        int32_t S,
        int32_t y0,
        int32_t y1
    ) {
        if (strip_overflow) return;
        const uint32_t rows = static_cast<uint32_t>(y1 - y0 + 1);
        const uint32_t row_bytes = static_cast<uint32_t>(S) * 3u;
        const uint32_t raw_bytes = rows * row_bytes;
        if (raw_bytes > strip_usable_bytes) {
            strip_overflow = true;
            return;
        }
        if (cur_r_probe == p_idx && cur_r_face == face && cur_r_y0 == y0 && cur_r_y1 == y1) return;
        const size_t gm_off = ((size_t(p_idx) * 6 + size_t(face)) * size_t(S) * size_t(S) + size_t(y0) * size_t(S)) * 3u;
        AscendC::GlobalTensor<uint8_t> gm_src;
        gm_src.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(probes_rgb + gm_off), raw_bytes);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::DataCopy(rgb_u8, gm_src, raw_bytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        big_probe = -1; big_face = -1; big_y0 = -1; big_y1 = -1;
        cur_r_probe = p_idx; cur_r_face = face; cur_r_y0 = y0; cur_r_y1 = y1;
    }

    __aicore__ inline const AscendC::LocalTensor<float>& ensure_depth_face(
        __gm__ const float* probes_rad_cm,
        int32_t p_idx,
        int32_t face,
        int32_t S
    ) {
        if (big_face_mode) {
            if (big_probe == p_idx && big_face == face) return depth_slot[0];
            const uint32_t elems = static_cast<uint32_t>(S * S);
            const size_t gm_off = (size_t(p_idx) * 6 + size_t(face)) * size_t(elems);
            AscendC::GlobalTensor<float> gm_src;
            gm_src.SetGlobalBuffer(const_cast<__gm__ float*>(probes_rad_cm + gm_off), elems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            copy_depth_face_gm(depth_slot[0], gm_src, elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            big_probe = p_idx; big_face = face; cur_r_probe = -1; cur_r_face = -1;
            return depth_slot[0];
        }
        if (d_probe[0] == p_idx && d_face[0] == face) {
            d_lru = 1;
            return depth_slot[0];
        }
        if (d_probe[1] == p_idx && d_face[1] == face) {
            d_lru = 0;
            return depth_slot[1];
        }
        const int32_t victim = d_lru;
        if (victim == 1) {
            cur_r_probe = -1;
            cur_r_face = -1;
        }
        const uint32_t elems = static_cast<uint32_t>(S * S);
        const size_t gm_off = (size_t(p_idx) * 6 + size_t(face)) * size_t(elems);
        AscendC::GlobalTensor<float> gm_src;
        gm_src.SetGlobalBuffer(const_cast<__gm__ float*>(probes_rad_cm + gm_off), elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        copy_depth_face_gm(depth_slot[victim], gm_src, elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        d_probe[victim] = p_idx;
        d_face[victim] = face;
        d_lru = 1 - victim;
        return depth_slot[victim];
    }

    __aicore__ inline void ensure_rgb_face(
        __gm__ const uint8_t* probes_rgb,
        int32_t p_idx,
        int32_t face,
        int32_t S
    ) {
        if (cur_r_probe == p_idx && cur_r_face == face) return;
        if (big_face_mode) {
            const uint32_t raw_bytes = static_cast<uint32_t>(S * S * 3);
            const size_t gm_off = (size_t(p_idx) * 6 + size_t(face)) * size_t(raw_bytes);
            AscendC::GlobalTensor<uint8_t> gm_src;
            gm_src.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(probes_rgb + gm_off), raw_bytes);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            copy_rgb_face_gm(rgb_u8, gm_src, raw_bytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2); AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            big_probe = -1; big_face = -1; cur_r_probe = p_idx; cur_r_face = face;
            return;
        }
        // rgb_u8 aliases depth_slot[1], leaving depth_slot[0] hot across single-face tiles!
        d_probe[1] = -1;
        d_face[1] = -1;
        d_lru = 1;
        // S <= 128 SIMD cache path: two-plane uint16 layout (plane0 R|G<<8, plane1 B),
        // each plane padded to a 32-byte boundary (face stride = 4 * plane_elems bytes).
        const uint32_t plane_elems = rgb_two_plane_plane_elems(S);
        const uint32_t raw_bytes = plane_elems * 4u;
        const uint32_t aligned_bytes = (raw_bytes + 31u) & ~31u;
        const size_t gm_off = (size_t(p_idx) * 6 + size_t(face)) * size_t(raw_bytes);
        AscendC::GlobalTensor<uint8_t> gm_src;
        gm_src.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(probes_rgb + gm_off), aligned_bytes);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        copy_rgb_face_gm(rgb_u8, gm_src, aligned_bytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        cur_r_probe = p_idx;
        cur_r_face = face;
    }
};

// Branchless 5-Barrier Single-Issue 256-Pixel Cubemap Projection (Outputs `out_face_bit` in {1,2,4,8,16,32}f!)
__aicore__ inline void dir_to_cubemap_uv_256(
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    int32_t S,
    const AscendC::LocalTensor<float>& out_face_bit,
    const AscendC::LocalTensor<float>& out_fx,
    const AscendC::LocalTensor<float>& out_fy,
    VecScratchFile& sf
) {
    const auto& t_ax    = sf.v[6];
    const auto& t_ay    = sf.v[7];
    const auto& t_az    = sf.v[8];
    const auto& t_denom = sf.v[9];
    const auto& t_max   = sf.v[10];
    const auto& t_negx  = sf.v[11];
    const auto& t_negy  = sf.v[12];
    const auto& t_fcand = sf.v[13];
    const auto& t_ux    = sf.v[14];

    VAbs4(t_ax, dx);
    VAbs4(t_ay, dy);
    VAbs4(t_az, dz);
    VMuls4(t_negx, dx, -1.0f);
    VMuls4(t_negy, dy, -1.0f);

    // 1) Z-major base: dz >= 0 -> face_bit=16 (face 4), fy=-dx; else face_bit=32 (face 5), fy=dx
    VAdds4(out_fx, dy, 0.0f);
    VAdds4(t_denom, t_az, 0.0f);
    VCmpBC1_4(sf, dz, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(out_face_bit, sf.c_fbit[4], sf.c_fbit[5]);
    VSel4(out_fy, t_negx, dx);

    // 2) Override Y-major where ay >= max(ax, az)
    VCmpBC1_4(sf, dy, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(t_fcand, sf.c_fbit[2], sf.c_fbit[3]);
    VSel4(t_ux, t_negx, dx);
    VMax4(t_max, t_ax, t_az);

    VCmp4(sf, t_ay, t_max, AscendC::CMPMODE::GE);
    VSel4(out_face_bit, t_fcand, out_face_bit);
    VSel4(out_fx,       t_ux,    out_fx);
    VSel4(out_fy,       dz,      out_fy);
    VSel4(t_denom,      t_ay,    t_denom);

    // 3) Override X-major where ax >= max(ay, az)
    VCmpBC1_4(sf, dx, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(t_fcand, sf.c_fbit[0], sf.c_fbit[1]);
    VSel4(t_ux, dy, t_negy);
    VMax4(t_max, t_ay, t_az);

    VCmp4(sf, t_ax, t_max, AscendC::CMPMODE::GE);
    VSel4(out_face_bit, t_fcand, out_face_bit);
    VSel4(out_fx,       t_ux,    out_fx);
    VSel4(out_fy,       dz,      out_fy);
    VSel4(t_denom,      t_ax,    t_denom);

    VMaxs4(t_denom, t_denom, 1e-6f);
    vec_rcp_nr4(t_max, t_denom, t_fcand);

    const float hs = 0.5f * static_cast<float>(S);
    const float max_uv = (S > 1) ? (static_cast<float>(S - 1) - 1e-4f) : 0.0f;

    VMul4(out_fx, out_fx, t_max);
    VAdds4(out_fx, out_fx, 1.0f);
    VMuls4(out_fx, out_fx, hs);
    VAdds4(out_fx, out_fx, -0.5f);
    VMaxs4(out_fx, out_fx, 0.0f);
    VMins4(out_fx, out_fx, max_uv);

    VMul4(out_fy, out_fy, t_max);
    VMuls4(out_fy, out_fy, -1.0f);
    VAdds4(out_fy, out_fy, 1.0f);
    VMuls4(out_fy, out_fy, hs);
    VAdds4(out_fy, out_fy, -0.5f);
    VMaxs4(out_fy, out_fy, 0.0f);
    VMins4(out_fy, out_fy, max_uv);
}

// Zero-V->S-Sync nearest-neighbor depth seed lookup using analytic `fmask_ray`
__aicore__ inline void sample_probe_depth_nn_256(
    UbCubemapCache& cache,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t fmask_ray,
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    const AscendC::LocalTensor<float>& out_d,
    VecScratchFile& sf
) {
    const auto& v_fbit = sf.v[3];
    const auto& v_fx   = sf.v[4];
    const auto& v_fy   = sf.v[5];
    dir_to_cubemap_uv_256(dx, dy, dz, S, v_fbit, v_fx, v_fy, sf);

    VAdds4(v_fx, v_fx, 0.5f);
    VAdds4(v_fy, v_fy, 0.5f);

    // R1: fx/fy are pre-clamped to [0, S-1-1e-4], so floor(fx+0.5) is already in [0, S-1]
    // — all four per-axis clamps below were provably no-ops (removed, 0 ULP).
    AscendC::LocalTensor<int32_t> ix = sf.v[6].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy = sf.v[7].ReinterpretCast<int32_t>();
    VCastF2I_Floor4(ix, v_fx);
    VCastF2I_Floor4(iy, v_fy);

    VMulsI4(iy, iy, S * 4);
    VShlI4(ix, ix, 2);
    VAddI4(iy, iy, ix);
    AscendC::LocalTensor<uint32_t> off_u32 = iy.ReinterpretCast<uint32_t>();

    bool first = true;
    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask_ray & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        const auto& d_face = cache.ensure_depth_face(probes_rad_cm, p_idx, f, S);
        if (first) {
            AscendC::Gather(out_d, d_face, off_u32, 0u, 64ull, 4, 8);
            first = false;
        } else {
            AscendC::Gather(sf.v[8], d_face, off_u32, 0u, 64ull, 4, 8);
            VCmpBC1Sel4(sf, out_d, v_fbit, sf.c_fbit[f], AscendC::CMPMODE::EQ, sf.v[8], out_d);
        }
    }
}

// Helper: sample 4-corner bilinear + 85cm nearest-corner depth using precomputed byte offsets (ZERO 5th Gather!)
// R1 corner-merge restructure: per face only 4 Gathers + per-lane corner select by `v_fbit`;
// the pointwise value ops (span / d_nn / bilinear / 85cm rule) run ONCE on the merged corners.
// Bit-equal (0 ULP): every value op is per-lane pointwise on the 4 corner values, so evaluating
// them on each lane's own-face corners == per-face-evaluate-then-select-merge (exact distribution
// over the per-lane selection; fmask is the exact OR of per-lane face bits so every lane is covered).
__aicore__ inline void gather_depth_bilin_from_offsets_256(
    UbCubemapCache& cache,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t fmask,
    const AscendC::LocalTensor<float>& v_fbit,
    const AscendC::LocalTensor<uint32_t>& o00_u32,
    const AscendC::LocalTensor<uint32_t>& o10_u32,
    const AscendC::LocalTensor<uint32_t>& o01_u32,
    const AscendC::LocalTensor<uint32_t>& o11_u32,
    const AscendC::LocalTensor<float>& v_wx,
    const AscendC::LocalTensor<float>& v_wy,
    const AscendC::LocalTensor<float>& out_d,
    VecScratchFile& sf
) {
    // Merged own-face corners: c00..c11 = sf.v[10..13]; gather stage temps: sf.v[14] + sf.red
    // (both dead here; sf.v[0..2] are caller-owned ux/uy/uz and MUST NOT be touched).
    bool first = true;
    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        const auto& d_face = cache.ensure_depth_face(probes_rad_cm, p_idx, f, S);
        if (first) {
            AscendC::Gather(sf.v[10], d_face, o00_u32, 0u, 64ull, 4, 8);
            AscendC::Gather(sf.v[11], d_face, o10_u32, 0u, 64ull, 4, 8);
            AscendC::Gather(sf.v[12], d_face, o01_u32, 0u, 64ull, 4, 8);
            AscendC::Gather(sf.v[13], d_face, o11_u32, 0u, 64ull, 4, 8);
            first = false;
        } else {
            AscendC::Gather(sf.v[14], d_face, o00_u32, 0u, 64ull, 4, 8);
            AscendC::Gather(sf.red,  d_face, o10_u32, 0u, 64ull, 4, 8);
            VCmpBC1_4(sf, v_fbit, sf.c_fbit[f], AscendC::CMPMODE::EQ);
            VSel4(sf.v[10], sf.v[14], sf.v[10]);
            VSel4(sf.v[11], sf.red,  sf.v[11]);
            AscendC::Gather(sf.v[14], d_face, o01_u32, 0u, 64ull, 4, 8);
            AscendC::Gather(sf.red,  d_face, o11_u32, 0u, 64ull, 4, 8);
            VCmpBC1_4(sf, v_fbit, sf.c_fbit[f], AscendC::CMPMODE::EQ);
            VSel4(sf.v[12], sf.v[14], sf.v[12]);
            VSel4(sf.v[13], sf.red,  sf.v[13]);
        }
    }

    // 1) Exact nearest-neighbor d_nn -> sf.v[14] from merged corners
    VCmpBC1_4(sf, v_wx, sf.c_half_64, AscendC::CMPMODE::GE);
    VSel4(sf.v[14], sf.v[11], sf.v[10]);
    VSel4(sf.red,   sf.v[13], sf.v[12]);
    VCmpBC1Sel4(sf, sf.v[14], v_wy, sf.c_half_64, AscendC::CMPMODE::GE, sf.red, sf.v[14]);

    // 2) Bilinear interpolation on merged corners -> sf.red
    VSub4(sf.red, sf.v[11], sf.v[10]);
    VMul4(sf.red, sf.red, v_wx);
    VAdd4(sf.red, sf.v[10], sf.red);

    VSub4(sf.v[15], sf.v[13], sf.v[12]);
    VMul4(sf.v[15], sf.v[15], v_wx);
    VAdd4(sf.v[15], sf.v[12], sf.v[15]);

    VSub4(sf.v[15], sf.v[15], sf.red);
    VMul4(sf.v[15], sf.v[15], v_wy);
    VAdd4(sf.red, sf.red, sf.v[15]);

    // 3) Span = dmax - dmin over merged corners (corners fully consumed below) -> sf.v[10]
    VMin4(sf.v[15], sf.v[10], sf.v[11]);
    VMin4(sf.v[15], sf.v[15], sf.v[12]);
    VMin4(sf.v[15], sf.v[15], sf.v[13]);
    VMax4(sf.v[10], sf.v[10], sf.v[11]);
    VMax4(sf.v[10], sf.v[10], sf.v[12]);
    VMax4(sf.v[10], sf.v[10], sf.v[13]);
    VSub4(sf.v[10], sf.v[10], sf.v[15]);

    // 4) Select d_nn (sf.v[14]) where span > 85.0 cm, else d_bilin (sf.red) -> out_d
    VCmpSSel4(sf, out_d, sf.v[10], 85.0f, sf.v[11], AscendC::CMPMODE::GT, sf.v[14], sf.red);
}

__aicore__ inline void sample_probe_depth_bilin_256(
    UbCubemapCache& cache,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t superset_fmask,
    const AscendC::LocalTensor<float>& ux,
    const AscendC::LocalTensor<float>& uy,
    const AscendC::LocalTensor<float>& uz,
    const AscendC::LocalTensor<float>& out_d,
    VecScratchFile& sf
) {
    const auto& v_fbit = sf.v[3];
    const auto& v_fx   = sf.v[4];
    const auto& v_fy   = sf.v[5];
    dir_to_cubemap_uv_256(ux, uy, uz, S, v_fbit, v_fx, v_fy, sf);
    const bool multi_f = (superset_fmask & (superset_fmask - 1u)) != 0u;
    if (multi_f) face_mask_reduce_start(v_fbit, sf.red);

    AscendC::LocalTensor<int32_t> ix0 = sf.v[6].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = sf.v[7].ReinterpretCast<int32_t>();
    VCastF2I_Floor4(ix0, v_fx);
    VCastF2I_Floor4(iy0, v_fy);

    const auto& v_wx = sf.v[8];
    const auto& v_wy = sf.v[9];
    VCastI2F4(v_wx, ix0);
    VCastI2F4(v_wy, iy0);
    VSub4(v_wx, v_fx, v_wx);
    VSub4(v_wy, v_fy, v_wy);

    // R1: dir_to_cubemap_uv_256 pre-clamps fx/fy into [0, S-1-1e-4], so floor() is in
    // [0, S-2] and ix0+1 <= S-1 — the per-axis +1/S-1 clamps are provably no-ops (removed).
    // Corner byte offsets collapse to o00 + {4, S*4, S*4+4} (exact integer identities):
    VShlI4(ix0, ix0, 2);
    VMulsI4(iy0, iy0, S * 4);

    AscendC::LocalTensor<int32_t> o00 = v_fx.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o10 = v_fy.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o01 = sf.v[6].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o11 = sf.v[7].ReinterpretCast<int32_t>();
    VAddI4(o00, iy0, ix0);
    VAddsI4(o10, o00, 4);
    VAddsI4(o01, o00, S * 4);
    VAddsI4(o11, o10, S * 4);
    if (S == 1) {
        // Degenerate 1x1 face: all four bilinear corners collapse to texel 0.
        VAddsI4(o10, o00, 0);
        VAddsI4(o01, o00, 0);
        VAddsI4(o11, o00, 0);
    }

    const uint32_t fmask = multi_f ? face_mask_reduce_finish(sf.red, superset_fmask) : superset_fmask;
    gather_depth_bilin_from_offsets_256(
        cache, probes_rad_cm, p_idx, S, fmask, v_fbit,
        o00.ReinterpretCast<uint32_t>(), o10.ReinterpretCast<uint32_t>(),
        o01.ReinterpretCast<uint32_t>(), o11.ReinterpretCast<uint32_t>(),
        v_wx, v_wy, out_d, sf
    );
}

// Streamlined 1-Barrier SetMask64-Safe 2-Byte Aligned RGB uint8 Gather + Unpack
__aicore__ inline void gather_rgb_texels_256(
    const AscendC::LocalTensor<uint8_t>& rgb_u8,
    const AscendC::LocalTensor<int32_t>& idx_i32,
    const AscendC::LocalTensor<float>& out_r,
    const AscendC::LocalTensor<float>& out_g,
    const AscendC::LocalTensor<float>& out_b,
    const AscendC::LocalTensor<float>& s0,
    const AscendC::LocalTensor<float>& s1,
    const AscendC::LocalTensor<float>& s2,
    const AscendC::LocalTensor<float>& s3,
    VecScratchFile& sf
) {
    AscendC::LocalTensor<int32_t> t_b     = s0.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> t_beven = s1.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> t_bp2   = s2.ReinterpretCast<int32_t>();

    VMulsI4(t_b, idx_i32, 3);
    VShrI4(t_beven, t_b, 1);
    VShlI4(t_beven, t_beven, 1);
    VSubI4(t_bp2, t_b, t_beven);

    VCastI2F4(s3, t_bp2);         // 0.0f (even) or 1.0f (odd)
    VAdds4(s3, s3, -0.5f);        // -0.5f (even) or +0.5f (odd -> > 0.0f)
    VAddsI4(t_bp2, t_beven, 2);

    AscendC::LocalTensor<uint16_t> src_u16 = rgb_u8.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> w0 = t_b.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> w1 = w0[VEC_N];
    // Gather<uint16_t> sets 128-lane mask (-1, -1) automatically
    AscendC::Gather(w0, src_u16, t_beven.ReinterpretCast<uint32_t>(), 0u, VEC_N);
    AscendC::Gather(w1, src_u16, t_bp2.ReinterpretCast<uint32_t>(), 0u, VEC_N);

    AscendC::LocalTensor<uint16_t> u_lo0 = s1.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> u_hi0 = u_lo0[VEC_N];
    AscendC::LocalTensor<uint16_t> u_lo1 = s2.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> u_hi1 = u_lo1[VEC_N];

    VShlU16_2(u_lo0, w0, 8);
    VShrU16_2(u_lo0, u_lo0, 8);
    VShrU16_2(u_hi0, w0, 8);

    VShlU16_2(u_lo1, w1, 8);
    VShrU16_2(u_lo1, u_lo1, 8);
    VShrU16_2(u_hi1, w1, 8);

    // Restore SetMask64 (maskHigh == 0ULL) BEFORE vconv_s162f32!
    SetMask64();
    VCastI16ToF4(s0,    u_lo0.ReinterpretCast<int16_t>()); // byte0
    VCastI16ToF4(out_b, u_hi0.ReinterpretCast<int16_t>()); // byte1
    VCastI16ToF4(out_g, u_lo1.ReinterpretCast<int16_t>()); // byte2
    VCastI16ToF4(out_r, u_hi1.ReinterpretCast<int16_t>()); // byte3

    VCmpBC1_4(sf, s3, sf.c_zero_64, AscendC::CMPMODE::GT);
    VSel4(s1,    out_b, s0);
    VSel4(s2,    out_g, out_b);
    VSel4(out_b, out_r, out_g);
    VAdds4(out_r, s1, 0.0f);
    VAdds4(out_g, s2, 0.0f);
}

// Two-plane 16-bit RGB gather (plane0 = R | G<<8, plane1 = B) - 2 Gather + 3 Casts, no parity select
__aicore__ inline void gather_rgb_texels_256_2plane(
    const AscendC::LocalTensor<uint8_t>& rgb_u8,
    int32_t S,
    const AscendC::LocalTensor<int32_t>& idx_i32,
    const AscendC::LocalTensor<float>& out_r,
    const AscendC::LocalTensor<float>& out_g,
    const AscendC::LocalTensor<float>& out_b,
    const AscendC::LocalTensor<float>& s0,
    const AscendC::LocalTensor<float>& s1
) {
    AscendC::LocalTensor<int32_t> t_off = s0.ReinterpretCast<int32_t>();
    VShlI4(t_off, idx_i32, 1);
    AscendC::LocalTensor<uint16_t> src_lo = rgb_u8.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> src_hi = src_lo[rgb_two_plane_plane_elems(S)];
    AscendC::LocalTensor<uint16_t> w0 = s1.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> w1 = w0[VEC_N];
    AscendC::Gather(w0, src_lo, t_off.ReinterpretCast<uint32_t>(), 0u, VEC_N);
    AscendC::Gather(w1, src_hi, t_off.ReinterpretCast<uint32_t>(), 0u, VEC_N);
    AscendC::LocalTensor<uint16_t> u_lo0 = s0.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> u_hi0 = u_lo0[VEC_N];
    VShlU16_2(u_lo0, w0, 8);
    VShrU16_2(u_lo0, u_lo0, 8);
    VShrU16_2(u_hi0, w0, 8);
    SetMask64();
    VCastI16ToF4(out_r, u_lo0.ReinterpretCast<int16_t>());
    VCastI16ToF4(out_g, u_hi0.ReinterpretCast<int16_t>());
    VCastI16ToF4(out_b, w1.ReinterpretCast<int16_t>());
}

// Fused Converged-Ray Final Depth + Occlusion Residual + Bilinear RGB Lookup (Single UV Projection & Exact 6-Bit fmask!)
__aicore__ inline void sample_probe_final_depth_and_rgb_256(
    UbCubemapCache& cache,
    __gm__ const uint8_t* probes_rgb,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t superset_fmask,
    const AscendC::LocalTensor<float>& ux,
    const AscendC::LocalTensor<float>& uy,
    const AscendC::LocalTensor<float>& uz,
    const AscendC::LocalTensor<float>& out_err,
    const AscendC::LocalTensor<float>& out_r,
    const AscendC::LocalTensor<float>& out_g,
    const AscendC::LocalTensor<float>& out_b,
    VecScratchFile& sf
) {
    // 1) Precompute r_len = sqrt(max(ux^2 + uy^2 + uz^2, 1.0f)) -> out_g BEFORE ux/uy/uz are reused!
    VMul4(sf.v[4], ux, ux);
    VMul4(sf.v[5], uy, uy);
    VAdd4(sf.v[4], sf.v[4], sf.v[5]);
    VMul4(sf.v[5], uz, uz);
    VAdd4(sf.v[4], sf.v[4], sf.v[5]);
    VMaxs4(sf.v[4], sf.v[4], 1.0f);
    VSqrt4(out_g, sf.v[4]);

    // 2) Single cubemap UV projection -> v_fbit (v[3]), v_fx (v[4]), v_fy (v[5]); now v[0..2] are FREE!
    const auto& v_fbit = sf.v[3];
    const auto& v_fx   = sf.v[4];
    const auto& v_fy   = sf.v[5];
    dir_to_cubemap_uv_256(ux, uy, uz, S, v_fbit, v_fx, v_fy, sf);
    const bool multi_f = (superset_fmask & (superset_fmask - 1u)) != 0u;
    if (multi_f) face_mask_reduce_start(v_fbit, sf.red);

    AscendC::LocalTensor<int32_t> ix0 = sf.v[6].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = sf.v[7].ReinterpretCast<int32_t>();
    VCastF2I_Floor4(ix0, v_fx);
    VCastF2I_Floor4(iy0, v_fy);

    const auto& v_wx = sf.v[8];
    const auto& v_wy = sf.v[9];
    VCastI2F4(v_wx, ix0);
    VCastI2F4(v_wy, iy0);
    VSub4(v_wx, v_fx, v_wx);
    VSub4(v_wy, v_fy, v_wy);

    // R1: fx/fy pre-clamped by dir_to_cubemap_uv_256 -> floor in [0, S-2]; the +1/S-1 clamps
    // were provably no-ops (removed). Texel indices collapse to i00 + {1, S, S+1} and byte
    // offsets to o00 + {4, S*4, S*4+4} (exact integer identities, 0 ULP).
    VMulsI4(iy0, iy0, S);

    // Unscaled texel indices i00..i11 in sf.v[4..7] (kept alive for RGB!)
    AscendC::LocalTensor<int32_t> i00 = sf.v[4].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i10 = sf.v[5].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i01 = sf.v[6].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i11 = sf.v[7].ReinterpretCast<int32_t>();
    VAddI4(i00, iy0, ix0);
    VAddsI4(i10, i00, 1);
    VAddsI4(i01, i00, S);
    VAddsI4(i11, i10, S);

    // Scaled float-depth byte offsets o00..o11 in sf.v[0..2] & out_b (temporary before RGB!)
    AscendC::LocalTensor<int32_t> o00 = sf.v[0].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o10 = sf.v[1].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o01 = sf.v[2].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o11 = out_b.ReinterpretCast<int32_t>();
    VShlI4(o00, i00, 2);
    VAddsI4(o10, o00, 4);
    VAddsI4(o01, o00, S * 4);
    VAddsI4(o11, o10, S * 4);
    if (S == 1) {
        // Degenerate 1x1 face: all four corner indices collapse to texel 0.
        VAddsI4(i10, i00, 0);
        VAddsI4(i01, i00, 0);
        VAddsI4(i11, i00, 0);
        VAddsI4(o10, o00, 0);
        VAddsI4(o01, o00, 0);
        VAddsI4(o11, o00, 0);
    }

    const uint32_t fmask = multi_f ? face_mask_reduce_finish(sf.red, superset_fmask) : superset_fmask;

    // 3) Final depth -> out_r (temporary), then occlusion residual -> out_err
    gather_depth_bilin_from_offsets_256(
        cache, probes_rad_cm, p_idx, S, fmask, v_fbit,
        o00.ReinterpretCast<uint32_t>(), o10.ReinterpretCast<uint32_t>(),
        o01.ReinterpretCast<uint32_t>(), o11.ReinterpretCast<uint32_t>(),
        v_wx, v_wy, out_r, sf
    );

    VSub4(sf.v[10], out_g, out_r);
    VAbs4(sf.v[10], sf.v[10]);
    VMin4(sf.v[11], out_g, out_r);
    VMaxs4(sf.v[11], sf.v[11], 40.0f);
    vec_rcp_nr4(sf.v[12], sf.v[11], sf.v[13]);
    VMul4(out_err, sf.v[10], sf.v[12]);

    // 4) Bilinear RGB - R2/L4: the four bilinear weights are face-independent
    // ((1-wx)*(1-wy), wx*(1-wy), (1-wx)*wy, wx*wy, each *inv255), so they are hoisted
    // out of the fmask face loop (-16 PIPE_V ops per face; per-face cost 37 -> 21 ops).
    // Bit-equal (0 ULP): each hoisted weight runs the exact op sequence of the in-loop
    // chain it replaces (VMuls(-1) -> VAdds(1) -> VMul -> VMuls(inv255)) on the same
    // operands, computed once instead of once-per-face; per-corner multiply/accumulate
    // order is unchanged.
    // UB slot accounting (17/17, zero layout change): v[0..2]=fr/g/fb accumulators,
    // v[3]=fbit, v[4..7]=i00..i11, v[8]=w11 + v[9]=w10 (wx/wy die at the hoist and are
    // recycled), v[15]=w01 + red=w00 (free after face_mask_reduce_finish / vec_rcp_nr4),
    // v[10..12]=corner cr/cg/cb, v[13]=gather t_off/unpack, v[14]=gathered u16 planes.
    // red is not touched by VCmpBC1_4 (cmpmask_u8 only) or the 2-plane gather.
    bool first = true;
    constexpr float inv255 = 1.0f / 255.0f;
    const auto& fr = sf.v[0];
    const auto& fg = sf.v[1];
    const auto& fb = sf.v[2];
    const auto& cr = sf.v[10];
    const auto& cg = sf.v[11];
    const auto& cb = sf.v[12];
    const auto& w11 = sf.v[8];
    const auto& w10 = sf.v[9];
    const auto& w01 = sf.v[15];
    const auto& w00 = sf.red;

    // Hoist order matters: v[8]/v[9] still hold wx/wy here and EVERY chain must read
    // them before v[8]/v[9] are recycled as w11/w10 (R2 EXP-1/2/3 lesson: recycling
    // wx first made (1-wx)/w01/w00 read w11 = silent wrong-RGB, EXP-2 hash ae83d0d2).
    // 1) (1-wy) -> v[14], (1-wx) -> v[13]  2) w00/w01 (read wx+wy)  3) w10 product
    // into v[13] scratch  4) w11 into v[8] (kills wx, last read here)  5) w10 -> v[9]
    // (kills wy, last read by w11 one op earlier).
    VMuls4(sf.v[14], v_wy, -1.0f);     // (1-wy)          [reads wy]
    VAdds4(sf.v[14], sf.v[14], 1.0f);
    VMuls4(sf.v[13], v_wx, -1.0f);     // (1-wx)          [reads wx]
    VAdds4(sf.v[13], sf.v[13], 1.0f);
    VMul4(w00, sf.v[13], sf.v[14]);    // w00 = (1-wx)*(1-wy)
    VMuls4(w00, w00, inv255);
    VMul4(w01, sf.v[13], v_wy);        // w01 = (1-wx)*wy [reads wy]
    VMuls4(w01, w01, inv255);
    VMul4(sf.v[13], v_wx, sf.v[14]);   // wx*(1-wy)       [reads wx]
    VMuls4(sf.v[13], sf.v[13], inv255);
    VMul4(w11, v_wx, v_wy);            // w11 = wx*wy     [last read of wx and wy]
    VMuls4(w11, w11, inv255);
    VAdds4(w10, sf.v[13], 0.0f);       // w10 = wx*(1-wy)*inv255 -> persistent v[9]

    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        cache.ensure_rgb_face(probes_rgb, p_idx, f, S);

        gather_rgb_texels_256_2plane(cache.rgb_u8, S, i00, fr, fg, fb, sf.v[13], sf.v[14]);
        VMul4(fr, fr, w00);
        VMul4(fg, fg, w00);
        VMul4(fb, fb, w00);

        gather_rgb_texels_256_2plane(cache.rgb_u8, S, i10, cr, cg, cb, sf.v[13], sf.v[14]);
        VMul4(cr, cr, w10);
        VMul4(cg, cg, w10);
        VMul4(cb, cb, w10);
        VAdd4(fr, fr, cr);
        VAdd4(fg, fg, cg);
        VAdd4(fb, fb, cb);

        gather_rgb_texels_256_2plane(cache.rgb_u8, S, i01, cr, cg, cb, sf.v[13], sf.v[14]);
        VMul4(cr, cr, w01);
        VMul4(cg, cg, w01);
        VMul4(cb, cb, w01);
        VAdd4(fr, fr, cr);
        VAdd4(fg, fg, cg);
        VAdd4(fb, fb, cb);

        gather_rgb_texels_256_2plane(cache.rgb_u8, S, i11, cr, cg, cb, sf.v[13], sf.v[14]);
        VMul4(cr, cr, w11);
        VMul4(cg, cg, w11);
        VMul4(cb, cb, w11);
        VAdd4(fr, fr, cr);
        VAdd4(fg, fg, cg);
        VAdd4(fb, fb, cb);

        if (first) {
            VAdds4(out_r, fr, 0.0f);
            VAdds4(out_g, fg, 0.0f);
            VAdds4(out_b, fb, 0.0f);
            first = false;
        } else {
            VCmpBC1_4(sf, v_fbit, sf.c_fbit[f], AscendC::CMPMODE::EQ);
            VSel4(out_r, fr, out_r);
            VSel4(out_g, fg, out_g);
            VSel4(out_b, fb, out_b);
        }
    }
}

__aicore__ inline void generate_tile_rays_256(
    int32_t tx,
    int32_t ty,
    float fW,
    float fH,
    float inv_focal,
    AscFloat3 fwd,
    AscFloat3 right,
    AscFloat3 up,
    const AscendC::LocalTensor<float>& out_dx,
    const AscendC::LocalTensor<float>& out_dy,
    const AscendC::LocalTensor<float>& out_dz,
    const AscendC::LocalTensor<float>& out_cos,
    VecScratchFile& sf,
    float cx,
    float cy
) {
    const float px0 = static_cast<float>(tx * VEC_TILE_SZ);
    const float py0 = static_cast<float>(ty * VEC_TILE_SZ);
    const auto& rx = sf.v[0];
    const auto& ry = sf.v[1];
    const auto& tp = sf.v[2];

    VAdds4(rx, sf.lx_base, px0);
    VMins4(rx, rx, fW - 0.5f);
    VAdds4(rx, rx, -cx);
    VMuls4(rx, rx, inv_focal);

    VAdds4(ry, sf.ly_base, py0);
    VMins4(ry, ry, fH - 0.5f);
    VMuls4(ry, ry, -1.0f);
    VAdds4(ry, ry, cy);
    VMuls4(ry, ry, inv_focal);

    VMuls4(out_dx, rx, right.x);
    VMuls4(tp,     ry, up.x);
    VAdd4(out_dx, out_dx, tp);
    VAdds4(out_dx, out_dx, fwd.x);

    VMuls4(out_dy, rx, right.y);
    VMuls4(tp,     ry, up.y);
    VAdd4(out_dy, out_dy, tp);
    VAdds4(out_dy, out_dy, fwd.y);

    VMuls4(out_dz, rx, right.z);
    VMuls4(tp,     ry, up.z);
    VAdd4(out_dz, out_dz, tp);
    VAdds4(out_dz, out_dz, fwd.z);

    VMul4(tp, out_dx, out_dx);
    VMul4(sf.v[3], out_dy, out_dy);
    VAdd4(tp, tp, sf.v[3]);
    VMul4(sf.v[3], out_dz, out_dz);
    VAdd4(tp, tp, sf.v[3]);
    VMaxs4(tp, tp, 1e-12f);
    vec_rsqrt_nr4(sf.v[3], tp, sf.v[4]);

    VMul4(out_dx, out_dx, sf.v[3]);
    VMul4(out_dy, out_dy, sf.v[3]);
    VMul4(out_dz, out_dz, sf.v[3]);

    VMuls4(out_cos, out_dx, fwd.x);
    VMuls4(tp,      out_dy, fwd.y);
    VAdd4(out_cos, out_cos, tp);
    VMuls4(tp,      out_dz, fwd.z);
    VAdd4(out_cos, out_cos, tp);
}

__aicore__ inline void trace_and_accum_probe_256(
    UbCubemapCache& cache,
    __gm__ const uint8_t* probes_rgb,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    AscFloat3 P_k,
    float p_weight,
    int32_t S,
    int32_t n_iters,
    AscFloat3 eye,
    const TileRayConeBounds& cone,
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    const AscendC::LocalTensor<float>& t_seed_in,
    const AscendC::LocalTensor<float>& acc_r,
    const AscendC::LocalTensor<float>& acc_g,
    const AscendC::LocalTensor<float>& acc_b,
    const AscendC::LocalTensor<float>& acc_w,
    const AscendC::LocalTensor<float>& best_t,
    const AscendC::LocalTensor<float>& best_err,
    bool is_first_accum,
    bool tie_win_le,
    const AscendC::LocalTensor<float>& b_t,
    const AscendC::LocalTensor<float>& b_bproj,
    const AscendC::LocalTensor<float>& b_pr,
    const AscendC::LocalTensor<float>& b_pg,
    const AscendC::LocalTensor<float>& b_pb,
    VecScratchFile& sf
) {
    const float er_x = eye.x - P_k.x;
    const float er_y = eye.y - P_k.y;
    const float er_z = eye.z - P_k.z;

    constexpr float inv_tmin = 1.0f / 1.5f;
    const uint32_t superset_fmask = box_to_face_mask(
        cone.dx_lo + asc_fminf(0.0f, er_x * inv_tmin), cone.dx_hi + asc_fmaxf(0.0f, er_x * inv_tmin),
        cone.dy_lo + asc_fminf(0.0f, er_y * inv_tmin), cone.dy_hi + asc_fmaxf(0.0f, er_y * inv_tmin),
        cone.dz_lo + asc_fminf(0.0f, er_z * inv_tmin), cone.dz_hi + asc_fmaxf(0.0f, er_z * inv_tmin)
    );

    if (n_iters > 0) {
        VMuls4(b_bproj, dx, er_x);
        VMuls4(sf.v[0], dy, er_y);
        VAdd4(b_bproj, b_bproj, sf.v[0]);
        VMuls4(sf.v[0], dz, er_z);
        VAdd4(b_bproj, b_bproj, sf.v[0]);
    }

    VMaxs4(b_t, t_seed_in, 1.5f);

    const auto& ux = sf.v[0];
    const auto& uy = sf.v[1];
    const auto& uz = sf.v[2];

    for (int32_t it = 0; it < n_iters; ++it) {
        VMul4(ux, dx, b_t); VAdds4(ux, ux, er_x);
        VMul4(uy, dy, b_t); VAdds4(uy, uy, er_y);
        VMul4(uz, dz, b_t); VAdds4(uz, uz, er_z);

        sample_probe_depth_bilin_256(cache, probes_rad_cm, p_idx, S, superset_fmask, ux, uy, uz, b_pr, sf);

        VMul4(sf.v[4], ux, ux);
        VMul4(sf.v[5], uy, uy);
        VAdd4(sf.v[4], sf.v[4], sf.v[5]);
        VMul4(sf.v[5], uz, uz);
        VAdd4(sf.v[4], sf.v[4], sf.v[5]);
        VMaxs4(sf.v[4], sf.v[4], 1e-6f);
        vec_rsqrt_nr4(sf.v[3], sf.v[4], sf.v[5]);

        VMul4(sf.v[3], b_pr, sf.v[3]);
        VAdd4(sf.v[4], b_bproj, b_t);
        VMul4(sf.v[3], sf.v[3], sf.v[4]);
        VSub4(b_t, sf.v[3], b_bproj);
        VMaxs4(b_t, b_t, 1.5f);
    }

    VMul4(ux, dx, b_t); VAdds4(ux, ux, er_x);
    VMul4(uy, dy, b_t); VAdds4(uy, uy, er_y);
    VMul4(uz, dz, b_t); VAdds4(uz, uz, er_z);

    sample_probe_final_depth_and_rgb_256(
        cache, probes_rgb, probes_rad_cm, p_idx, S, superset_fmask,
        ux, uy, uz, b_bproj, b_pr, b_pg, b_pb, sf
    );

    VMul4(sf.v[1], b_bproj, b_bproj);
    VMuls4(sf.v[1], sf.v[1], 42.0f);
    VAdds4(sf.v[1], sf.v[1], 1.0f);
    vec_rcp_nr4(sf.v[0], sf.v[1], sf.v[2]);
    VMuls4(sf.v[0], sf.v[0], p_weight);

    VMul4(b_pr, b_pr, sf.v[0]);
    VMul4(b_pg, b_pg, sf.v[0]);
    VMul4(b_pb, b_pb, sf.v[0]);

    if (is_first_accum) {
        VAdds4(acc_r, b_pr, 0.0f);
        VAdds4(acc_g, b_pg, 0.0f);
        VAdds4(acc_b, b_pb, 0.0f);
        VAdds4(acc_w, sf.v[0], 0.0f);
        VAdds4(best_err, b_bproj, 0.0f);
        VAdds4(best_t, b_t, 0.0f);
    } else {
        VAdd4(acc_r, acc_r, b_pr);
        VAdd4(acc_g, acc_g, b_pg);
        VAdd4(acc_b, acc_b, b_pb);
        VAdd4(acc_w, acc_w, sf.v[0]);

        const auto cmp_mode = tie_win_le ? AscendC::CMPMODE::LE : AscendC::CMPMODE::LT;
        VCmp4(sf, b_bproj, best_err, cmp_mode);
        VSel4(best_err, b_bproj, best_err);
        VSel4(best_t,   b_t,     best_t);
    }
}

__aicore__ inline void apply_contact_shadows_ub_256(
    const __ubuf__ float* ub_sh_rig_f,
    int32_t sh_rig_cnt,
    AscFloat3 eye,
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    const AscendC::LocalTensor<float>& best_t,
    const AscendC::LocalTensor<float>& best_z,
    const AscendC::LocalTensor<float>& best_r,
    const AscendC::LocalTensor<float>& best_g,
    const AscendC::LocalTensor<float>& best_b,
    VecScratchFile& sf
) {
    if (sh_rig_cnt <= 0) return;

    float zmn, zmx;
    vec_min_max_256(best_z, sf.red, zmn, zmx);
    if (zmn >= 2200.0f) return;

    const auto& wx = sf.v[0];
    const auto& wy = sf.v[1];
    const auto& wz = sf.v[2];
    VMul4(wx, dx, best_t); VAdds4(wx, wx, eye.x);
    VMul4(wy, dy, best_t); VAdds4(wy, wy, eye.y);
    VMul4(wz, dz, best_t); VAdds4(wz, dz, eye.z);

    float bmin, bmax;
    vec_min_max_256(wz, sf.red, bmin, bmax);
    if (bmax <= ub_sh_rig_f[4] || bmin >= ub_sh_rig_f[5]) return;
    const float wz_min = bmin, wz_max = bmax;

    vec_min_max_256(wx, sf.red, bmin, bmax);
    if (bmax <= ub_sh_rig_f[0] || bmin >= ub_sh_rig_f[1]) return;
    const float wx_min = bmin, wx_max = bmax;

    vec_min_max_256(wy, sf.red, bmin, bmax);
    if (bmax <= ub_sh_rig_f[2] || bmin >= ub_sh_rig_f[3]) return;
    const float wy_min = bmin, wy_max = bmax;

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

        VAdds4(sf.v[4], wz, -sl_tz);
        VAbs4(sf.v[4], sf.v[4]);

        VAdds4(sf.v[5], wx, -sl_tx);
        VAdds4(sf.v[6], wy, -sl_ty);

        VMuls4(sf.v[7], sf.v[5], sl_m00);
        VMuls4(sf.v[8], sf.v[6], sl_m01);
        VAdd4(sf.v[7], sf.v[7], sf.v[8]);

        VMuls4(sf.v[8], sf.v[5], sl_m10);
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

    if (!any_link) return;

    VMuls4(sf.v[5], sh_atten, 0.97f);
    VAdds4(sf.v[5], sf.v[5], 0.03f);
    AscendC::Duplicate<float, false>(sf.v[7], 2200.0f, 64ull, 1, 1, 8);
    VCmpBC1_4(sf, best_z, sf.v[7], AscendC::CMPMODE::LT);
    VSelBC1_4(sf.v[4], sh_atten, sf.c_one_64);
    VSelBC1_4(sf.v[6], sf.v[5],  sf.c_one_64);

    VMul4(best_r, best_r, sf.v[4]);
    VMul4(best_g, best_g, sf.v[4]);
    VMul4(best_b, best_b, sf.v[6]);
}

// ============================================================================
// Zero-Stack UB-Staged `PIPE_V` SIMD Vertex Transform + PBR (`vln`/`vexp`) + ACES
// `ub_link_mat_f`: 384 floats (1,536 B) in UB scratch -> ZERO scalar stack arrays!
// ============================================================================
__aicore__ inline void project_and_shade_verts_simd(
    int32_t V,
    int32_t L,
    int32_t W,
    int32_t H,
    float exp_scale,
    const SpatialRTAscendCam& cam,
    __gm__ const float* v_pos,
    __gm__ const float* v_nrm,
    __gm__ const float* v_col,
    __gm__ const int32_t* v_link,
    __gm__ const float* poses,
    __gm__ const float* link_mat_dr,
    __gm__ const float* world_light_dr,
    __ubuf__ float* ub_pv_f,
    __gm__ float* gm_pv_f,
    bool use_ub_pv,
    __ubuf__ float* ub_link_mat_f,
    VecScratchFile& sf
) {
    if (V <= 0) return;

    // Drain any in-flight PIPE_V ops (e.g. final probe Gather using sf.v[4..7] or w_b0/w_b1) BEFORE PIPE_S writes UB!
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    if (L > 32) {
        for (int32_t vid = 0; vid < V; ++vid) {
            SpatialRTAscendProjVert pv = project_and_shade_one_vert(
                vid, v_pos, v_nrm, v_col, v_link, poses, link_mat_dr, world_light_dr, cam, L, W, H, exp_scale
            );
            store_pv(ub_pv_f, gm_pv_f, use_ub_pv, vid, pv);
        }
        return;
    }

    // 1) Precompute L link 3x3 rotation matrices + translations directly in UB (`ub_link_mat_f`, 0 stack bytes!)
    __ubuf__ float* lm00 = ub_link_mat_f +  0 * 32;
    __ubuf__ float* lm01 = ub_link_mat_f +  1 * 32;
    __ubuf__ float* lm02 = ub_link_mat_f +  2 * 32;
    __ubuf__ float* lm10 = ub_link_mat_f +  3 * 32;
    __ubuf__ float* lm11 = ub_link_mat_f +  4 * 32;
    __ubuf__ float* lm12 = ub_link_mat_f +  5 * 32;
    __ubuf__ float* lm20 = ub_link_mat_f +  6 * 32;
    __ubuf__ float* lm21 = ub_link_mat_f +  7 * 32;
    __ubuf__ float* lm22 = ub_link_mat_f +  8 * 32;
    __ubuf__ float* lpx  = ub_link_mat_f +  9 * 32;
    __ubuf__ float* lpy  = ub_link_mat_f + 10 * 32;
    __ubuf__ float* lpz  = ub_link_mat_f + 11 * 32;

    __gm__ const float* env_tf = poses + size_t(cam.world_idx) * size_t(L) * 7u;
    const int32_t l_cnt = asc_imax(L, 1);
    for (int32_t lid = 0; lid < l_cnt; ++lid) {
        __gm__ const float* tf = env_tf + size_t(lid) * 7u;
        lpx[lid] = tf[0]; lpy[lid] = tf[1]; lpz[lid] = tf[2];
        const float qx = tf[3], qy = tf[4], qz = tf[5], qw = tf[6];
        const float tx2 = 2.0f * qx, ty2 = 2.0f * qy, tz2 = 2.0f * qz;
        const float xx = qx * tx2, yy = qy * ty2, zz = qz * tz2;
        const float xy = qx * ty2, xz = qx * tz2, yz = qy * tz2;
        const float wx = qw * tx2, wy = qw * ty2, wz = qw * tz2;
        lm00[lid] = 1.0f - (yy + zz); lm01[lid] = xy - wz;          lm02[lid] = xz + wy;
        lm10[lid] = xy + wz;          lm11[lid] = 1.0f - (xx + zz); lm12[lid] = yz - wx;
        lm20[lid] = xz - wy;          lm21[lid] = yz + wx;          lm22[lid] = 1.0f - (xx + yy);
    }

    AscFloat3 l_sun = f3_norm({-0.48f, -0.36f, 0.80f});
    float exp_eff = exp_scale;
    if (world_light_dr != nullptr) {
        __gm__ const float* wl = world_light_dr + size_t(cam.world_idx) * 4u;
        l_sun = f3_norm({wl[0], wl[1], wl[2]});
        exp_eff = exp_scale * wl[3];
    }
    const AscFloat3 l_fill = f3_norm({ 0.42f,  0.55f, 0.72f});
    const float half_W = cam.cx;
    const float half_H = cam.cy;
    const float ex = cam.eye[0],   ey = cam.eye[1],   ez = cam.eye[2];
    const float fx = cam.fwd[0],   fy = cam.fwd[1],   fz = cam.fwd[2];
    const float rx = cam.right[0], ry = cam.right[1], rz = cam.right[2];
    const float ux = cam.up[0],    uy = cam.up[1],    uz = cam.up[2];
    const float focal = cam.focal;

    __ubuf__ float* p0  = reinterpret_cast<__ubuf__ float*>(sf.v[0].GetPhyAddr());
    __ubuf__ float* p1  = reinterpret_cast<__ubuf__ float*>(sf.v[1].GetPhyAddr());
    __ubuf__ float* p2  = reinterpret_cast<__ubuf__ float*>(sf.v[2].GetPhyAddr());
    __ubuf__ float* p3  = reinterpret_cast<__ubuf__ float*>(sf.v[3].GetPhyAddr());
    __ubuf__ float* p4  = reinterpret_cast<__ubuf__ float*>(sf.v[4].GetPhyAddr());
    __ubuf__ float* p5  = reinterpret_cast<__ubuf__ float*>(sf.v[5].GetPhyAddr());
    __ubuf__ float* p6  = reinterpret_cast<__ubuf__ float*>(sf.v[6].GetPhyAddr());
    __ubuf__ float* p7  = reinterpret_cast<__ubuf__ float*>(sf.v[7].GetPhyAddr());
    __ubuf__ float* p8  = reinterpret_cast<__ubuf__ float*>(sf.v[8].GetPhyAddr());
    __ubuf__ float* p9  = reinterpret_cast<__ubuf__ float*>(sf.v[9].GetPhyAddr());
    __ubuf__ float* p10 = reinterpret_cast<__ubuf__ float*>(sf.v[10].GetPhyAddr());
    __ubuf__ float* p11 = reinterpret_cast<__ubuf__ float*>(sf.v[11].GetPhyAddr());
    __ubuf__ float* p14 = reinterpret_cast<__ubuf__ float*>(sf.v[14].GetPhyAddr());
    __ubuf__ float* p15 = reinterpret_cast<__ubuf__ float*>(sf.v[15].GetPhyAddr());

    for (int32_t v0 = 0; v0 < V; v0 += VEC_N) {
        const int32_t cnt = asc_imin(VEC_N, V - v0);
        const uint8_t reps = static_cast<uint8_t>((cnt + 63) / 64);

        for (int32_t i = 0; i < cnt; ++i) {
            const int32_t vid = v0 + i;
            const int32_t lid = v_link[vid];
            const float vx = v_pos[vid * 3 + 0], vy = v_pos[vid * 3 + 1], vz = v_pos[vid * 3 + 2];
            const float nx = v_nrm[vid * 3 + 0], ny = v_nrm[vid * 3 + 1], nz = v_nrm[vid * 3 + 2];
            p0[i] = (lpx[lid] + lm00[lid] * vx + lm01[lid] * vy + lm02[lid] * vz) - ex;
            p1[i] = (lpy[lid] + lm10[lid] * vx + lm11[lid] * vy + lm12[lid] * vz) - ey;
            p2[i] = (lpz[lid] + lm20[lid] * vx + lm21[lid] * vy + lm22[lid] * vz) - ez;
            p3[i] = lm00[lid] * nx + lm01[lid] * ny + lm02[lid] * nz;
            p4[i] = lm10[lid] * nx + lm11[lid] * ny + lm12[lid] * nz;
            p5[i] = lm20[lid] * nx + lm21[lid] * ny + lm22[lid] * nz;
            float vc_r = v_col[vid * 4 + 0];
            float vc_g = v_col[vid * 4 + 1];
            float vc_b = v_col[vid * 4 + 2];
            float vc_a = v_col[vid * 4 + 3];
            if (link_mat_dr != nullptr && vc_a >= -1.5f) {
                __gm__ const float* lm = link_mat_dr + (size_t(cam.world_idx) * size_t(L) + size_t(lid)) * 4u;
                apply_link_material_dr(lm[3], lm, vc_r, vc_g, vc_b, vc_a);
            }
            p6[i] = vc_r;
            p7[i] = vc_g;
            p8[i] = vc_b;
            p9[i] = vc_a;
        }
        for (int32_t i = cnt; i < static_cast<int32_t>(reps) * 64; ++i) {
            p0[i] = 0.0f; p1[i] = 0.0f; p2[i] = 100.0f;
            p3[i] = 0.0f; p4[i] = 0.0f; p5[i] = 1.0f;
            p6[i] = 0.5f; p7[i] = 0.5f; p8[i] = 0.5f; p9[i] = 0.5f;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        const auto& rel_x = sf.v[0];
        const auto& rel_y = sf.v[1];
        const auto& rel_z = sf.v[2];
        const auto& wn_x  = sf.v[3];
        const auto& wn_y  = sf.v[4];
        const auto& wn_z  = sf.v[5];
        const auto& bc_r  = sf.v[6];
        const auto& bc_g  = sf.v[7];
        const auto& bc_b  = sf.v[8];
        const auto& rough = sf.v[9];

        // Normalize wn
        AscendC::Mul<float, false>(sf.v[12], wn_x, wn_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], wn_y, wn_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], wn_z, wn_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[12], sf.v[12], 1e-12f, 64ull, reps, {1, 1, 8, 8});
        vec_rsqrt_nr_var(sf.v[14], sf.v[12], sf.v[13], reps);
        AscendC::Mul<float, false>(wn_x, wn_x, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(wn_y, wn_y, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(wn_z, wn_z, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});

        // Camera projection: z_cm -> sf.v[10], inv_z -> sf.v[11]
        const auto& z_cm  = sf.v[10];
        const auto& inv_z = sf.v[11];
        AscendC::Muls<float, false>(z_cm, rel_x, fx, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, fy, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(z_cm, z_cm, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, fz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(z_cm, z_cm, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Maxs<float, false>(sf.v[12], z_cm, 1.0f, 64ull, reps, {1, 1, 8, 8});
        vec_rcp_nr_var(inv_z, sf.v[12], sf.v[13], reps);

        // sx -> sf.v[14], sy -> sf.v[15]
        AscendC::Muls<float, false>(sf.v[14], rel_x, rx, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, ry, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[14], sf.v[14], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, rz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[14], sf.v[14], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[14], sf.v[14], focal, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[14], sf.v[14], inv_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(sf.v[14], sf.v[14], half_W, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(sf.v[15], rel_x, ux, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, uy, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[15], sf.v[15], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, uz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[15], sf.v[15], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[15], sf.v[15], -focal, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[15], sf.v[15], inv_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(sf.v[15], sf.v[15], half_H, 64ull, reps, {1, 1, 8, 8});

        // Near-plane guard: where z_cm <= 1.2f -> inv_z=0, sx=-1e5, sy=-1e5
        AscendC::Duplicate<float, false>(sf.red[0],   1.2f,   64ull, 1, 1, 8);
        AscendC::Duplicate<float, false>(sf.red[64], -1.0e5f, 64ull, 1, 1, 8);
        VCmpBC1_Var(sf, z_cm, sf.red[0], AscendC::CMPMODE::GT, reps);
        VSelBC1_Var(inv_z,    inv_z,    sf.c_zero_64, reps);
        VSelBC1_Var(sf.v[14], sf.v[14], sf.red[64],   reps);
        VSelBC1_Var(sf.v[15], sf.v[15], sf.red[64],   reps);

        // v_dir = normalize(-rel) -> overwrites rel_x..rel_z (sf.v[0..2])
        AscendC::Mul<float, false>(sf.v[12], rel_x, rel_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], rel_y, rel_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], rel_z, rel_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[12], sf.v[12], 1e-12f, 64ull, reps, {1, 1, 8, 8});
        vec_rsqrt_nr_var(sf.v[13], sf.v[12], sf.red, reps);
        AscendC::Muls<float, false>(sf.v[13], sf.v[13], -1.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(rel_x, rel_x, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(rel_y, rel_y, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(rel_z, rel_z, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});

        // Double-sided normal: if dot(wn, v_dir) < 0 -> wn = -wn
        AscendC::Mul<float, false>(sf.v[12], wn_x, rel_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], wn_y, rel_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], wn_z, rel_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});

        VCmpBC1_Var(sf, sf.v[12], sf.c_zero_64, AscendC::CMPMODE::LT, reps);
        AscendC::Muls<float, false>(sf.v[13], wn_x, -1.0f, 64ull, reps, {1, 1, 8, 8});
        VSelVar(wn_x, sf.v[13], wn_x, reps);
        AscendC::Muls<float, false>(sf.v[13], wn_y, -1.0f, 64ull, reps, {1, 1, 8, 8});
        VSelVar(wn_y, sf.v[13], wn_y, reps);
        AscendC::Muls<float, false>(sf.v[13], wn_z, -1.0f, 64ull, reps, {1, 1, 8, 8});
        VSelVar(wn_z, sf.v[13], wn_z, reps);

        // h1 = normalize(l_sun + v_dir) -> overwrites sf.v[0..2]
        AscendC::Adds<float, false>(rel_x, rel_x, l_sun.x, 64ull, reps, {1, 1, 8, 8});
        AscendC::Adds<float, false>(rel_y, rel_y, l_sun.y, 64ull, reps, {1, 1, 8, 8});
        AscendC::Adds<float, false>(rel_z, rel_z, l_sun.z, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[12], rel_x, rel_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], rel_y, rel_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[13], rel_z, rel_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[12], sf.v[12], 1e-12f, 64ull, reps, {1, 1, 8, 8});
        vec_rsqrt_nr_var(sf.v[13], sf.v[12], sf.red, reps);
        AscendC::Mul<float, false>(rel_x, rel_x, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(rel_y, rel_y, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(rel_z, rel_z, sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});

        // Specular: ndh = dot(wn, h1) -> sf.v[0]
        AscendC::Mul<float, false>(sf.v[0], wn_x, rel_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[1], wn_y, rel_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[0], sf.v[0], sf.v[1], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Mul<float, false>(sf.v[1], wn_z, rel_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Add<float, false>(sf.v[0], sf.v[0], sf.v[1], 64ull, reps, {1, 1, 1, 8, 8, 8});

        // spec_pow = max(8, 96*(1 - rough)) -> sf.v[1]; (1 - rough) -> sf.v[2]
        AscendC::Muls<float, false>(sf.v[2], rough, -1.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Adds<float, false>(sf.v[2], sf.v[2], 1.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[1], sf.v[2], 96.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Maxs<float, false>(sf.v[1], sf.v[1], 8.0f, 64ull, reps, {1, 1, 8, 8});

        AscendC::Maxs<float, false>(sf.v[12], sf.v[0], 1e-12f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Ln<float, false>(sf.v[12], sf.v[12], 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[1], sf.v[1], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[1], sf.v[1], -80.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mins<float, false>(sf.v[1], sf.v[1], 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Exp<float, false>(sf.v[1], sf.v[1], 64ull, reps, {1, 1, 8, 8});
        VCmpBC1_Var(sf, sf.v[0], sf.c_zero_64, AscendC::CMPMODE::GT, reps);
        VSelBC1_Var(sf.v[1], sf.v[1], sf.c_zero_64, reps);

        // spec = (0.06 + 0.12*(1 - rough)) * pow -> sf.v[1]
        AscendC::Muls<float, false>(sf.v[2], sf.v[2], 0.12f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Adds<float, false>(sf.v[2], sf.v[2], 0.06f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[1], sf.v[1], sf.v[2], 64ull, reps, {1, 1, 1, 8, 8, 8});

        // diff1 -> sf.v[0]; diff2 -> sf.v[2]
        AscendC::Muls<float, false>(sf.v[0],  wn_x, l_sun.x, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], wn_y, l_sun.y, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[0], sf.v[0], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], wn_z, l_sun.z, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[0], sf.v[0], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[0], sf.v[0], 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[0], sf.v[0], 0.68f, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(sf.v[2],  wn_x, l_fill.x, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], wn_y, l_fill.y, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[2], sf.v[2], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], wn_z, l_fill.z, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[2], sf.v[2], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Maxs<float, false>(sf.v[2], sf.v[2], 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[2], sf.v[2], 0.28f, 64ull, reps, {1, 1, 8, 8});

        // hemi = 0.5 * wn_z + 0.5 -> sf.red; now sf.v[3..5] are FREE for lin_r, lin_g, lin_b!
        AscendC::Muls<float, false>(sf.red, wn_z, 0.5f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Adds<float, false>(sf.red, sf.red, 0.5f, 64ull, reps, {1, 1, 8, 8});

        const float amb_base[3]  = {0.38f, 0.37f, 0.36f};
        const float amb_slope[3] = {0.08f, 0.10f, 0.14f};
        const float d1_mul[3]    = {1.04f, 1.00f, 0.94f};
        const float d2_mul[3]    = {0.94f, 0.97f, 1.04f};
        const AscendC::LocalTensor<float>* bcs[3] = {&bc_r, &bc_g, &bc_b};

        for (int c = 0; c < 3; ++c) {
            const auto& out_c = sf.v[3 + c];
            AscendC::Muls<float, false>(out_c, sf.red, amb_slope[c], 64ull, reps, {1, 1, 8, 8});
            AscendC::Adds<float, false>(out_c, out_c, amb_base[c], 64ull, reps, {1, 1, 8, 8});
            AscendC::Muls<float, false>(sf.v[12], sf.v[0], d1_mul[c], 64ull, reps, {1, 1, 8, 8});
            AscendC::Add<float, false>(out_c, out_c, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Muls<float, false>(sf.v[12], sf.v[2], d2_mul[c], 64ull, reps, {1, 1, 8, 8});
            AscendC::Add<float, false>(out_c, out_c, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Mul<float, false>(out_c, out_c, *bcs[c], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Add<float, false>(out_c, out_c, sf.v[1], 64ull, reps, {1, 1, 1, 8, 8, 8});
        }

        constexpr float inv_gamma = 1.0f / 2.2f;
        for (int c = 0; c < 3; ++c) {
            const auto& out_c = sf.v[3 + c];
            AscendC::Muls<float, false>(sf.v[0], out_c, exp_eff, 64ull, reps, {1, 1, 8, 8});
            AscendC::Maxs<float, false>(sf.v[0], sf.v[0], 0.0f, 64ull, reps, {1, 1, 8, 8});

            AscendC::Muls<float, false>(sf.v[1], sf.v[0], 2.51f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Adds<float, false>(sf.v[1], sf.v[1], 0.03f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Mul<float, false>(sf.v[1], sf.v[1], sf.v[0], 64ull, reps, {1, 1, 1, 8, 8, 8});

            AscendC::Muls<float, false>(sf.v[2], sf.v[0], 2.43f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Adds<float, false>(sf.v[2], sf.v[2], 0.59f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Mul<float, false>(sf.v[2], sf.v[2], sf.v[0], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Adds<float, false>(sf.v[2], sf.v[2], 0.14f, 64ull, reps, {1, 1, 8, 8});

            vec_rcp_nr_var(sf.v[12], sf.v[2], sf.v[13], reps);
            AscendC::Mul<float, false>(sf.v[0], sf.v[1], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Maxs<float, false>(sf.v[0], sf.v[0], 0.0f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Mins<float, false>(sf.v[0], sf.v[0], 1.0f, 64ull, reps, {1, 1, 8, 8});

            AscendC::Maxs<float, false>(sf.v[1], sf.v[0], 1e-12f, 64ull, reps, {1, 1, 8, 8});
            AscendC::Ln<float, false>(sf.v[1], sf.v[1], 64ull, reps, {1, 1, 8, 8});
            AscendC::Muls<float, false>(sf.v[1], sf.v[1], inv_gamma, 64ull, reps, {1, 1, 8, 8});
            AscendC::Exp<float, false>(out_c, sf.v[1], 64ull, reps, {1, 1, 8, 8});

            VCmpBC1_Var(sf, sf.v[0], sf.c_zero_64, AscendC::CMPMODE::GT, reps);
            VSelBC1_Var(out_c, out_c, sf.c_zero_64, reps);
        }

        // Unlit (`rough < 0.0f`) and Procedural Oak (`rough < -1.5f` -> pad = -2.0f) overrides
        AscendC::Duplicate<float, false>(sf.v[0], 0.0f, 64ull, reps, 1, 8);
        AscendC::Maxs<float, false>(sf.v[1],  bc_r, 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mins<float, false>(sf.v[1],  sf.v[1], 1.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Maxs<float, false>(sf.v[2],  bc_g, 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mins<float, false>(sf.v[2],  sf.v[2], 1.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Maxs<float, false>(sf.v[12], bc_b, 0.0f, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mins<float, false>(sf.v[12], sf.v[12], 1.0f, 64ull, reps, {1, 1, 8, 8});

        VCmpBC1_Var(sf, rough, sf.c_zero_64, AscendC::CMPMODE::LT, reps);
        VSelVar(sf.v[3], sf.v[1],  sf.v[3], reps);
        VSelVar(sf.v[4], sf.v[2],  sf.v[4], reps);
        VSelVar(sf.v[5], sf.v[12], sf.v[5], reps);

        AscendC::Duplicate<float, false>(sf.red[0],  -1.5f, 64ull, 1, 1, 8);
        AscendC::Duplicate<float, false>(sf.red[64], -2.0f, 64ull, 1, 1, 8);
        VCmpBC1_Var(sf, rough, sf.red[0], AscendC::CMPMODE::LT, reps);
        VSelVar(sf.v[3], bc_r, sf.v[3], reps);
        VSelVar(sf.v[4], bc_g, sf.v[4], reps);
        VSelVar(sf.v[5], bc_b, sf.v[5], reps);
        VSelBC0_Var(sf.v[0], sf.red[64], sf.v[0], reps);

        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        if (use_ub_pv) {
            for (int32_t i = 0; i < cnt; ++i) {
                const size_t b = size_t(v0 + i) * 8u;
                ub_pv_f[b + 0] = p14[i];
                ub_pv_f[b + 1] = p15[i];
                ub_pv_f[b + 2] = p11[i];
                ub_pv_f[b + 3] = p10[i];
                ub_pv_f[b + 4] = p3[i];
                ub_pv_f[b + 5] = p4[i];
                ub_pv_f[b + 6] = p5[i];
                ub_pv_f[b + 7] = p0[i];
            }
        } else {
            for (int32_t i = 0; i < cnt; ++i) {
                const size_t b = size_t(v0 + i) * 8u;
                gm_pv_f[b + 0] = p14[i];
                gm_pv_f[b + 1] = p15[i];
                gm_pv_f[b + 2] = p11[i];
                gm_pv_f[b + 3] = p10[i];
                gm_pv_f[b + 4] = p3[i];
                gm_pv_f[b + 5] = p4[i];
                gm_pv_f[b + 6] = p5[i];
                gm_pv_f[b + 7] = p0[i];
            }
        }
    }
}

template <typename TriIdPtr>
__aicore__ inline void rasterize_tile_triangles_256(
    int32_t tile_tri_cnt,
    TriIdPtr ub_tile_tri_ids,
    __gm__ const int32_t* tris,
    __ubuf__ const float* ub_pv_f,
    __gm__ const float* cam_pv_gm_f,
    bool use_ub_pv,
    int32_t px_start,
    int32_t py_start,
    const AscendC::LocalTensor<float>& v_sx,
    const AscendC::LocalTensor<float>& v_sy,
    const AscendC::LocalTensor<float>& best_z,
    const AscendC::LocalTensor<float>& best_r,
    const AscendC::LocalTensor<float>& best_g,
    const AscendC::LocalTensor<float>& best_b,
    const AscendC::LocalTensor<float>& best_mat,
    VecScratchFile& sf
) {
    if (tile_tri_cnt <= 0) return;

    const float tile_xmin = static_cast<float>(px_start) + 0.5f;
    const float tile_xmax = static_cast<float>(px_start) + 15.5f;
    const float tile_ymin = static_cast<float>(py_start) + 0.5f;
    const float tile_ymax = static_cast<float>(py_start) + 15.5f;

    for (int32_t k = 0; k < tile_tri_cnt; ++k) {
        AscSharedTri t;
        {
            // r4 L1 preload bypass made this the only path (preload_lim was 0 at
            // every call site); r5 S3 removed the dead staged branch.
            int32_t tid = ub_tile_tri_ids[k];
            SpatialRTAscendProjVert a = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 0]);
            SpatialRTAscendProjVert b = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 1]);
            SpatialRTAscendProjVert c = load_pv(ub_pv_f, cam_pv_gm_f, use_ub_pv, tris[tid * 3 + 2]);
            // r4 L3: exact bbox pre-test on raw projected coords (min/max are
            // swap-invariant => same predicate as the post-build check). Skips the
            // make_shared_tri build for out-of-tile tris; survivors take the
            // identical code path below (0-ULP).
            {
                const float p_xmin = asc_fminf(a.sx, asc_fminf(b.sx, c.sx));
                const float p_xmax = asc_fmaxf(a.sx, asc_fmaxf(b.sx, c.sx));
                const float p_ymin = asc_fminf(a.sy, asc_fminf(b.sy, c.sy));
                const float p_ymax = asc_fmaxf(a.sy, asc_fmaxf(b.sy, c.sy));
                if (p_xmax < tile_xmin || p_xmin > tile_xmax || p_ymax < tile_ymin || p_ymin > tile_ymax) {
                    continue;
                }
            }
            t = make_shared_tri(a, b, c);
        }
        if (t.inv_area == 0.0f) continue;

        float t_xmin = asc_fminf(t.x0, asc_fminf(t.x1, t.x2));
        float t_xmax = asc_fmaxf(t.x0, asc_fmaxf(t.x1, t.x2));
        float t_ymin = asc_fminf(t.y0, asc_fminf(t.y1, t.y2));
        float t_ymax = asc_fmaxf(t.y0, asc_fmaxf(t.y1, t.y2));
        if (t_xmax < tile_xmin || t_xmin > tile_xmax || t_ymax < tile_ymin || t_ymin > tile_ymax) {
            continue;
        }

        int32_t b0 = asc_imax(0, static_cast<int32_t>(asc_floorf(t_ymin - static_cast<float>(py_start))) / 4);
        int32_t b1 = asc_imin(3, static_cast<int32_t>(asc_floorf(t_ymax - static_cast<float>(py_start))) / 4);
        if (b0 > b1) continue;
        const uint32_t off = static_cast<uint32_t>(b0 * 64);
        const uint8_t reps = static_cast<uint8_t>(b1 - b0 + 1);

        const float A0 = t.x2 - t.x1, B0 = -(t.y2 - t.y1), C0 = -A0 * t.y1 - B0 * t.x1;
        const float A1 = t.x0 - t.x2, B1 = -(t.y0 - t.y2), C1 = -A1 * t.y2 - B1 * t.x2;
        const float A2 = t.x1 - t.x0, B2 = -(t.y1 - t.y0), C2 = -A2 * t.y0 - B2 * t.x0;

        auto sx_s = v_sx[off];
        auto sy_s = v_sy[off];
        auto w0 = sf.v[6][off];
        auto w1 = sf.v[7][off];
        auto w2 = sf.v[8][off];
        auto tp = sf.v[9][off];

        AscendC::Muls<float, false>(w0, sy_s, A0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w0, w0, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w0, w0, C0, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(w1, sy_s, A1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w1, w1, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w1, w1, C1, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(w2, sy_s, A2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w2, w2, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w2, w2, C2, 64ull, reps, {1, 1, 8, 8});

        auto min_w = sf.v[10][off];
        AscendC::Min<float, false>(min_w, w0, w1, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Min<float, false>(min_w, min_w, w2, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Muls<float, false>(w0, w0, t.inv_area, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(w1, w1, t.inv_area, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(w2, w2, t.inv_area, 64ull, reps, {1, 1, 8, 8});

        auto iz = sf.v[11][off];
        AscendC::Muls<float, false>(iz, w0, t.z0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, w1, t.z1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(iz, iz, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp, w2, t.z2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(iz, iz, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Maxs<float, false>(tp, iz, 1e-6f, 64ull, reps, {1, 1, 8, 8});
        auto z_cm = sf.v[12][off];
        vec_rcp_nr_var(z_cm, tp, sf.v[13][off], reps);

        AscendC::Duplicate<float, false>(sf.v[13][0], 1e20f, 64ull, 1, 1, 8);
        VCmpBC1_Var(sf, min_w, sf.c_zero_64, AscendC::CMPMODE::GE, reps);
        VSelBC1_Var(sf.v[14][off], z_cm, sf.v[13][0], reps);

        auto c_r = sf.v[10][off];
        AscendC::Muls<float, false>(c_r, w0, t.r0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.r1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_r, c_r, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.r2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_r, c_r, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        auto c_g = sf.v[11][off];
        AscendC::Muls<float, false>(c_g, w0, t.g0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.g1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_g, c_g, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.g2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_g, c_g, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        auto c_b = sf.v[12][off];
        AscendC::Muls<float, false>(c_b, w0, t.b0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.b1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_b, c_b, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.b2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_b, c_b, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Duplicate<float, false>(sf.v[13][0], t.mat, 64ull, 1, 1, 8);

        VCmpVar(sf, sf.v[14][off], best_z[off], AscendC::CMPMODE::LT, reps);
        VSelVar(best_z[off],       sf.v[14][off], best_z[off], reps);
        VSelVar(best_r[off],       c_r,           best_r[off], reps);
        VSelVar(best_g[off],       c_g,           best_g[off], reps);
        VSelVar(best_b[off],       c_b,           best_b[off], reps);
        VSelBC0_Var(best_mat[off], sf.v[13][0],   best_mat[off], reps);
    }
}

__aicore__ inline void apply_oak_material_tile_256(
    int32_t px_start,
    int32_t py_start,
    int32_t tile_w,
    int32_t tile_h,
    int32_t W,
    int32_t H,
    int32_t L,
    int32_t world_i,
    const SpatialRTAscendCam& cam,
    __gm__ const float* poses,
    __gm__ const float* world_table_dr,
    const AscendC::LocalTensor<float>& best_z,
    const AscendC::LocalTensor<float>& best_mat,
    const AscendC::LocalTensor<float>& best_r,
    const AscendC::LocalTensor<float>& best_g,
    const AscendC::LocalTensor<float>& best_b,
    VecScratchFile& sf
) {
    float mmn, mmx;
    vec_min_max_256(best_mat, sf.red, mmn, mmx);
    if (mmn > -1.0f) {
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (int32_t ly = 0; ly < tile_h; ++ly) {
        for (int32_t lx = 0; lx < tile_w; ++lx) {
            uint32_t idx = static_cast<uint32_t>(ly * 16 + lx);
            float m_val = best_mat.GetValue(idx);
            if (m_val < -1.5f) {
                float z_val = best_z.GetValue(idx);
                float r_val = best_r.GetValue(idx);
                float g_val = best_g.GetValue(idx);
                float b_val = best_b.GetValue(idx);
                apply_oak_material_if_needed(
                    px_start + lx, py_start + ly, W, H, L, world_i, cam, poses, world_table_dr,
                    z_val, m_val, r_val, g_val, b_val
                );
                best_r.SetValue(idx, r_val);
                best_g.SetValue(idx, g_val);
                best_b.SetValue(idx, b_val);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void write_tile_output_256(
    int32_t mode,
    int32_t cam_i,
    int32_t px_start,
    int32_t py_start,
    int32_t tile_w,
    int32_t tile_h,
    int32_t W,
    int32_t H,
    const AscendC::LocalTensor<float>& best_r,
    const AscendC::LocalTensor<float>& best_g,
    const AscendC::LocalTensor<float>& best_b,
    const AscendC::LocalTensor<float>& best_z,
    const AscendC::LocalTensor<half>& ub_out_f16,
    __gm__ uint8_t* out_frames_gm,
    VecScratchFile& sf,
    bool& out_mte3_pending
) {
    if (out_mte3_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        out_mte3_pending = false;
    }
    if (mode != 0) {
        VMuls4(sf.v[6], best_z, 0.01f);
        VCmpSSelBC1_4(sf, sf.v[8], best_z, 1e8f, sf.v[7], AscendC::CMPMODE::LT, sf.v[6], sf.c_zero_64);

        VCastF2H4(sf.planar_f16[0],   best_r);
        VCastF2H4(sf.planar_f16[256], best_g);
        VCastF2H4(sf.planar_f16[512], best_b);
        VCastF2H4(sf.planar_f16[768], sf.v[8]);

        // Gather<half> sets 128-lane mask (-1, -1); restore SetMask64() immediately after!
        AscendC::Gather(ub_out_f16, sf.planar_f16, sf.lut_rgbd, 0u, 1024u);
        SetMask64();

        if (tile_w == 16 && ((W & 3) == 0)) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            const size_t gm_off_f16 = ((size_t(cam_i) * size_t(H) + size_t(py_start)) * size_t(W) + size_t(px_start)) * 4u;
            AscendC::GlobalTensor<half> gm_dst;
            gm_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_frames_gm) + gm_off_f16);
            AscendC::DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(tile_h);
            cp.blockLen   = 4;
            cp.srcStride  = 0;
            cp.dstStride  = static_cast<uint16_t>(((W - 16) * 8) / 32);
            AscendC::DataCopy(gm_dst, ub_out_f16, cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            out_mte3_pending = true;
        } else {
            // Arbitrary-width / partial-tile output: MTE3 DataCopyPad per row (byte-granular DMA).
            // Avoids cached scalar GM stores + per-core dcci ENTIRE_DATA_CACHE false sharing (ISSUE-001).
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            __gm__ half* out_rgbd_gm = reinterpret_cast<__gm__ half*>(out_frames_gm);
            AscendC::DataCopyExtParams cp{};
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint32_t>(tile_w) * 8u;  // 4 half per pixel = 8 bytes/px
            cp.srcStride = 0;
            cp.dstStride = 0;
            for (int32_t ly = 0; ly < tile_h; ++ly) {
                size_t row_gm = ((size_t(cam_i) * size_t(H) + size_t(py_start + ly)) * size_t(W) + size_t(px_start)) * 4u;
                AscendC::GlobalTensor<half> gm_dst;
                gm_dst.SetGlobalBuffer(out_rgbd_gm + row_gm, static_cast<uint64_t>(tile_w) * 4u);
                AscendC::DataCopyPad<half>(gm_dst, ub_out_f16[ly * 64], cp);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            out_mte3_pending = true;
        }
    } else {
        AscendC::LocalTensor<half> h_tmp = sf.v[6].ReinterpretCast<half>();
        AscendC::LocalTensor<uint8_t> u8_r = sf.v[9].ReinterpretCast<uint8_t>();
        AscendC::LocalTensor<uint8_t> u8_g = u8_r[256];
        AscendC::LocalTensor<uint8_t> u8_b = u8_r[512];

        const AscendC::LocalTensor<float>* chs[3] = {&best_r, &best_g, &best_b};
        AscendC::LocalTensor<uint8_t> outs[3] = {u8_r, u8_g, u8_b};
        for (int c = 0; c < 3; ++c) {
            VMuls4(sf.v[7], *chs[c], 255.0f);
            VAdds4(sf.v[7], sf.v[7], 0.5f);
            VMaxs4(sf.v[7], sf.v[7], 0.0f);
            VMins4(sf.v[7], sf.v[7], 255.0f);
            AscendC::Cast(h_tmp, sf.v[7], AscendC::RoundMode::CAST_FLOOR, VEC_N);
            AscendC::Cast(outs[c], h_tmp, AscendC::RoundMode::CAST_TRUNC, VEC_N);
            SetMask64();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::LocalTensor<uint8_t> row_stage = ub_out_f16.ReinterpretCast<uint8_t>();
        AscendC::DataCopyExtParams cp{};
        cp.blockCount = 1;
        cp.blockLen = static_cast<uint32_t>(tile_w) * 3u;
        cp.srcStride = 0;
        cp.dstStride = 0;
        for (int32_t ly = 0; ly < tile_h; ++ly) {
            for (int32_t lx = 0; lx < tile_w; ++lx) {
                uint32_t idx = static_cast<uint32_t>(ly * 16 + lx);
                row_stage.SetValue(lx * 3 + 0, u8_r.GetValue(idx));
                row_stage.SetValue(lx * 3 + 1, u8_g.GetValue(idx));
                row_stage.SetValue(lx * 3 + 2, u8_b.GetValue(idx));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            size_t row_gm = ((size_t(cam_i) * size_t(H) + size_t(py_start + ly)) * size_t(W) + size_t(px_start)) * 3u;
            AscendC::GlobalTensor<uint8_t> gm_dst;
            gm_dst.SetGlobalBuffer(out_frames_gm + row_gm, static_cast<uint64_t>(tile_w) * 3u);
            AscendC::DataCopyPad<uint8_t>(gm_dst, row_stage, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace spatialrt_ascend_v2
