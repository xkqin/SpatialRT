// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Exact-math 256-lane SIMD for UHD (S>128) Mode B.
// Software IEEE-754 correctly-rounded fma / div / sqrt matching scalar AIV
// instructions (MADD.f32/DIV.f32/SQRT.f32) bit-for-bit.
#pragma once
#include "splitspace_ascend910b_vec_v2.h"

namespace spatialrt_ascend_uhd {
using namespace spatialrt_ascend_dev;
using namespace spatialrt_ascend_v2;

// Extra UB scratch planes carved out of the tail of the 128 KB shared depth/RGB buffer.
// Full-face mode requires S*S*4 <= UHD_SCRATCH_OFFSET_BYTES and (S*S & 7) == 0
// (i.e. S is a multiple of 4, max S = 168); S<=256 with S%32==0 uses the row-strip cache, others fall back to scalar.
constexpr uint32_t UHD_BUF_BYTES = 131072u;          // 128 KB big-face/strip buffer
constexpr uint32_t UHD_SCRATCH_BYTES = 16u * 1024u;  // 16 x 1 KB scratch planes (us.v[0..15])
constexpr uint32_t UHD_SCRATCH_OFFSET_BYTES = UHD_BUF_BYTES - UHD_SCRATCH_BYTES; // 114688
static_assert(UHD_SCRATCH_OFFSET_BYTES == 114688u, "UHD scratch offset must match kernel UB layout");
struct UhdScratch {
    AscendC::LocalTensor<float> v[16];
    __aicore__ inline void init(AscendC::TBuf<AscendC::TPosition::VECCALC>& buf) {
        for (int i = 0; i < 16; ++i) {
            v[i] = buf.GetWithOffset<float>(VEC_N, UHD_SCRATCH_OFFSET_BYTES + static_cast<uint32_t>(i) * 1024u);
        }
    }
};

// Shared tail of exact FMA: inputs p=s4, ep=s1 (TwoProd result), c.
// Updates h/f/v and rounds to dst. 6 scratch planes us.v[0..5].
__aicore__ inline void UhdFmaFinish(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& c,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& s0 = us.v[0]; const auto& s1 = us.v[1];
    const auto& s2 = us.v[2]; const auto& s3 = us.v[3];
    const auto& s4 = us.v[4]; const auto& s5 = us.v[5];
    // TwoSum(c, p) -> ss=s0, es=s3 (p=s4 dead afterwards)
    VAdd4(s0, c, s4);
    VSub4(s2, s0, c);
    VSub4(s5, s0, s2);
    VSub4(s3, c, s5);
    VSub4(s4, s4, s2);
    VAdd4(s3, s3, s4);
    // TwoSum(es, ep) -> u=s2, v=s5
    VAdd4(s2, s3, s1);
    VSub4(s4, s2, s3);
    VSub4(s5, s2, s4);
    VSub4(s3, s3, s5);
    VSub4(s1, s1, s4);
    VAdd4(s5, s3, s1);
    // TwoSum(ss, u) -> h=s3, f=s4  (exact result = h + f + v)
    VAdd4(s3, s0, s2);
    VSub4(s4, s3, s0);
    VSub4(s1, s3, s4);
    VSub4(s0, s0, s1);
    VSub4(s2, s2, s4);
    VAdd4(s4, s0, s2);

    // Value-ordered neighbors of h: hi = next float above (s2), lo -> dst.
    AscendC::LocalTensor<int32_t> s0i = s0.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> s1i = s1.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> s3i = s3.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> s5i = s5.ReinterpretCast<int32_t>();
    VAddsI4(s0i, s3i, 1);   // bits+1
    VAddsI4(s1i, s3i, -1);  // bits-1
    // Negative nonzero: bits-1 is next higher value, bits+1 next lower.
    VCmpBC1_4(sf, s3, sf.c_zero_64, AscendC::CMPMODE::LT);
    VSel4(s2, s1, s0);      // hi -> s2
    VSel4(dst, s0, s1);     // lo -> dst
    // h == +/-0: neighbors are +/-min_subnormal.
    VDup4(s0, 0.0f);
    VAddsI4(s0i, s0i, 1);   // +min_subnormal
    VMuls4(s1, s0, -1.0f);  // -min_subnormal
    VCmpBC1_4(sf, s3, sf.c_zero_64, AscendC::CMPMODE::EQ);
    VSel4(s2, s0, s2);
    VSel4(dst, s1, dst);

    // Sign of (h + gap) - exact_result; exact_result = h + f + v (v=s5).
    VSub4(s0, s2, s3); VMuls4(s0, s0, 0.5f);   // gap_hi = (hi-h)*0.5
    VSub4(s0, s4, s0); VAdd4(s0, s0, s5);      // sgn_up
    VSub4(s1, s3, dst); VMuls4(s1, s1, 0.5f);  // gap_lo = (h-lo)*0.5
    VAdd4(s1, s4, s1); VAdd4(s1, s1, s5);      // sgn_dn

    // Round-to-even tie handling folded into thresholds:
    //   up:   sgn_up > (odd ? -min_subnormal : 0)  <=> sgn_up>0 or (==0 && odd)
    //   down: sgn_dn < (odd ? +min_subnormal : 0)  <=> sgn_dn<0 or (==0 && odd)
    VShlI4(s5i, s3i, 31);
    VShrI4(s5i, s5i, 31);                      // 0 or -1
    VMulsI4(s4.ReinterpretCast<int32_t>(), s5i, 2147483647);  // t_up bits 0 or 0x80000001
    VMulsI4(s5i, s5i, -1);                     // t_dn bits 0 or 0x00000001
    // res = h stays in s3; select hi / lo directly into dst.
    VCmp4(sf, s0, s4, AscendC::CMPMODE::GT);
    VSel4(s3, s2, s3);
    VCmp4(sf, s1, s5, AscendC::CMPMODE::LT);
    VSel4(dst, dst, s3);
}

// Correctly-rounded fma(a,b,c): IEEE-754 RN_f32(a*b + c), matching scalar
// MADD.f32 bit-for-bit (including exact-halfway ties with tiny addend).
// Uses 6 scratch planes us.v[0..5]; dst may alias any of a,b,c, and must not
// alias us.v[0..5].
__aicore__ inline void UhdFma(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    const AscendC::LocalTensor<float>& c,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& s0 = us.v[0]; const auto& s1 = us.v[1];
    const auto& s2 = us.v[2]; const auto& s3 = us.v[3];
    const auto& s4 = us.v[4]; const auto& s5 = us.v[5];
    // Bit-truncation split (12+12 bits exact): ah -> s0, al -> s1
    VShrI4(s0.ReinterpretCast<int32_t>(), a.ReinterpretCast<int32_t>(), 12);
    VShlI4(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), 12);
    VSub4(s1, a, s0);
    // split b -> s2=bh, s3=bl
    VShrI4(s2.ReinterpretCast<int32_t>(), b.ReinterpretCast<int32_t>(), 12);
    VShlI4(s2.ReinterpretCast<int32_t>(), s2.ReinterpretCast<int32_t>(), 12);
    VSub4(s3, b, s2);
    // p = a*b -> s4, ep -> s1 (vmadd is two-step rounding, bit-identical to
    // vmul+vadd, used to fuse the 3 ep add pairs into single instructions)
    VMul4(s4, a, b);
    VMul4(s5, s0, s2); VSub4(s5, s5, s4);
    AscendC::FusedMulAdd<float, false>(s0, s3, s5, 64ull, 4, {1, 1, 1, 8, 8, 8});
    AscendC::FusedMulAdd<float, false>(s2, s1, s0, 64ull, 4, {1, 1, 1, 8, 8, 8});
    AscendC::FusedMulAdd<float, false>(s1, s3, s2, 64ull, 4, {1, 1, 1, 8, 8, 8});
    UhdFmaFinish(dst, c, sf, us);
}

// Specialized exact FMA for b an exact small non-negative integer (<=4095,
// e.g. RGB channel 0..255 as float): TwoProd(b) needs no split/terms.
__aicore__ inline void UhdFmaIntB(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    const AscendC::LocalTensor<float>& c,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& s0 = us.v[0]; const auto& s1 = us.v[1];
    const auto& s4 = us.v[4]; const auto& s5 = us.v[5];
    VShrI4(s0.ReinterpretCast<int32_t>(), a.ReinterpretCast<int32_t>(), 12);
    VShlI4(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), 12);
    VSub4(s1, a, s0);
    VMul4(s4, a, b);
    VMul4(s5, s0, b); VSub4(s5, s5, s4);
    AscendC::FusedMulAdd<float, false>(s1, b, s5, 64ull, 4, {1, 1, 1, 8, 8, 8});
    UhdFmaFinish(dst, c, sf, us);
}

// Correctly-rounded a/b (positive finite normal operands), 6 scratch planes us.v[0..5].
// dst must be distinct from a and b.
__aicore__ inline void UhdDiv(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& s0 = us.v[0]; const auto& s1 = us.v[1];
    const auto& s2 = us.v[2]; const auto& s3 = us.v[3];
    const auto& s4 = us.v[4]; const auto& s5 = us.v[5];
    AscendC::Div<float, false>(dst, a, b, 64ull, 4, {1, 1, 1, 8, 8, 8});
    // TwoProd(dst, b): qh=s0, ql=s1, bh=s2, bl=s3, p=s4, ep=s5
    VShrI4(s0.ReinterpretCast<int32_t>(), dst.ReinterpretCast<int32_t>(), 12);
    VShlI4(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), 12);
    VSub4(s1, dst, s0);
    VShrI4(s2.ReinterpretCast<int32_t>(), b.ReinterpretCast<int32_t>(), 12);
    VShlI4(s2.ReinterpretCast<int32_t>(), s2.ReinterpretCast<int32_t>(), 12);
    VSub4(s3, b, s2);
    VMul4(s4, dst, b);
    VMul4(s5, s0, s2); VSub4(s5, s5, s4);
    VMul4(s0, s0, s3); VAdd4(s5, s5, s0);
    VMul4(s2, s1, s2); VAdd4(s5, s5, s2);
    VMul4(s1, s1, s3); VAdd4(s5, s5, s1);
    // residual = a - (p + ep)
    // TwoSum(a, -p) -> ss=s1, es=s3
    VMuls4(s0, s4, -1.0f);
    VAdd4(s1, a, s0);
    VSub4(s2, s1, a);
    VSub4(s3, s1, s2);
    VSub4(s0, s0, s2);
    VSub4(s2, a, s3);
    VAdd4(s3, s2, s0);
    // TwoSum(ss, -ep) -> rh=s2, rl=s1(+es)
    VMuls4(s0, s5, -1.0f);
    VAdd4(s2, s1, s0);
    VSub4(s4, s2, s1);     // bb (p dead)
    VSub4(s0, s0, s4);     // (-ep) - bb
    VSub4(s5, s2, s4);     // s - bb (ep dead)
    VSub4(s1, s1, s5);     // ss - (s-bb)
    VAdd4(s1, s1, s0);
    VAdd4(s1, s1, s3);     // rl += es
    // threshold = b * half_ulp(q0)
    AscendC::LocalTensor<int32_t> qi = dst.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> e = s3.ReinterpretCast<int32_t>();
    VShrI4(e, qi, 23); VAddsI4(e, e, -24); VShlI4(e, e, 23);
    VMul4(s4, b, s3.ReinterpretCast<float>());
    VAbs4(s0, s2);         // |rh|
    AscendC::LocalTensor<int32_t> up = s3.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> dn = s5.ReinterpretCast<int32_t>();
    VAddsI4(up, qi, 1);
    VAddsI4(dn, qi, -1);
    VCmpBC1_4(sf, s2, sf.c_zero_64, AscendC::CMPMODE::LT);
    VSel4(s1, dn.ReinterpretCast<float>(), up.ReinterpretCast<float>());
    // Exact halfway is impossible for a quotient of two binary floats (the reduced
    // denominator is either not a power of two, or the result is exactly representable),
    // so a strict GT comparison already produces the unique correctly-rounded result.
    VCmp4(sf, s0, s4, AscendC::CMPMODE::GT);
    VSel4(s2, s1, dst);
    VAdds4(dst, s2, 0.0f);
    // exact zero numerator must yield +0 regardless of exponent bit tricks
    VCmpBC1_4(sf, a, sf.c_zero_64, AscendC::CMPMODE::EQ);
    VSelBC0_4(s0, sf.c_zero_64, dst);
    VAdds4(dst, s0, 0.0f);
}

// Correctly-rounded sqrt(b) (positive finite normal), 6 scratch planes us.v[0..5].
// dst must be distinct from b.
__aicore__ inline void UhdSqrt(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& b,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& s0 = us.v[0]; const auto& s1 = us.v[1];
    const auto& s2 = us.v[2]; const auto& s3 = us.v[3];
    const auto& s4 = us.v[4]; const auto& s5 = us.v[5];
    VSqrt4(dst, b);
    // split dst -> sh=s0, sl=s1
    VShrI4(s0.ReinterpretCast<int32_t>(), dst.ReinterpretCast<int32_t>(), 12);
    VShlI4(s0.ReinterpretCast<int32_t>(), s0.ReinterpretCast<int32_t>(), 12);
    VSub4(s1, dst, s0);
    // p = dst*dst -> s2
    VMul4(s2, dst, dst);
    // ep -> s3
    VMul4(s3, s0, s0); VSub4(s3, s3, s2);
    VMul4(s4, s0, s1); VAdd4(s3, s3, s4); VAdd4(s3, s3, s4);
    VMul4(s4, s1, s1); VAdd4(s3, s3, s4);
    // residual = b - (p+ep)
    // TwoSum(b, -p) -> ss=s1, es=s5
    VMuls4(s0, s2, -1.0f);
    VAdd4(s1, b, s0);
    VSub4(s4, s1, b);
    VSub4(s5, s1, s4);
    VSub4(s0, s0, s4);
    VSub4(s4, b, s5);
    VAdd4(s5, s4, s0);
    // TwoSum(ss, -ep) -> rh=s4, rl=s1
    VMuls4(s0, s3, -1.0f);
    VAdd4(s4, s1, s0);
    VSub4(s2, s4, s1);
    VSub4(s0, s0, s2);
    VSub4(s3, s4, s2);
    VSub4(s1, s1, s3);
    VAdd4(s1, s1, s0);
    VAdd4(s1, s1, s5);
    // threshold = dst * ulp(dst)
    AscendC::LocalTensor<int32_t> qi = dst.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> e = s3.ReinterpretCast<int32_t>();
    VShrI4(e, qi, 23); VAddsI4(e, e, -23); VShlI4(e, e, 23);
    VMul4(s2, dst, s3.ReinterpretCast<float>());
    VAbs4(s0, s4);
    AscendC::LocalTensor<int32_t> up = s3.ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> dn = s5.ReinterpretCast<int32_t>();
    VAddsI4(up, qi, 1);
    VAddsI4(dn, qi, -1);
    VCmpBC1_4(sf, s4, sf.c_zero_64, AscendC::CMPMODE::LT);
    VSel4(s1, dn.ReinterpretCast<float>(), up.ReinterpretCast<float>());
    // Exact halfway is impossible for sqrt of a binary float (its square would need
    // 50 significant bits and could not be a 24-bit float), so strict GT is exact.
    VCmp4(sf, s0, s2, AscendC::CMPMODE::GT);
    VSel4(s4, s1, dst);
    VAdds4(dst, s4, 0.0f);
}

// Per-face row range for strip-mode face cache (S=192/256 where a full face
// exceeds the 128 KB UB depth buffer). Returns false if face has no lanes or
// the masked range is invalid (caller falls back to scalar tile).
__aicore__ inline bool compute_face_y_range_strip(
    const AscendC::LocalTensor<float>& ycoord,
    const AscendC::LocalTensor<float>& vf,
    int32_t f,
    int32_t S,
    const AscendC::LocalTensor<float>& bigpos,
    const AscendC::LocalTensor<float>& bigneg,
    const AscendC::LocalTensor<float>& masked,
    const AscendC::LocalTensor<float>& redbuf,
    VecScratchFile& sf,
    bool bilinear,
    int32_t& out_y0,
    int32_t& out_y1
) {
    VDup4(bigpos, 1.0e30f);
    VDup4(bigneg, -1.0e30f);
    VCmpBC1_4(sf, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ);
    VSel4(masked, ycoord, bigpos);
    float mn = 0.0f, mx_dummy = 0.0f;
    vec_min_max_256(masked, redbuf, mn, mx_dummy);
    VCmpBC1_4(sf, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ);
    VSel4(masked, ycoord, bigneg);
    float mn_dummy = 0.0f, mx = 0.0f;
    vec_min_max_256(masked, redbuf, mn_dummy, mx);
    if (mn > 1.0e20f || mx < -1.0e20f) return false;
    int32_t y0 = static_cast<int32_t>(mn);
    int32_t y1 = static_cast<int32_t>(mx) + (bilinear ? 1 : 0);
    if (y0 < 0) y0 = 0;
    if (y1 > S - 1) y1 = S - 1;
    if (y1 < y0) y1 = y0;
    out_y0 = y0; out_y1 = y1;
    return true;
}

__aicore__ inline void prep_strip_offset(
    const AscendC::LocalTensor<float>& out_f,
    const AscendC::LocalTensor<float>& scratch_f,
    const AscendC::LocalTensor<float>& zero_f,
    const AscendC::LocalTensor<int32_t>& g_off,
    int32_t base_off,
    const AscendC::LocalTensor<float>& vf,
    int32_t f,
    VecScratchFile& sf
) {
    AscendC::LocalTensor<int32_t> tmp_i = scratch_f.ReinterpretCast<int32_t>();
    VAddsI4(tmp_i, g_off, -base_off);
    VDup4(zero_f, 0.0f);
    VCmpBC1_4(sf, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ);
    VSel4(out_f, scratch_f, zero_f);
}

__aicore__ inline void dir_uv_exact_256(
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    int32_t S,
    const AscendC::LocalTensor<float>& of,
    const AscendC::LocalTensor<float>& ox,
    const AscendC::LocalTensor<float>& oy,
    VecScratchFile& sf,
    UhdScratch& us
) {
    const auto& ax = us.v[6];  const auto& ay = us.v[7];  const auto& az = us.v[8];
    const auto& nx = us.v[9];  const auto& ny = us.v[10];
    const auto& den = us.v[11]; const auto& mx = us.v[12];
    const auto& cand = us.v[13]; const auto& rxc = us.v[14];
    const auto& tmp = us.v[15];
    const auto& crx = sf.v[5];

    VAbs4(ax, dx); VAbs4(ay, dy); VAbs4(az, dz);
    VMuls4(nx, dx, -1.0f); VMuls4(ny, dy, -1.0f);

    // Z-major base: dz>=0 face4 (16): rx=dy, ry=-dx; else face5 (32): rx=dy, ry=dx
    VAdds4(rxc, dy, 0.0f);
    VAdds4(den, az, 0.0f);
    VCmpBC1_4(sf, dz, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(of, sf.c_fbit[4], sf.c_fbit[5]);
    VSel4(tmp, nx, dx);

    // Y-major override when ay >= max(ax,az)
    VCmpBC1_4(sf, dy, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(cand, sf.c_fbit[2], sf.c_fbit[3]);
    VSel4(crx, nx, dx);
    VMax4(mx, ax, az);
    VCmp4(sf, ay, mx, AscendC::CMPMODE::GE);
    VSel4(of, cand, of);
    // save chosen rx candidate before overwriting? rxc = current rx (dy); candidate in nx
    VSel4(rxc, crx, rxc);
    VSel4(tmp, dz, tmp); // tmp currently ry (-dx/dx); update to dz
    VSel4(den, ay, den);

    // X-major override when ax >= max(ay,az)
    VCmpBC1_4(sf, dx, sf.c_zero_64, AscendC::CMPMODE::GE);
    VSelBC01_4(cand, sf.c_fbit[0], sf.c_fbit[1]);
    VSel4(crx, dy, ny); // candidate rx
    VMax4(mx, ay, az);
    VCmp4(sf, ax, mx, AscendC::CMPMODE::GE);
    VSel4(of, cand, of);
    VSel4(rxc, crx, rxc);
    VSel4(tmp, dz, tmp);
    VSel4(den, ax, den);

    // tmp = ry signed numerator; rxc = rx signed numerator
    // inv = 1 / max(den, 1e-6)
    VMaxs4(den, den, 1e-6f);
    VDup4(sf.v[3], 1.0f);
    UhdDiv(sf.v[4], sf.v[3], den, sf, us);
    VMul4(rxc, rxc, sf.v[4]);
    VMul4(tmp, tmp, sf.v[4]);

    const float hs = 0.5f * static_cast<float>(S);
    const float max_uv = static_cast<float>(S - 1) - 1e-4f;
    // fx = fma(hs, 1 + rx, -0.5), clamp
    VAdds4(rxc, rxc, 1.0f);
    VDup4(sf.v[3], hs);
    VDup4(sf.v[4], -0.5f);
    UhdFma(ox, sf.v[3], rxc, sf.v[4], sf, us);
    // fy = fma(hs, 1 - ry, -0.5), clamp
    VMuls4(tmp, tmp, -1.0f);
    VAdds4(tmp, tmp, 1.0f);
    UhdFma(oy, sf.v[3], tmp, sf.v[4], sf, us);
    VMaxs4(ox, ox, 0.0f);
    VMins4(ox, ox, max_uv);
    VMaxs4(oy, oy, 0.0f);
    VMins4(oy, oy, max_uv);
}

__aicore__ inline void sample_depth_exact(
    UbCubemapCache& cache,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t superset_fmask,
    const AscendC::LocalTensor<float>& ux,
    const AscendC::LocalTensor<float>& uy,
    const AscendC::LocalTensor<float>& uz,
    const AscendC::LocalTensor<float>& out_d,
    VecScratchFile& sf,
    UhdScratch& us
) {
    if (cache.strip_overflow) return;
    const auto& vf = sf.v[0];
    const auto& fx = sf.v[1];
    const auto& fy = sf.v[2];
    dir_uv_exact_256(ux, uy, uz, S, vf, fx, fy, sf, us);
    const bool strip = cache.strip_mode;
    if (strip) VAdds4(sf.v[13], fy, 0.0f);
    const bool multi_f = (superset_fmask & (superset_fmask - 1u)) != 0u;
    if (multi_f) face_mask_reduce_start(vf, sf.red);

    AscendC::LocalTensor<int32_t> ix0 = sf.v[3].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = sf.v[4].ReinterpretCast<int32_t>();
    const auto& wx = sf.v[5];
    const auto& wy = sf.v[6];
    VCastF2I_Floor4(ix0, fx);
    VCastF2I_Floor4(iy0, fy);
    VCastI2F4(wx, ix0);
    VCastI2F4(wy, iy0);
    VSub4(wx, fx, wx);
    VSub4(wy, fy, wy);

    AscendC::LocalTensor<int32_t> ix1 = sf.v[7].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy1 = sf.v[8].ReinterpretCast<int32_t>();
    VAddsI4(ix1, ix0, 1); VMinsI4(ix1, ix1, S - 1);
    VAddsI4(iy1, iy0, 1); VMinsI4(iy1, iy1, S - 1);
    VShlI4(ix0, ix0, 2); VShlI4(ix1, ix1, 2);
    VMulsI4(iy0, iy0, S * 4); VMulsI4(iy1, iy1, S * 4);
    AscendC::LocalTensor<int32_t> o00 = sf.v[9].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o10 = sf.v[10].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o01 = sf.v[11].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> o11 = sf.v[12].ReinterpretCast<int32_t>();
    VAddI4(o00, iy0, ix0); VAddI4(o10, iy0, ix1);
    VAddI4(o01, iy1, ix0); VAddI4(o11, iy1, ix1);

    const uint32_t fmask = multi_f ? face_mask_reduce_finish(sf.red, superset_fmask) : superset_fmask;

    const auto& d00 = us.v[6]; const auto& d10 = us.v[7];
    const auto& d01 = us.v[8]; const auto& d11 = us.v[9];
    const auto& t1 = us.v[10]; const auto& w10 = us.v[11];
    const auto& w00 = us.v[12]; const auto& w01 = us.v[13];
    const auto& w11 = us.v[14]; const auto& t2 = us.v[15];
    const auto& minv = sf.v[1]; const auto& maxv = sf.v[2];
    const auto& span = sf.v[3]; const auto& nn = sf.v[4];
    const auto& acc = sf.v[7]; const auto& val = sf.v[8];
    bool first = true;
    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        if (strip) {
            int32_t sy0 = 0, sy1 = 0;
            if (!compute_face_y_range_strip(sf.v[13], vf, f, S,
                                            us.v[0], us.v[1], us.v[2], us.v[3], sf, true, sy0, sy1)) {
                cache.strip_overflow = true;
                return;
            }
            const auto& df = cache.ensure_depth_strip(probes_rad_cm, p_idx, f, S, sy0, sy1);
            if (cache.strip_overflow) return;
            const int32_t base_off = sy0 * S * 4;
            prep_strip_offset(us.v[2], us.v[0], us.v[1], o00, base_off, vf, f, sf);
            AscendC::Gather(d00, df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            prep_strip_offset(us.v[2], us.v[0], us.v[1], o10, base_off, vf, f, sf);
            AscendC::Gather(d10, df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            prep_strip_offset(us.v[2], us.v[0], us.v[1], o01, base_off, vf, f, sf);
            AscendC::Gather(d01, df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            prep_strip_offset(us.v[2], us.v[0], us.v[1], o11, base_off, vf, f, sf);
            AscendC::Gather(d11, df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
        } else {
            const auto& df = cache.ensure_depth_face(probes_rad_cm, p_idx, f, S);
            AscendC::Gather(d00, df, o00.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            AscendC::Gather(d10, df, o10.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            AscendC::Gather(d01, df, o01.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
            AscendC::Gather(d11, df, o11.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
        }

        VMin4(minv, d00, d10); VMin4(minv, minv, d01); VMin4(minv, minv, d11);
        VMax4(maxv, d00, d10); VMax4(maxv, maxv, d01); VMax4(maxv, maxv, d11);
        VSub4(span, maxv, minv);

        VCmpBC1_4(sf, wx, sf.c_half_64, AscendC::CMPMODE::GE);
        VSel4(nn, d10, d00);
        VSel4(val, d11, d01);
        VCmpBC1Sel4(sf, nn, wy, sf.c_half_64, AscendC::CMPMODE::GE, val, nn);

        // Scalar weight order: w10=wx*(1-wy), w00=(1-wx)*(1-wy), w01=(1-wx)*wy, w11=wx*wy
        VMuls4(t1, wx, -1.0f); VAdds4(t1, t1, 1.0f);
        VMuls4(t2, wy, -1.0f); VAdds4(t2, t2, 1.0f);
        VMul4(w10, wx, t2);
        VMul4(w00, t1, t2);
        VMul4(w01, t1, wy);
        VMul4(w11, wx, wy);

        // Scalar contraction sequence: acc = w10*d10; +w00*d00; +w01*d01; +w11*d11
        VMul4(acc, w10, d10);
        UhdFma(acc, w00, d00, acc, sf, us);
        UhdFma(acc, w01, d01, acc, sf, us);
        UhdFma(acc, w11, d11, acc, sf, us);
        VCmpSSel4(sf, val, span, 85.0f, us.v[10], AscendC::CMPMODE::GT, nn, acc);
        if (first) {
            VAdds4(out_d, val, 0.0f);
            first = false;
        } else {
            VCmpBC1Sel4(sf, out_d, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, val, out_d);
        }
    }
}

__aicore__ inline void sample_rgb_exact(
    UbCubemapCache& cache,
    __gm__ const uint8_t* probes_rgb,
    int32_t p_idx,
    int32_t S,
    uint32_t superset_fmask,
    const AscendC::LocalTensor<float>& ux,
    const AscendC::LocalTensor<float>& uy,
    const AscendC::LocalTensor<float>& uz,
    const AscendC::LocalTensor<float>& out_r,
    const AscendC::LocalTensor<float>& out_g,
    const AscendC::LocalTensor<float>& out_b,
    VecScratchFile& sf,
    UhdScratch& us
) {
    if (cache.strip_overflow) return;
    const auto& vf = sf.v[0];
    const auto& fx = sf.v[1];
    const auto& fy = sf.v[2];
    dir_uv_exact_256(ux, uy, uz, S, vf, fx, fy, sf, us);
    const bool multi_f = (superset_fmask & (superset_fmask - 1u)) != 0u;
    if (multi_f) face_mask_reduce_start(vf, sf.red);

    AscendC::LocalTensor<int32_t> ix0 = sf.v[3].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = sf.v[4].ReinterpretCast<int32_t>();
    const auto& wx = sf.v[5];
    const auto& wy = sf.v[6];
    VCastF2I_Floor4(ix0, fx);
    VCastF2I_Floor4(iy0, fy);
    VCastI2F4(wx, ix0);
    VCastI2F4(wy, iy0);
    VSub4(wx, fx, wx);
    VSub4(wy, fy, wy);

    AscendC::LocalTensor<int32_t> ix1 = sf.v[7].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy1 = sf.v[8].ReinterpretCast<int32_t>();
    VAddsI4(ix1, ix0, 1); VMinsI4(ix1, ix1, S - 1);
    VAddsI4(iy1, iy0, 1); VMinsI4(iy1, iy1, S - 1);
    VMulsI4(iy0, iy0, S);
    VMulsI4(iy1, iy1, S);
    AscendC::LocalTensor<int32_t> i00 = sf.v[9].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i10 = sf.v[10].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i01 = sf.v[11].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> i11 = sf.v[12].ReinterpretCast<int32_t>();
    VAddI4(i00, iy0, ix0); VAddI4(i10, iy0, ix1);
    VAddI4(i01, iy1, ix0); VAddI4(i11, iy1, ix1);

    const uint32_t fmask = multi_f ? face_mask_reduce_finish(sf.red, superset_fmask) : superset_fmask;
    const bool strip = cache.strip_mode;
    if (strip) VAdds4(sf.v[4], fy, 0.0f);

    const auto& w00 = us.v[6]; const auto& w10 = us.v[7];
    const auto& w01 = us.v[8]; const auto& w11 = us.v[9];
    const auto& t1 = us.v[10]; const auto& t2 = us.v[11];
    const auto& gr = us.v[12]; const auto& gg = us.v[13]; const auto& gb = us.v[14];
    const auto& gs0 = us.v[15];
    const auto& acc_r = sf.v[1]; const auto& acc_g = sf.v[2]; const auto& acc_b = sf.v[3];
    const auto& fr = sf.v[7]; const auto& fg = sf.v[8]; const auto& fb = sf.v[13];

    // weights computed once (same for all active faces)
    VMuls4(t1, wx, -1.0f); VAdds4(t1, t1, 1.0f);
    VMuls4(t2, wy, -1.0f); VAdds4(t2, t2, 1.0f);
    VMul4(w10, wx, t2);
    VMul4(w00, t1, t2);
    VMul4(w01, t1, wy);
    VMul4(w11, wx, wy);

    constexpr float inv255 = 1.0f / 255.0f;
    bool first = true;
    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        int32_t rgb_base = 0;
        if (strip) {
            int32_t sy0 = 0, sy1 = 0;
            if (!compute_face_y_range_strip(sf.v[4], vf, f, S,
                                            us.v[0], us.v[1], us.v[2], us.v[3], sf, true, sy0, sy1)) {
                cache.strip_overflow = true;
                return;
            }
            cache.ensure_rgb_strip(probes_rgb, p_idx, f, S, sy0, sy1);
            if (cache.strip_overflow) return;
            rgb_base = sy0 * S;
        } else {
            cache.ensure_rgb_face(probes_rgb, p_idx, f, S);
        }

        // corner 1 (i10): acc = w10 * c10
        if (strip) prep_strip_offset(us.v[2], us.v[0], us.v[1], i10, rgb_base, vf, f, sf);
        gather_rgb_texels_256(cache.rgb_u8, strip ? us.v[2].ReinterpretCast<int32_t>() : i10,
                              gr, gg, gb, gs0, sf.v[14], sf.v[15], sf.red, sf);
        VMul4(acc_r, w10, gr);
        VMul4(acc_g, w10, gg);
        VMul4(acc_b, w10, gb);

        // corner 0 (i00)
        if (strip) prep_strip_offset(us.v[2], us.v[0], us.v[1], i00, rgb_base, vf, f, sf);
        gather_rgb_texels_256(cache.rgb_u8, strip ? us.v[2].ReinterpretCast<int32_t>() : i00,
                              gr, gg, gb, gs0, sf.v[14], sf.v[15], sf.red, sf);
        UhdFmaIntB(acc_r, w00, gr, acc_r, sf, us);
        UhdFmaIntB(acc_g, w00, gg, acc_g, sf, us);
        UhdFmaIntB(acc_b, w00, gb, acc_b, sf, us);

        // corner 2 (i01)
        if (strip) prep_strip_offset(us.v[2], us.v[0], us.v[1], i01, rgb_base, vf, f, sf);
        gather_rgb_texels_256(cache.rgb_u8, strip ? us.v[2].ReinterpretCast<int32_t>() : i01,
                              gr, gg, gb, gs0, sf.v[14], sf.v[15], sf.red, sf);
        UhdFmaIntB(acc_r, w01, gr, acc_r, sf, us);
        UhdFmaIntB(acc_g, w01, gg, acc_g, sf, us);
        UhdFmaIntB(acc_b, w01, gb, acc_b, sf, us);

        // corner 3 (i11)
        if (strip) prep_strip_offset(us.v[2], us.v[0], us.v[1], i11, rgb_base, vf, f, sf);
        gather_rgb_texels_256(cache.rgb_u8, strip ? us.v[2].ReinterpretCast<int32_t>() : i11,
                              gr, gg, gb, gs0, sf.v[14], sf.v[15], sf.red, sf);
        UhdFmaIntB(acc_r, w11, gr, acc_r, sf, us);
        UhdFmaIntB(acc_g, w11, gg, acc_g, sf, us);
        UhdFmaIntB(acc_b, w11, gb, acc_b, sf, us);

        VMuls4(fr, acc_r, inv255);
        VMuls4(fg, acc_g, inv255);
        VMuls4(fb, acc_b, inv255);
        if (first) {
            VAdds4(out_r, fr, 0.0f);
            VAdds4(out_g, fg, 0.0f);
            VAdds4(out_b, fb, 0.0f);
            first = false;
        } else {
            VCmpBC1Sel4(sf, out_r, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, fr, out_r);
            VCmpBC1Sel4(sf, out_g, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, fg, out_g);
            VCmpBC1Sel4(sf, out_b, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, fb, out_b);
        }
    }
}

__aicore__ inline void nn_exact(
    UbCubemapCache& cache,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    int32_t S,
    uint32_t fmask_ray,
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    const AscendC::LocalTensor<float>& out_d,
    VecScratchFile& sf,
    UhdScratch& us
) {
    if (cache.strip_overflow) return;
    const auto& vf = sf.v[0];
    const auto& fx = sf.v[1];
    const auto& fy = sf.v[2];
    dir_uv_exact_256(dx, dy, dz, S, vf, fx, fy, sf, us);
    VAdds4(fx, fx, 0.5f);
    VAdds4(fy, fy, 0.5f);
    AscendC::LocalTensor<int32_t> ix = sf.v[3].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<int32_t> iy = sf.v[4].ReinterpretCast<int32_t>();
    VCastF2I_Floor4(ix, fx);
    VCastF2I_Floor4(iy, fy);
    VMaxsI4(ix, ix, 0); VMinsI4(ix, ix, S - 1);
    VMaxsI4(iy, iy, 0); VMinsI4(iy, iy, S - 1);
    const bool strip = cache.strip_mode;
    if (strip) VCastI2F4(sf.v[5], iy);
    VMulsI4(iy, iy, S * 4);
    VShlI4(ix, ix, 2);
    VAddI4(iy, iy, ix);
    bool first = true;
    for (int32_t f = 0; f < 6; ++f) {
        if ((fmask_ray & (1u << static_cast<uint32_t>(f))) == 0u) continue;
        if (strip) {
            int32_t sy0 = 0, sy1 = 0;
            if (!compute_face_y_range_strip(sf.v[5], vf, f, S,
                                            us.v[0], us.v[1], us.v[2], us.v[3], sf, false, sy0, sy1)) {
                cache.strip_overflow = true;
                return;
            }
            const auto& df = cache.ensure_depth_strip(probes_rad_cm, p_idx, f, S, sy0, sy1);
            if (cache.strip_overflow) return;
            const int32_t base_off = sy0 * S * 4;
            prep_strip_offset(us.v[2], us.v[0], us.v[1], iy, base_off, vf, f, sf);
            if (first) {
                AscendC::Gather(out_d, df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
                first = false;
            } else {
                AscendC::Gather(sf.v[8], df, us.v[2].ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
                VCmpBC1Sel4(sf, out_d, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, sf.v[8], out_d);
            }
        } else {
            const auto& df = cache.ensure_depth_face(probes_rad_cm, p_idx, f, S);
            if (first) {
                AscendC::Gather(out_d, df, iy.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
                first = false;
            } else {
                AscendC::Gather(sf.v[8], df, iy.ReinterpretCast<uint32_t>(), 0u, 64ull, 4, 8);
                VCmpBC1Sel4(sf, out_d, vf, sf.c_fbit[f], AscendC::CMPMODE::EQ, sf.v[8], out_d);
            }
        }
    }
}

__aicore__ inline void trace_exact(
    UbCubemapCache& cache,
    __gm__ const uint8_t* probes_rgb,
    __gm__ const float* probes_rad_cm,
    int32_t p_idx,
    AscFloat3 P_k,
    float p_weight,
    int32_t S,
    AscFloat3 eye,
    const TileRayConeBounds& cone,
    const AscendC::LocalTensor<float>& dx,
    const AscendC::LocalTensor<float>& dy,
    const AscendC::LocalTensor<float>& dz,
    const AscendC::LocalTensor<float>& t_cur,
    const AscendC::LocalTensor<float>& ux,
    const AscendC::LocalTensor<float>& uy,
    const AscendC::LocalTensor<float>& uz,
    const AscendC::LocalTensor<float>& rs,
    const AscendC::LocalTensor<float>& acc_r,
    const AscendC::LocalTensor<float>& acc_g,
    const AscendC::LocalTensor<float>& acc_b,
    const AscendC::LocalTensor<float>& acc_w,
    const AscendC::LocalTensor<float>& best_t,
    const AscendC::LocalTensor<float>& best_err,
    bool is_first_accum,
    VecScratchFile& sf,
    UhdScratch& us
) {
    if (cache.strip_overflow) return;
    const float er_x = eye.x - P_k.x, er_y = eye.y - P_k.y, er_z = eye.z - P_k.z;
    constexpr float inv_tmin = 1.0f / 1.5f;
    const uint32_t superset_fmask = box_to_face_mask(
        cone.dx_lo + asc_fminf(0.0f, er_x * inv_tmin), cone.dx_hi + asc_fmaxf(0.0f, er_x * inv_tmin),
        cone.dy_lo + asc_fminf(0.0f, er_y * inv_tmin), cone.dy_hi + asc_fmaxf(0.0f, er_y * inv_tmin),
        cone.dz_lo + asc_fminf(0.0f, er_z * inv_tmin), cone.dz_hi + asc_fmaxf(0.0f, er_z * inv_tmin));
    VMaxs4(t_cur, t_cur, 1.5f);

    // scratch planes used across steps (helpers use us.v[0..5])
    const auto& c = us.v[10];
    const auto& d2 = sf.v[14];
    const auto& sq = sf.v[15];
    const auto& ones = sf.v[13];
    const auto& invn = sf.v[12];
    for (int32_t it = 0; it < 5; ++it) {
        // u = fma(d, t, eye) - P_k
        VDup4(c, eye.x); UhdFma(ux, dx, t_cur, c, sf, us); VAdds4(ux, ux, -P_k.x);
        VDup4(c, eye.y); UhdFma(uy, dy, t_cur, c, sf, us); VAdds4(uy, uy, -P_k.y);
        VDup4(c, eye.z); UhdFma(uz, dz, t_cur, c, sf, us); VAdds4(uz, uz, -P_k.z);
        sample_depth_exact(cache, probes_rad_cm, p_idx, S, superset_fmask, ux, uy, uz, rs, sf, us);
        if (cache.strip_overflow) return;
        // dot(u,u) scalar contraction pattern: mul(uy*uy); fma(ux,ux); fma(uz,uz)
        VMul4(d2, uy, uy);
        UhdFma(d2, ux, ux, d2, sf, us);
        UhdFma(d2, uz, uz, d2, sf, us);
        VMaxs4(d2, d2, 1e-12f);
        UhdSqrt(sq, d2, sf, us);
        VDup4(ones, 1.0f);
        UhdDiv(invn, ones, sq, sf, us);
        VMul4(ux, ux, invn);
        VMul4(uy, uy, invn);
        VMul4(uz, uz, invn);
        // S_pt = fma(norm, rs, P_k) - eye
        VDup4(c, P_k.x); UhdFma(us.v[11], ux, rs, c, sf, us); VAdds4(us.v[11], us.v[11], -eye.x);
        VDup4(c, P_k.y); UhdFma(us.v[12], uy, rs, c, sf, us); VAdds4(us.v[12], us.v[12], -eye.y);
        VDup4(c, P_k.z); UhdFma(us.v[13], uz, rs, c, sf, us); VAdds4(us.v[13], us.v[13], -eye.z);
        // t = max(1.5, dot(S_pt-eye, d)): mul(y); fma(x); fma(z)
        VMul4(t_cur, us.v[12], dy);
        UhdFma(t_cur, us.v[11], dx, t_cur, sf, us);
        UhdFma(t_cur, us.v[13], dz, t_cur, sf, us);
        VMaxs4(t_cur, t_cur, 1.5f);
    }
    // final X_fin and u_fin
    VDup4(c, eye.x); UhdFma(ux, dx, t_cur, c, sf, us); VAdds4(ux, ux, -P_k.x);
    VDup4(c, eye.y); UhdFma(uy, dy, t_cur, c, sf, us); VAdds4(uy, uy, -P_k.y);
    VDup4(c, eye.z); UhdFma(uz, dz, t_cur, c, sf, us); VAdds4(uz, uz, -P_k.z);
    // r_prb
    sample_depth_exact(cache, probes_rad_cm, p_idx, S, superset_fmask, ux, uy, uz, rs, sf, us);
    if (cache.strip_overflow) return;
    // r_act = sqrt(max(dot(u,u), 1.0)): mul(y); fma(x); fma(z)
    VMul4(d2, uy, uy);
    UhdFma(d2, ux, ux, d2, sf, us);
    UhdFma(d2, uz, uz, d2, sf, us);
    VMaxs4(d2, d2, 1.0f);
    UhdSqrt(sq, d2, sf, us);
    // perr = abs(sq - rs) / max(min(sq, rs), 40)
    const auto& diff = sf.v[10];
    const auto& denom = sf.v[11];
    const auto& absdiff = sf.v[12];
    const auto& perr = sf.v[13];
    VSub4(diff, sq, rs);
    VAbs4(absdiff, diff);
    VMin4(denom, sq, rs);
    VMaxs4(denom, denom, 40.0f);
    UhdDiv(perr, absdiff, denom, sf, us);
    // Preserve perr in work plane rs across RGB sampling (which uses sf/us scratch).
    VAdds4(rs, perr, 0.0f);
    // final RGB into ux,uy,uz
    sample_rgb_exact(cache, probes_rgb, p_idx, S, superset_fmask, ux, uy, uz, ux, uy, uz, sf, us);
    if (cache.strip_overflow) return;
    // vis_w = pw / fma(perr*42, perr, 1.0)  (perr is in rs)
    const auto& w42 = sf.v[10];
    const auto& wden = sf.v[11];
    const auto& wone = sf.v[12];
    const auto& visw = sf.v[13];
    const auto& pw_plane = sf.v[14];
    VMuls4(w42, rs, 42.0f);
    VDup4(wone, 1.0f);
    UhdFma(wden, w42, rs, wone, sf, us);
    VDup4(pw_plane, p_weight);
    UhdDiv(visw, pw_plane, wden, sf, us);
    if (is_first_accum) {
        VMul4(acc_r, ux, visw);
        VMul4(acc_g, uy, visw);
        VMul4(acc_b, uz, visw);
        VAdds4(acc_w, visw, 0.0f);
        VAdds4(best_err, rs, 0.0f);
        VAdds4(best_t, t_cur, 0.0f);
    } else {
        UhdFma(acc_r, visw, ux, acc_r, sf, us);
        UhdFma(acc_g, visw, uy, acc_g, sf, us);
        UhdFma(acc_b, visw, uz, acc_b, sf, us);
        VAdd4(acc_w, acc_w, visw);
        VCmp4(sf, rs, best_err, AscendC::CMPMODE::LT);
        VSel4(best_err, rs, best_err);
        VSel4(best_t, t_cur, best_t);
    }
}

} // namespace spatialrt_ascend_uhd
