set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
cd /deeplink/songyzhang/spatialrt
rm -rf /tmp/probe_muladd && mkdir -p /tmp/probe_muladd/csrc && cp ascend_npu/CMakeLists.txt /tmp/probe_muladd/ && cp -a ascend_npu/csrc/. /tmp/probe_muladd/csrc/
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/probe_muladd/csrc/k_ascend_render_lightfield.cpp'); s=p.read_text()
anchor='    const int32_t k_use = asc_imin(P, 3);'
probe=r'''    const int32_t k_use = asc_imin(P, 3);
    if (P == 1 && S == 160 && W == 64 && H == 16 && N_cams == 1 && V == 0) {
        __gm__ const float* in = probes_rad_cm;
        __gm__ float* out_f = reinterpret_cast<__gm__ float*>(out_frames_gm);
        const auto& A = w_b0; const auto& B = w_b1; const auto& C = w_b2; const auto& D = w_b4;
        for (int32_t i = 0; i < 256; ++i) { A.SetValue(i, in[i]); B.SetValue(i, in[256+i]); C.SetValue(i, in[512+i]); D.SetValue(i, in[512+i]); }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::MulAddDst<float, float, false>(D, A, B, 64ull, 4, {1, 1, 1, 8, 8, 8});
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int32_t i = 0; i < 256; ++i) out_f[i] = D.GetValue(i);
        AscendC::PipeBarrier<PIPE_ALL>();
        dcci(static_cast<__gm__ void*>(out_frames_gm),
             static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
             static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));
        return;
    }'''
assert anchor in s
s=s.replace(anchor, probe, 1); p.write_text(s)
PY
cd /tmp/probe_muladd
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B2 > cfg.log 2>&1
cmake --build build -j1 > build.log 2>&1 && echo PROBE_MULADD_OK || { grep -nE "error:|Error" build.log | head -40; exit 1; }
mkdir -p out/lib && cp -f build/libspatialrt_ascend910b.so out/ && cp -f build/lib/*.so out/lib/
