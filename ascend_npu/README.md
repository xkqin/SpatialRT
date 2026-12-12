# SpatialRT on Huawei Ascend NPUs (`ascend_npu/`)

> **Standalone Pure-AscendC (`dav-c220-vec`) SplitSpace Operator for Huawei Ascend 910B / 910C**  
> **0 RT Cores · 0 Hardware Rasterizers · 0 Hardware Texture Units (TMUs) · 0 Vulkan / OpenGL / EGL**  
> **[简体中文文档 (README_zh.md)](README_zh.md)** · **[Technical Blog & Open RL Claim](https://www.spatialrt.com/blog/ascend-npu/)** · **[Discord](https://discord.gg/b6hfTtGtDU)** · **[WeChat Group / 微信群](../README.md#community)**

`ascend_npu/` is a completely standalone Huawei Ascend NPU backend for **SpatialRT SplitSpace** (`v3.1`), written in native **Ascend C** (`CANN 8.x`) targeting the **48 DaVinci AI Vector (`AIV`, `dav-c220-vec`) cores** on Ascend 910B2 / 910B3 / 910C (64 GB HBM2e). It modifies **zero lines** of the upstream CUDA `csrc/` directory while preserving the exact C-ABI, coordinate system, Scene Capsule format, and FP16 RGB-D output layout (`87.55 dB` Mode-A / `62.96 dB` Mode-B PSNR parity against NVIDIA CUDA; `0.0002 mm` metric depth MAE).

---

## 🔥 Open Architectural Claim (Call for Community PRs / MRs!)

> **Hypothesis ("抛砖引玉"):** *For coupled online **Embodied VLA / World-Action Model Reinforcement Learning**, a Huawei Ascend 910B2/910C running SpatialRT is very likely to match — or even outperform — NVIDIA GPUs per card in end-to-end training wall-clock throughput.*

**Why? Three hardware facts:**
1. **Physical AIV / AIC Core Decoupling (Zero Compute Preemption):**  
   A 7B VLA or world-action policy only consumes a few hundred to a few thousand visual frames per second during online RL updates. On Ascend 910B2, our `KERNEL_TYPE_AIV_ONLY` SplitSpace kernels run exclusively on the **48 AIV (Vector) cores**, generating **10,728 – 40,375+ dynamic 12-link robot RGB-D FPS** (and **> 2.05M static FPS**), **physically decoupled from the 24 AIC (Cube) cores** executing 7B BF16/FP16 matrix multiplications (`~320–376 TFLOPS`). On an NVIDIA RTX 4090 or A800, software rendering/raymarching and Tensor Core policy training share and contend for the **exact same SM warp schedulers, register files, and L1/shared memory**.
2. **64 GB HBM2e (`1.6 TB/s`) vs. 24 GB Consumer VRAM:**  
   A 7B VLA + AdamW optimizer states + rollout KV-cache + thousands of concurrent visual environments OOMs on a 24 GB RTX 4090, whereas a single **64 GB Ascend 910B2** holds the shared `O(1)` Scene Capsule (`< 60 MiB`), 65,535 concurrent worlds, and the full 7B training state in one unified HBM address space with zero CPU-PCIe round-trips.
3. **Zero Graphics Stack on Pure AI Compute Clusters:**  
   Headless domestic NPU clusters have no Vulkan, OpenGL, EGL, or RT cores — traditional simulators (`Isaac Sim`, `Habitat`, `MuJoCo-EGL`, `UE5`) output **0 FPS** on Ascend. SpatialRT turns every Ascend NPU into an Ultra-HD (`1080p` 2×2-SSAA & `720p S=1024` 24MP/probe 360° LightField) embodied simulation + RL card.

👉 **Help Us Verify This!** We ship a turnkey dual-stream concurrency benchmark in [`benchmarks/bench_aiv_aic_concurrent_verify.py`](benchmarks/bench_aiv_aic_concurrent_verify.py). Run it (or attach `SplitSpaceAscendSensor` to your `torch_npu` / MindSpore PPO, GRPO, or 7B VLA loop) and **open a Pull Request / Merge Request** with your logs!

---

## 📊 Audited Byte-Identical Head-to-Head Benchmarks (`Ascend 910B2` vs `NVIDIA A800`)

All numbers below come from SHA-256-verified receipts in [`results/`](results/) using identical `.npz` Scene Capsules (real 8-room UE 5.8.2 G-Buffers & `P=42, S=128` 360° LightField capsule + 12-link `V=294, T=524` articulated robot + contact shadow + 8-byte FP16 RGB-D output):

| Workload (Identical UE5 Inputs & FP16 RGB-D Output) | Resolution @ Worlds | Huawei Ascend 910B2 (48 AIV, 0 TMU) | NVIDIA A800 80GB (108 SM, 432 TMU) | Cross-Platform Parity (910B2 vs A800) |
| :--- | :---: | ---: | ---: | :---: |
| **Mode A Static** (Real 8-Room UE5 G-Buffer) | `80×80` @ `65,535` | **2,050,669 FPS** | 8,540,057 FPS | **87.55 dB PSNR** |
| **Mode A Static** (Real 8-Room UE5 G-Buffer) | `128×128` @ `32,768` | **811,987 FPS** | 3,421,540 FPS | `100.0% <= 1/255` |
| **Mode A + 12-Link PBR Robot + Shadow** | `80×80` @ `65,535` | **54,096 FPS** *(122K no-sh)* | 735,412 FPS | **0.0002 mm** Depth MAE |
| **Mode A + 12-Link PBR Robot + Shadow** | `128×128` @ `32,768` | **40,375 FPS** *(90.8K no-sh)* | 531,284 FPS | **0.0002 mm** Depth MAE |
| **Mode B Static** (360° LightField `P=42, S=128`) | `80×80` @ `65,535` | **36,675 FPS** | 513,886 FPS | **67.43 dB PSNR** |
| **Mode B + 12-Link PBR Robot + Shadow** | `80×80` @ `65,535` | **21,531 FPS** | 331,105 FPS | **62.96 dB PSNR** |
| **Mode B + 12-Link PBR Robot + Shadow** | `128×128` @ `32,768` | **10,728 FPS** *(13.4K single-pose)* | 167,423 FPS | `99.97% <= 1/255` |
| **Mode B Tier-2 Async Pinned H2D + Sync** | `128×128` @ `32,768` | **10,725 FPS** *(99.97% retained)* | 165,890 FPS | Live per-step pose DMA |
| **Ultra-HD 1080p (`2048×1152` 2×2-SSAA, 1,020 Tris)** | `1920×1080` (Dual Cam) | **53.6 FPS** (`1.79 s / 96 frames`) | — | Full-Lumen `Big_City_LVL` |
| **Ultra-HD 720p (`S=1024`, 24MP/probe 360° Raymarch)** | `1280×720` (Free-View) | **15.5 FPS** (`6.18 s / 96 frames`) | — | 64× texel density vs `S=128` |

---

## 🛠️ Engineering Log: How We Built a 2M+ FPS Renderer Without a Single Graphics Unit

Porting SplitSpace to DaVinci `c220` (`Ascend 910B2`, 48 AIV cores, `192 KB` Unified Buffer SRAM per core, **0 hardware TMUs**) required solving six hardware-level challenges across `v1.0 -> v2.3 -> v3.1` (**16.1× speedup** on Mode-B Dynamic from `834.5 FPS` to `13,413.9+ FPS`):

1. **Hand-Crafted 256-Lane `PIPE_V` SIMD Software TMU (`splitspace_ascend910b_vec_v2.h`):**  
   Unlike NVIDIA GPUs (432–512 hardware TMUs performing free 2D bilinear `tex2D` lookups in 1 instruction), Ascend AIV has **zero texture units**. We built a vectorized 256-lane (`16×16` tile = `4 × 64-lane` FP32 repeats) software bilinear texture gather engine in UB SRAM using aligned byte-offset `AscendC::Gather`, `vconv` (`uint16 -> fp16 -> fp32`), and FMA bilinear blending with zero bank-conflict scalar loops.
2. **Dual-Slot `128 KB` UB LRU Cubemap Cache + Analytic Ray-Cone Culling + 6-Bit `vor` Seam Mask:**  
   Fitting 6 cubemap faces of `S=128` FP32 depth (`384 KB`) + RGB (`288 KB`) inside `192 KB` UB is impossible. We designed a **Dual-Slot `2 × 64 KB` LRU FP32 Depth Cache** (aliasing `48 KB` `uint8` RGB onto Slot 1 during final color gather) paired with analytic interval-arithmetic tile ray-cone culling and a 6-bit SIMD `vor` reduction that eliminates 100% of false intermediate face DMAs on cube-seam tiles (e.g., faces `{0, 4}` -> `0b010001 = 2` DMAs instead of `5`), keeping total UB footprint strictly `< 184 KB`.
3. **Persistent UB-Bound `CMPMASK` Single-Issue Mode-2 Compare+Select (`vcmpv_*` + `vsel`):**  
   High-level CANN `Select` APIs touch `TMP_UB_OFFSET` or force 4-iteration 64-lane loops with `PipeBarrier<PIPE_V>()` drains. Binding the hardware `CMPMASK` Special-Purpose Register once to a dedicated 64-byte aligned UB slot unlocked **single-instruction 256-lane `Compare` + `Select` (`VSEL_TENSOR_TENSOR_MODE`)**, eliminating **1,000+ `PipeBarrier<PIPE_V>()` stalls per tile**.
4. **Bypassing DaVinci `c220` `alignas(16)` Struct-Copy Codegen Bug & 384-Byte Stack Ceiling:**  
   On `ccec` (`dav-c220-vec`), `alignas(16)` value-struct copies in scalar registers miscompile by duplicating upper 64 bits into lower 64 bits, and large scalar arrays overflow AIV stack SRAM. We stripped `alignas(16)` from value structs and moved the entire 12–32 link quaternion transform, Blinn-Phong specular (`vln`/`vexp`), hemisphere ambient, rational ACES filmic tonemapping, and contact shadow rig into **zero-stack UB-staged `PIPE_V` SIMD** (`< 384 B` stack).
5. **`1-Gather d_init1` Pre-Seed + Primary-First (`k=0 -> k=1 -> k=2`) Converged Surface Transfer ($t_0^*$):**  
   Preserves 100% foreground silhouette parity (`min(d_init0, d_init1)`) against CUDA while transferring converged 3D surface depth $t_0^*$ to co-visible secondary probes, cutting secondary-probe raymarching from `5 + 5` steps to `2 + 1` steps.
6. **`v3.1` Ultra-HD `S = 1024` (`24 MP/probe`) Direct L2/HBM Raymarching & `2048×1152` 2×2-SSAA:**  
   When `S > 128` (`S = 256..2048`), `k_ascend_render_lightfield.cpp` automatically switches to `trace_single_probe_uhd` while keeping the `S <= 128` UB-cached fast path untouched, enabling `1280×720` 360° free-viewpoint rendering at `64×` higher texel density alongside `2048×1152 -> 1920×1080` 2×2-SSAA Mode-A rendering.

---

## 🚀 Quickstart (Build & Run in 30 Seconds)

### 1. Prerequisites
- Huawei Ascend 910B (`Ascend910B1/B2/B3/B4`) or 910C node
- CANN Toolkit `8.0+` (tested on `CANN 8.5.2`, `aarch64` & `x86_64` Linux)
- Python `3.10+` with `numpy` (optional: `torch` + `torch_npu` for zero-copy RL training, `Pillow` for image/video export)

### 2. Compile `libspatialrt_ascend910b.so`
```bash
cd ascend_npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh   # or: SOC_VERSION=Ascend910B3 bash build.sh

export LD_LIBRARY_PATH="$(pwd)/build:$(pwd)/build/lib:${LD_LIBRARY_PATH:-}"
```

### 3. Zero-Copy `torch_npu` Usage (Recommended for Embodied VLA / RL)
```python
import torch
import torch_npu
from ascend_npu import SplitSpaceAscendSensor

# 1. Load once into Ascend HBM (O(1) static memory shared across all 65,535 worlds!)
sensor = SplitSpaceAscendSensor.from_capsule(
    "scene_capsule.npz", width=128, height=128, fov_deg=78.0, device_id=0
)

# 2. Render asynchronously on 48 AIV Vector Cores while 24 AIC Cube Cores train your policy!
aiv_stream = torch.npu.Stream()
cams_npu  = torch.zeros((4096, 6), dtype=torch.float32, device="npu:0")       # [N, x_cm, y_cm, z_cm, pitch, yaw, roll]
poses_npu = torch.zeros((4096, 12, 7), dtype=torch.float32, device="npu:0")   # [N, L, tx, ty, tz, qx, qy, qz, qw]
poses_npu[..., 6] = 1.0

rgbd_fp16 = sensor.render(cams_npu, poses=poses_npu, stream=aiv_stream.npu_stream)
# -> torch.float16 [4096, 128, 128, 4] (sRGB in [0,1] + metric depth Z* in meters), stays in NPU HBM!
```

### 4. Run Benchmarks & Dual-Stream AIV∥AIC Concurrency Verification
```bash
# 1) Dual-stream AIC Cube (7B BF16 MatMul) || AIV Vector (SplitSpace Render) overlap verification:
python3 benchmarks/bench_aiv_aic_concurrent_verify.py --num-envs 4096 --res 128

# 2) Strict byte-identical Head-to-Head benchmark suite (matches NVIDIA CUDA receipts):
python3 benchmarks/bench_h2h_strict.py --backend ascend --bundle /path/to/h2h_canonical_inputs.npz
```

---

## 🤝 Call for Community Pull Requests / Merge Requests

We warmly invite labs and developers with Huawei Ascend 910B / 910C clusters to help verify and expand this backend:
1. **Verify AIV ∥ AIC Concurrency in Real VLA / RL Loops:** Run `benchmarks/bench_aiv_aic_concurrent_verify.py` or couple `SplitSpaceAscendSensor` with `torch_npu` / MindSpore PPO, GRPO, or 7B VLA post-training, and submit a PR adding your receipt under `ascend_npu/results/`.
2. **Ascend 910C & Multi-NPU HCCL Scaling:** Benchmark 8-NPU / 64-NPU weak scaling (`O(1)` read-only capsules require zero cross-NPU rendering sync!).
3. **3D-ESDF & `WorldMutator` Ascend C Kernels:** Port the auxiliary swept-ray collision query kernel to AIV SIMD.
