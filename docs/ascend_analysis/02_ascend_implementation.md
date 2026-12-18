# 02 昇腾后端实现、功能覆盖与 A2/A3 可行性

## 1. 实现方式

设备侧 **纯 Ascend C**（`dav-c220-vec`），主机侧 **AscendCL C API**，Python 侧 **ctypes**：

| 层 | 技术 | 关键文件 |
|---|---|---|
| 设备 kernel | Ascend C：`__global__ __aicore__`、`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`、`LocalTensor`、`DataCopy`、`AscendC::Gather`、`Compare/Select`、`vcmpv`/`vsel`、`CMPMASK` SPR、`__ubuf__` 裸指针 | `k_ascend_render_lightfield.cpp`、`k_ascend_render_gbuffer.cpp`、`splitspace_ascend910b_vec_v2.h`、`splitspace_ascend910b_common.h` |
| 主机 | AscendCL：`aclrtMalloc / aclrtMemcpyAsync / aclrtCreateStream / aclrtSynchronizeStream`，`extern "C"` C-ABI，256 槽参数 ring，84MB tile workspace | `host_acl_helpers.cpp` |
| Python | `ctypes` 加载 `.so`，支持 `torch_npu` 零拷贝（读 `tensor.data_ptr()`，在 `torch.npu.Stream` 异步） | `ascend_npu/spatialrt_ascend.py` |
| 构建 | CMake + CANN `ascendc_library`，CANN 8.x，`build.sh` 默认 `SOC_VERSION=Ascend910B2`，需 `-j1` | `ascend_npu/CMakeLists.txt`、`build.sh` |

不是 PyTorch 自定义算子、不是 Triton、不是 GE 图 / MindSpore。

两个 kernel 都是真实现，非 stub：

- Mode B：`k_ascend_render_lightfield`（`k_ascend_render_lightfield.cpp:422`，`KERNEL_TYPE_AIV_ONLY`）
- Mode A：`k_ascend_render_gbuffer`（`k_ascend_render_gbuffer.cpp:82`，`KERNEL_TYPE_AIV_ONLY`）

ABI 导出（`splitspace_ascend910b.h`）只有渲染入口和运行时 helper：

```c
spatialrt_ascend_render_lightfield_batch(...)
spatialrt_ascend_render_gbuffer_batch(...)
spatialrt_ascend_init / soc_name / malloc / free / memcpy_h2d / memcpy_d2h
spatialrt_ascend_stream_create / sync / destroy / mem_info
```

## 2. 功能矩阵（CUDA 主路径 vs Ascend A2）

| 功能 | CUDA | Ascend A2 | 说明 |
|---|---|---|---|
| Mode B 光场渲染 | ✓ | ✓ | lightfield kernel |
| Mode A G-Buffer 渲染 | ✓ | ✓（C-ABI 层） | Python 高层只暴露 Mode B（`render()` 固定调 `fn_lightfield`） |
| 动态关节网格 / PBR / ACES / 顶点色 | ✓ | ✓ | common.h / vec_v2.h |
| 接触阴影 | ✓ | ✓ | `shadow_mode` |
| 一世界多相机 `cams_per_world` | ✓ | ✓ | params |
| S>128 / 1080p SSAA | ✓ | ✓（UHD 为逐像素标量路径） | 性能受限 |
| **Visual DR** | ✓ | ✗ | ascend 无 DR 代码 |
| **ESDF / swept-ray / WorldMutator** | ✓ | ✗ | README 写成“求 PR” |
| **Isaac 相机 prep / RH 连杆转换** | ✓ | ✗ | Ascend 吃预处理后的 `cams_deg`/`poses` |
| **场景胶囊烘焙** | ✓ | ✗ | `baker` 默认 `cuda:0` |
| **Isaac/MuJoCo adapter、主包接入** | ✓ | ✗ | `spatialrt/` 无 ascend 引用 |
| 多卡 / HCCL | ✓ | ✗ | 单卡 |
| 任意场景规模 | ✓ | △ | 固定上限 + 静默截断 |

## 3. 关键限制与实现差异

### 3.1 硬编码场景规模上限

| 常量 | 值 | 位置 | 超限行为 |
|---|---:|---|---|
| `V2_MAX_UB_VERTS` | 296 | `lightfield.cpp:17` | 超过后 pv 不驻留 UB，走 GM 回退 |
| `V2_MAX_UB_VIS_TRIS` | 528 | `lightfield.cpp:18` | **静默丢三角**（`if (cnt < 上限)`，`lightfield.cpp:411`） |
| `V2_MAX_UB_PROBES` | 42 | `lightfield.cpp:19` | 超过后 probe pos 不驻留 UB，走 GM |
| `GB_MAX_UB_VERTS` | 1024 | `gbuffer.cpp:15` | GM 回退 |
| `GB_MAX_UB_VIS_TRIS` | 1024 | `gbuffer.cpp:16` | **静默丢三角**（`gbuffer.cpp:478`） |
| `GB_MAX_STRIP_W` | 256 | `gbuffer.cpp:18` | 宽屏走逐像素标量 MTE 回退 |
| `VEC_TILE_SZ` | 16 | `vec_v2.h:25` | 固定 tile |
| `MAX_BATCH_TILES` | 256 | `vec_v2.h:29` | 批处理上限（排序 key 用 8 bit bt） |
| `DEFAULT_AIV_CORES` | 48 | `host_acl_helpers.cpp:30` | 写死启动核数与 workspace 大小 |

这些上限正好卡着 benchmark 场景（294 顶点 / 524 三角 / P=42）。

### 3.2 近平面处理不同

- CUDA：`clip_near_triangle` 把跨近平面三角形裁成 ≤2 片；
- Ascend：任一顶点 `z_cm <= 1.2` 就整片 `continue`（`lightfield.cpp:395`、`gbuffer.cpp:471`），不做裁剪。

### 3.3 A3 / 910C 适配缺口

- 同 `dav-c220-vec` 指令集，编译层面风险低；
- `DEFAULT_AIV_CORES = 48` 同时用于 `launch_cores` 和 `TILE_WS_TOTAL_BYTES`
  （`host_acl_helpers.cpp:30-33,187,273`）。若 910C 可用 AIV > 48，会**只用一半核**且 workspace 不匹配；
- README 提 910B2/910B3/910C，但 `results/` 只有 910B2 receipt，无 A3 实测；
- UB 预算按 192KB/核 设计（使用 183.34KB），若 A3 UB 变化需重新标定；
- 需要按实际核数参数化 + 重算 workspace + 重新标定 S/分辨率，约 1–3 人周量级，不是从零移植。

## 4. 性能数据（仓库自报 receipt）

`ascend_npu/README.md` 表 + `results/h2h_ascend910b2_receipt.json` / `h2h_nvidia_a800_receipt.json`：

| 负载 | 910B2（48 AIV） | A800 80GB | A800/910B2 |
|---|---:|---:|---:|
| Mode A 静态 80×80 @65535 | 2,050,669 FPS | 8,540,057 FPS | 4.2× |
| Mode A 静态 128×128 @32768 | 811,987 FPS | 3,421,540 FPS | 4.2× |
| Mode A + 12 连杆机器人 80×80 | 54,096 FPS | 735,412 FPS | 13.6× |
| Mode A + 机器人 128×128 | 40,375 FPS | 531,284 FPS | 13.2× |
| Mode B 静态 80×80 | 36,675 FPS | 513,886 FPS | 14.0× |
| Mode B + 机器人 80×80 | 21,531 FPS | 331,105 FPS | 15.4× |
| Mode B + 机器人 128×128 | 10,728 FPS | 167,423 FPS | 15.6× |
| UHD 1080p 2×2-SSAA | 53.6 FPS | — | — |
| UHD 720p S=1024 | 15.5 FPS | — | — |

结论：

- 静态约慢 4 倍，动态约慢 13–16 倍；所谓 200×–2000× 是相对图形管线基线，不是相对 A800。
- Mode B 动态仍 10K–40K FPS；对消费端几百–几千 FPS 的 VLA 有冗余。
- 质量（严格 receipt `parity_and_determinism.vs_cuda_golden_reference`）：
  - Mode A 静态：PSNR 87.55 dB（README），动态/机器人：**32.885 dB**、`≤1/255` 89.07%、depth MAE 0.0003 mm；
  - Mode B + PBR 机器人：**62.957 dB**、`≤1/255` 99.968%、depth MAE 26.25 mm、p99 39.06 mm；
  - Mode B 静态：**67.426 dB**、depth MAE 30.31 mm；
  - Mode B 非 byte-identical：FP16 位精确匹配 91.2%，最大通道误差 93/255；
  - 3× 重复运行 bit-identical（Ascend 自身确定性成立）。
- 仓库自述 “AIV 渲染 ∥ AIC 跑 7B GEMM” 是**假设**，只提供验证脚本
  `bench_aiv_aic_concurrent_verify.py`，无实测 receipt。

## 5. A2 / A3 可行性结论

| 维度 | 结论 |
|---|---|
| A2（910B2）功能 | 已实现渲染核心，Mode A/B 都能跑；非全功能 |
| A2 性能 | 可用，但不是单卡追平 A800；UHD 路径很慢 |
| A2 集成成本 | 复用 `ascend_npu/`（Apache-2.0），主要成本是接主包/adapter、独立复现数据 |
| A3（910C） | 同指令集可编；需改 48 核硬编码 + workspace + 重新标定；无实测数据 |
| A3 预期 | 随核数/带宽线性提升的前提是跑满核；不会改变“单卡比 A800 慢一个量级”的事实 |

## 6. 风险与建议

1. **独立复现**：receipt 有 AI 协作产出痕迹（`Gemini-4-Carbon Co-Audited`、
   Windows `.gemini/antigravity/...` 路径），上生产前必须在目标机器重跑 h2h。
2. **自测补齐**：`tests/` 无 Ascend 测试；Ascend 仅有 benchmark 脚本，建议补 parity/回归。
3. **场景规模**：接入自定义大场景前先扩三角/probe 上限，并加超限告警而非静默丢弃。
4. **接口**：Python 高层只暴露 Mode B；Mode A 需直接调 C-ABI（benchmark 脚本里的用法）。
5. **A3 落地**：
   - 运行时查询可用 AIV 数，替换 48；
   - 按核数重算 `TILE_WS_TOTAL_BYTES`；
   - 在 A3 上跑 h2h、UHD、AIV∥AIC 双流测试；
   - 再决定是否投入优化（见 `04_optimization_opportunities.md`）。
