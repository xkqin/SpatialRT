# 01 项目概览：定位、用途、代码量与架构

## 1. 项目定位

SpatialRT 是面向具身智能（Embodied AI）的**批量真实感 RGB-D 渲染器 / 环境观测层**，核心算子叫 SplitSpace：

- 输入：物理仿真器给出的刚体/关节 link 位姿 `[N_worlds, L, 7]` 与相机位姿；
- 输出：`[N_cams, H, W, 4]` FP16 RGB-D（sRGB RGB + 米制深度 `Z*`），全程留在显存/零拷贝；
- 不负责物理动力学（由 PhysX / Newton / MuJoCo / AirSim / Chaos 计算），只做视觉与几何合成；
- 静态场景通过 **Scene Capsule**（`.npz`：`P` 个探针 × 6 面 × `S×S` 的 sRGB + 径向深度，可选 ESDF）
  共享，静态显存 O(1)；
- 是**解析渲染**（烘焙光场 + 网格光栅/光线步进），不是 NeRF/3DGS/生成模型。

## 2. 主要用途

| 场景 | 接入方式 | 入口 |
|---|---|---|
| Isaac Lab 2.2/2.3（PhysX）、3.0（Newton/Warp）、RoboLab | 2 行替换 RTX 相机 | `strip_rtx_cameras_from_env_cfg` + `attach_spatialrt_to_robolab_env` |
| MuJoCo / MJX | 从 `mjData.xpos/xquat` 渲染 | `attach_spatialrt_to_mujoco` |
| AirSim 多无人机（N×K 互相遮挡） | `cams_per_world=K` | `AirSimBatchedQuadrotorEnv` |
| OpenFlyV2 `AeroBrain-1B` 空中 VLN（Flow-GRPO/EG-FPO） | 官方协议 adapter | `OpenFlyV2SplitSpaceAdapter` |
| UE 5.8.2 | 烘焙 Scene Capsule + 零样本闭环评测 | `SpatialRTUEDaemon`、`bake_capsule_from_ue5` |
| 任意物理引擎（Newton/Warp/Brax/Genesis/PyBullet） | 传 `[N,L,7]` 位姿 | `DynamicMeshRegistry` + `render_from_isaac_states` |
| 评测基准 | 3600 episodes / 5 tracks / 反事实干预 | `SpatialWorld-Bench`、`WorldMutator` |

数据来源关系：

```text
真实世界采集： 真实相机/深度/LiDAR ──► 真值图像 + 真值位姿
仿真生成：     物理引擎（算动力学）──► link poses ──► SpatialRT（出图）
```

SpatialRT 替换的是**相机/图形管线**这一环，不替换物理仿真器，也不是“真机采集”。

## 3. 多模块大模型（VLA / World Model / RL）怎么用

SpatialRT 位于训练闭环的观测/环境层，不加载模型：

```text
物理仿真 (Isaac / MuJoCo / AirSim)
        │ link poses [N_worlds, L, 7] + camera mount pose
        ▼
   SpatialRT.SplitSpace  ──► [N_cams, H, W, 4] FP16 RGB-D（显存内）
        │                         ├─► VLA / VLM（视觉编码器 + LLM + action head）
        │                         ├─► world model / video model（下一帧/多视角预测）
        │                         ├─► actor（degraded obs）
        │                         └─► critic / reward（clean depth）
        ▼
   actions ──► 物理仿真（闭环）
```

观测字典（`spatialrt/ops/splitspace.py:1212`）：

```python
sensor.data.output = {
    "rgb":                    degraded_rgb,      # 策略观测
    "distance_to_image_plane":degraded_depth,   # 带噪声深度
    "rgbd":                   degraded_rgbd,
    "clean_rgb":              clean_rgb,        # 几何真值
    "clean_depth":            clean_depth,      # 特权 critic / reward
    "clean_rgbd":             clean_rgbd,
}
```

- VLA/VLN：`rgb` → 视觉编码器；`spatialrt/adapters/openflyv2.py` 为典型例子；
- World model：`rgbd` 作输入、`clean_rgbd` 作监督；`cams_per_world=K` 提供多视角一致性；
- Actor-Critic / PPO / GRPO：actor 吃退化观测，critic 吃 `clean_depth`；
  按 world 重置用 `sensor.reset(env_ids=...)`；
- 多智能体：`N_cams = N_worlds * K`，彼此有 `1/z` 遮挡；
- Sim-to-Real：`VisualDRCfg` 做内外参、材质、光照、光度/深度噪声随机化；
- 反事实评测：`WorldMutator` 改门/家具/障碍 + `rollback()`。

## 4. 代码量

114 个 tracked 文件，约 **34,766 行**（含 docs / receipts / JSON）。

| 区域 | 行数 | 文件 | 说明 |
|---|---:|---:|---|
| `csrc/` | 6,916 | 8 | CUDA 核心算子 + Metal + UE5 插件 |
| `ascend_npu/` | 12,088 | 20 | 昇腾后端（含 csrc 4,876、bench、receipts、docs） |
| `spatialrt/` | 6,660 | 22 | Python 运行时 / adapters / baker / world |
| `benchmarks/` | 3,861 | 15 | 吞吐、parity、DR、ESDF、闭环验证 |
| `tests/` | 1,506 | 7 | 颜色、近平面、Visual DR、Metal、smoke |
| `examples/` | 983 | 9 | Isaac / MuJoCo / AirSim / OpenFlyV2 / UE5 |
| `docs/` | 1,740 | 19 | 架构、adapter、capsule、DR、bench |

核心算子：

- CUDA：`csrc/splitspace_kernels.cu` **3,666 行** + `splitspace_kernels.h` 382 行，**14 个 `__global__` kernel**；
- Metal：`splitspace_kernels.metal` 970 + `splitspace_metal.mm` 692 + header 84；
- Ascend：`ascend_npu/csrc/` **4,876 行**，2 个 kernel：
  `splitspace_ascend910b_vec_v2.h` 2,109、`k_ascend_render_lightfield.cpp` 1,171、
  `splitspace_ascend910b_common.h` 599、`k_ascend_render_gbuffer.cpp` 534、
  `host_acl_helpers.cpp` 320、`splitspace_ascend910b.h` 143。

Python 侧最大文件：`spatialrt/ops/splitspace.py` 1,524、`spatialrt/adapters/robolab.py` 1,462。

## 5. 整体架构（4 层）

```text
┌─ 资产层 ─────────────────────────────────────────────┐
│ baker/mesh_baker.py (438)   把 mesh/UE5 烘成 Scene Capsule (.npz) │
│ world/capsule.py (119)      P×6×S×S RGB(sRGB) + radial depth + ESDF │
├─ Python 运行时/适配层 ───────────────────────────────┤
│ ops/splitspace.py (1524)    SplitSpaceSensor / GBufferSplitSpaceSensor │
│ ops/visual_dr.py (554)      相机/材质/光照/光度/深度 DR          │
│ ops/esdf.py (106)           3D-ESDF 查询/碰撞                  │
│ world/mutator.py (207)      反事实干预 + 确定性回滚             │
│ adapters/                   Isaac/RoboLab(1462)、MuJoCo、AirSim、OpenFlyV2、UE5 │
├─ 原生算子层（C-ABI） ────────────────────────────────┤
│ CUDA v4 (csrc)  /  Metal (csrc)  /  Ascend C (ascend_npu) │
├─ 构建/加载层 ────────────────────────────────────────┤
│ ops/compiler.py (243)       按 GPU sm_XX 用 nvcc JIT 编译并缓存 │
│ CMakeLists / setup.py / ascend build.sh                     │
└─────────────────────────────────────────────────────┘
```

## 6. CUDA 核心算子概览（对照用）

CUDA v4 是一条 “位姿 → 投影 → 分桶 → 光栅/光线步进 → 融合输出” 流水线：

```text
link poses ──► k_prepare_isaac_cameras / k_convert_rh_links
           ──► k_project_and_shade_verts_v4   (SE(3)+PBR+ACES+投影, cu:2422)
           ──► k_bin_triangles_v4             (近平面裁剪≤2片 + 16×16 tile 分桶, cu:2565)
           ──► k_raster_lightfield_tiles_v4   (光场 raymarch + 动态网格 z-buffer, cu:2835)
           ──► k_raster_gbuffer_v4            (G-Buffer + 动态网格融合, cu:3335)
           ──► k_pack_gbuffer_bg_f16 / k_apply_sensor_dr
```

关键点：

- 16×16 tile、256 线程/block；
- 硬件纹理 `tex2D<float4>`（`csrc/splitspace_kernels.cu:837`）做探针双线性，是 CUDA 侧的硬件依赖；
- `SharedTriV4` 预归一化边函数 + `1/z`、`RGB/z`，只对获胜面做一次除法；
- 多数细节与 Ascend 版一一对应，区别是 Ascend 用 256-lane 软件 TMU 替代硬件纹理单元，
  且 Ascend 对标的是 CUDA v3.1（kernel version `0x300`），CUDA 主分支已有 v4。

## 7. 上游来源与验证提示

- 仓库里 `ascend_npu` 的 receipt 标注 `Gemini-4-Carbon Co-Audited`，ada receipt 的库路径是
  Windows `.gemini/antigravity/...` 的 agent 临时目录；性能数字应视为作者自报，落地前需独立复现。
- Mode B 并非 byte-identical：receipt 中 91.2% FP16 精确匹配、最大误差 93/255。
- 主包 `spatialrt/` 未接入 Ascend，`ascend_npu/` 是独立模块。
