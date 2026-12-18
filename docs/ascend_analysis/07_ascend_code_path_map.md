# 07 Ascend 实现代码路径地图（整体概念）

> 目标：给出一张可对照代码的“路径地图”——从 Python/主机入口到 2 个设备 kernel，再到
> kernel 内按 S、场景规模、任务粒度分出的各条执行路径，以及每条路径的功能、触发条件和
> 性能/已知问题归属。对应最终源码快照：`verifier/opt_final_src/`。

## 1. 顶层路径树

```text
Python 层
 ├─ SplitSpaceAscendSensor.render(cams, poses, out=..., DR tensors=...)
 │    ├─ torch_npu Tensor 输入 → 零拷贝、当前 NPU stream 异步执行         [主路径]
 │    └─ numpy 输入 → 内部 NPU buffer + 同步 + 拷回 CPU
 │
 ├─ 直接 C-ABI（verifier/perf/bench）
 │    ├─ spatialrt_ascend_render_lightfield_batch       (老 ABI，无 DR)
 │    ├─ spatialrt_ascend_render_lightfield_batch_dr    (新 ABI，带 DR 指针)
 │    └─ spatialrt_ascend_render_gbuffer_batch          (Mode A)
 │
 └─ Runtime:
      AscendRuntime → param ring(256 槽) + 84MB tile workspace(48 核×256 tile)
      launch_cores = min(N_cams*tiles_y, 48)  → AIV-only kernel
```

设备侧只有 **2 个主 kernel**：

| Kernel 文件 | 模式 | 功能 | 输出 |
|---|---|---|---|
| `ascend_npu/csrc/k_ascend_render_lightfield.cpp` | **Mode B** | 360° Scene Capsule 光场（最多 3 个 probe 加权）+ 动态网格 + 接触阴影 + oak/DR | `[N,H,W,4]` FP16 RGB-D |
| `ascend_npu/csrc/k_ascend_render_gbuffer.cpp` | **Mode A** | 静态 G-Buffer 背景 + 动态网格 z-test + 接触阴影 + oak/DR | 同上 |

公共组件：`splitspace_ascend910b_vec_v2.h`（SIMD 引擎/缓存/光栅/输出）、
`splitspace_ascend910b_common.h`（相机/着色/oak/tabletop DR）、
`host_acl_helpers.cpp`（AscendCL host / C-ABI）、`spatialrt_ascend.py`（Python 封装）。

## 2. Mode B（光场）路径

### 2.1 调度 / 并行路径

```text
kernel(k_ascend_render_lightfield, AIV-only, ≤48 blocks)
 ├─ 每 block job 划分
 │   ├─ whole_cam_jobs 路径：N_cams≥bnum 且 tile 数/尺寸合法 → job=1 个相机
 │   └─ row_strip 路径：否则 → job=1 个相机的一行 tile
 ├─ batch 组装
 │   ├─ whole_cam：32-cam 窗口 + 按最近探针 p0 分组
 │   └─ row：单相机最多 256 个 tile
 ├─ 3 阶段 probe 累积（primary-first）
 │   ├─ st=0：d_init1 preseed + NN seed + trace(5 iters)
 │   ├─ st=1/2：读 tstate；按 pw/收敛跳过或复用 d1 / n_iters=5/1/0
 │   └─ 非 final：tstate 6KB 写 per-core GM workspace；final：融合输出
 └─ 最终阶段
     ├─ 接触阴影（shadow_mode==1 && L≥2）
     ├─ 动态网格（has_dyn=V>0 && T>0）
     └─ 输出写回
```

### 2.2 按 S 分的两条渲染路径

| 路径 | 触发条件 | 行为 | 状态 |
|---|---|---|---|
| **SIMD 路径** | `S <= 128` | 256-lane PIPE_V；UB 双槽 64KB 深度面缓存 + RGB 别名；`Gather` 软件 TMU；3 probe 多阶段；85cm 不连续门控 | **已优化路径**：两平面 uint16 RGB、面掩码归约重叠、无 oak 跳过；Mode B 静态 +8.6%、动态 +6.1% |
| **UHD 标量路径** | `S > 128`（作者 RL 的 S=160） | `uhd_direct_cube`：逐像素 scalar `trace_single_probe_uhd`，直接 scalar 读 GM 面数据，1 stage 内逐像素循环 3 probe；无 UB 缓存/无 preseed | **未优化**：RL 训练当前瓶颈（约 94ms/步/256 envs），最大剩余优化空间 |

### 2.3 SIMD 路径关键子路径

| 子路径/函数 | 功能 | 备注 |
|---|---|---|
| `UbCubemapCache` | 深度面双槽 LRU，RGB 面覆盖 slot1；`S<=128` 每面 64KB | RGB 采用两平面 uint16 布局（`R|G<<8` + `B`），4B/texel |
| `dir_to_cubemap_uv_256` | 方向 → cube face + UV（无分支 Compare/Select） | 每 probe 每轮迭代 + 最终各调用 |
| `sample_probe_depth_nn_256` | NN 种子深度（Gather） | stage0 种子 |
| `sample_probe_depth_bilin_256` + `gather_depth_bilin_from_offsets_256` | 4 角深度 Gather、span>85cm 取 NN、否则双线性 | 面掩码归约与索引计算重叠（opt5） |
| `resolve_exact_face_mask_256` / `face_mask_reduce_*` | 6-bit 精确活跃 face 掩码 | 不能替换为 cone 保守掩码（会 3× 变慢） |
| `sample_probe_final_depth_and_rgb_256` | 最终深度 + 遮挡误差 + 4 角 RGB 双线性 | RGB 两平面 gather（opt3 主要收益） |
| 动态网格 | 每相机 `project_and_shade_verts_simd`（`L≤32`）或标量 fallback（`L>32`）；`prefilter_cam_triangles_v2`；每 tile shortlist + `rasterize_tile_triangles_256`；上限 `V≤296`、可见三角 `≤528`（超限静默截断） | 支持 link material / key light DR |
| 接触阴影 | `vec_min_max_256` AABB early-out + 4 caster + 逐 link 衰减 | 每 tile 有多次 V_S（剩余优化点） |
| oak 材质 | `best_mat < -1.5` 时逐像素标量木纹；网格无 oak 顶点时跳过整个 pass（opt6） | 作者场景有桌面 oak，canonical 机器人无 |
| 输出写回 | `tile_w==16 && W%4==0` → MTE3 快路径；否则 **MTE3 `DataCopyPad` 逐行按字节 DMA** | 原标量回退 bug（ISSUE-001）已修复 |
| DR 扩展 | `..._batch_dr` 传 4 个设备指针：per-cam intrinsics、per-world link_mat、world_light、world_tabletop；后接 `dr_post.py` 的 torch post-DR | 仅 author-align 链路使用 |

### 2.4 数据形态

- 探针 RGB：`S≤128` 两平面 uint16（64KB/面）；`S>128` 原始 3B/texel（UHD scalar 读取）。
- tstate：每 tile 6×256 float（6KB），阶段间写 per-core GM workspace（48 核共 84MB）。
- 深度面缓存：双槽 LRU；RGB 复用 slot1，RGB 访问会驱逐该深度面。

## 3. Mode A（G-Buffer）路径

```text
k_ascend_render_gbuffer
 ├─ job：whole_cam 或 camera-row
 ├─ 每 ty 条带：
 │   ├─ fast_full_strip 路径：W≤256 && W%8==0 && tile_h==16
 │   │     → 一次 MTE2 整条 depth(16KB)+RGB(12KB) 进 UB，背景来自 UB Gather
 │   └─ 标量回退路径：否则逐像素从 GM 读 bg depth/RGB
 ├─ 动态网格（同 Mode B 的 SIMD/标量顶点着色 + 光栅 + z-test）
 ├─ 接触阴影（L≥12 时自动启用）+ oak（无 oak 顶点时跳过）
 └─ 输出 write_tile_output_256（MTE3 快路径 / MTE3 DataCopyPad 任意宽度路径）
```

性能上 Mode A 极快（静态 128 约 76 万 FPS），本轮优化基本不影响（~1.00×）。

## 4. 主机 / Python / 构建路径

| 路径 | 位置 | 功能 |
|---|---|---|
| C-ABI | `splitspace_ascend910b.h` / `host_acl_helpers.cpp` | 旧/DR lightfield、gbuffer、内存/stream helper、param ring、kernel version |
| Python 封装 | `ascend_npu/spatialrt_ascend.py` | `AscendRuntime`/`NpuBuffer`/`SplitSpaceAscendSensor`，torch_npu 零拷贝、numpy 同步路径、探针布局打包 |
| 构建 | `ascend_npu/CMakeLists.txt` / `build.sh` | CANN 9.2.1，`SOC_VERSION=Ascend910_9391`，产出 host `.so` + lf/gb 设备 kernel `.so` |
| 验证 | `verifier/` | smoke、parity、perf（canonical/light）、generalization、author_align（P1-P4）、overlap、BASELINE.md |
| 基线/优化 | `verifier/BASELINE.md`、`verifier/baseline/`、`verifier/opt_final_src/` | 冻结测试协议、基线快照、优化日志（含负结果） |
| 问题记录 | `verifier/KNOWN_ISSUES.md` | ISSUE-001 已修复；ISSUE-009（full-DR 对齐差距）等 |

## 5. 一条路径的速查表

| 问题 | 对应路径 |
|---|---|
| 正常 S≤128 渲染并加速 | Mode B → SIMD 路径 → 3 阶段 probe → 动态/oak/阴影 → MTE3 快/DataCopyPad 输出 |
| 作者 RL 的 S=160 渲染 | Mode B → UHD 标量路径（无缓存/逐像素） |
| 非 4 对齐宽度输出 | Mode B/A → `write_tile_output_256` 任意宽度分支 → MTE3 `DataCopyPad` 逐行 DMA（已修复） |
| 大场景超限 | 动态网格 UB 上限（V≤296/1024、可见三角≤528/1024）→ 超限静默截断 |
| DR / 作者方法对齐 | Python DR controller → 3D DR 指针渲染 + `dr_post.py` torch post-DR → DAgger 训练/评估 |
| 性能测试 | `verifier/run_perf.py --fixture canonical` |
| 正确性/泛化 | `run_smoke` / `run_parity` / `run_generalization` |
