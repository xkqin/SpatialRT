# 04 昇腾后端可优化空间

分析基于 `ascend_npu/csrc/` 源码静态阅读，行号相对该目录。
瓶颈判断：**PIPE_V 指令数 + 同步停顿**为主，显存带宽不是首要瓶颈（见 `03_ascend_scheduling_dataflow.md`）。

## 1. 优化清单（按优先级）

| 优先级 | 优化点 | 位置 / 证据 | 预期收益 | 难度 |
|---|---|---|---|---|
| **P0** | **消掉热循环里 Compare 后的 `PipeBarrier<PIPE_V>()`**：检查是否可用更轻同步或批处理；CMPMASK 由后续 Select 顺序消费，理论可在一条 V 流水内衔接 | `vec_v2.h:296,306,397,408` | 很大（每 tile 数百次屏障） | 中（需硬件验证） |
| **P0** | **把 `resolve_exact_face_mask_256` 的 `V_S` 挪出迭代**：迭代内用 `superset_fmask`（锥体保守集）做向量 select，只在最终收敛后求一次精确面；或用标量几何直接算 fmask，不读回向量 | `vec_v2.h:518-543,927`；`lightfield.cpp:807` | 大（约 15 次 V→S 停顿/tile） | 低-中 |
| **P0** | **RGB 预打包 RGBA8**：128×128×4B=64KB 正好塞进 slot1；`gather_rgb_texels_256` 从 2×u16 Gather + 拆字节变为 1×u32 Gather | `vec_v2.h:937-995,1098-1158` | 大（RGB 阶段 V 指令大幅减少） | 低（改 capsule/缓存格式） |
| **P0** | **批处理上限 100 → ~252**：128×128 可同时批 3 相机，复用同 probe/face 的 UB 缓存并摊销排序 | `lightfield.cpp:548,600`（bt 只有 8 bit，最大 255） | 中-大（DMA/排序摊销） | 低 |
| **P1** | **减少 tstate GM 往返**：tstate 双缓冲（UB 余量约 8.7KB，需挤出 ~3KB）或小批量 tile-major 处理（2 tile 流水），把 6KB 读写在 UB 内完成 | `lightfield.cpp:892-898,946-955` | 中-大（少 MTE 同步） | 中 |
| **P1** | **减少 V_S 型 min/max**：把阴影 early-out 的 4 次 `vec_min_max_256` 合并成一次归约 + 一次 V_S；`apply_oak` 前用 rasterize 里的标志位代替 `vec_min_max(best_mat)` | `vec_v2.h:196-212`；`lightfield.cpp:987-1000` | 中 | 低 |
| **P1** | **向量化 `apply_oak_material`**（256-lane，和 shadow 一样）或把木纹预计算成纹理/查表 | `vec_v2.h:1966-2011` | 大（有桌面的场景） | 中 |
| **P1** | **向量化 UHD（S>128）路径**：按 64/256 像素批量，按 tile UV 范围把 cubemap 子块 MTE2 到 UB 再复用软件 TMU | `lightfield.cpp:821-866` | 很大（现在 720p 仅 15.5 FPS） | 高 |
| **P1** | **小 N_cams 的 job 粒度**：job 从 (cam, row) 细化到 (cam, row, tx_chunk) 或 (cam, tile)，填满 48 核 | `lightfield.cpp:546-552`；`gbuffer.cpp:182-186` | 中（单相机场景可达数倍） | 低 |
| **P1** | **排序换计数/桶排序**：key 范围小（pid≤42、face≤6、lc≤15），用 1-2 pass counting/radix 替代插入排序 | `lightfield.cpp:707-715,779-787` | 中（标量 pipe） | 低 |
| **P2** | **cubemap 面按锥体子矩形 DMA**：用 `cone_bounds` 只搬需要的 UV 子块（如 32×32），而非整面 64KB；缓存按矩形打 tag | `vec_v2.h:470-514,618-650` | 中-大（DMA + 缓存命中率） | 中 |
| **P2** | **静态网格数据一次加载**：`v_pos/v_nrm/v_col/v_link/tris` 与相机无关，可复用 depth_slot 空闲区做一次 DMA，而不是每相机逐顶点标量读 | `vec_v2.h:1553-1568` | 中（V=294 时约 6k 标量 load/相机） | 中 |
| **P2** | **动态三角预计算**：每相机一次生成并缓存 `AscSharedTri`（避免每 tile 重算）；lightfield 用 gbuffer 的 row-ymask 预筛替代每 tile bbox 扫描 | `lightfield.cpp:1088-1124`；`vec_v2.h:1831-1868` | 中 | 中 |
| **P2** | **输出双缓冲**（2×2KB，从 8.7KB 余量出）让 MTE3 与下个 tile 计算完全重叠 | `vec_v2.h:2014-2077`；`lightfield.cpp:816` | 小-中 | 低 |
| **P2** | **A3 适配**：运行时查可用 AIV 数（替换 `DEFAULT_AIV_CORES=48`）、按核数重算 `TILE_WS_TOTAL_BYTES`、重新标定 S/分辨率 | `host_acl_helpers.cpp:30-33,187,273` | A3 线性提升的前提 | 低 |
| **P3** | 动态调度/工作窃取（若 c220 支持 GM 原子；否则加权交错分配） | `lightfield.cpp:550-552` | 随负载方差 | 中 |
| **P3** | 融合 preseed 与 stage0、复用射线/cone 跨 stage | `lightfield.cpp:687-742,810` | 小-中 | 中 |

## 2. 关键项说明

### 2.1 Compare 后 `PipeBarrier<PIPE_V>()`

```cpp
// vec_v2.h:289-307
__aicore__ inline void VCmp4(...) {
    AscendC::Compare<float, uint8_t, false>(...);
    AscendC::PipeBarrier<PIPE_V>();
}
__aicore__ inline void VCmpBC1_4(...) {
    AscendC::Compare<float, uint8_t, false>(...);
    AscendC::PipeBarrier<PIPE_V>();
}
```

`VCmpBC1Sel4`、`VCmpSSel4`、`VCmpSSelBC1_4` 都基于它们，`dir_to_cubemap_uv_256`、
bilinear、trace 中 Compare/Select 非常密集。若该屏障不是 CMPMASK 消费所必需，可改为更轻同步或合并，
这是最值得先用 profiler 验证的一项。

### 2.2 迭代内 `V_S` 面掩码

`trace_and_accum_probe_256` 每次迭代调用 `sample_probe_depth_bilin_256`
→ `resolve_exact_face_mask_256` → `V_S` + 标量读 UB（`vec_v2.h:538-541`）。
可先用锥体保守 `superset_fmask`（标量已算出）做所有面的向量 Gather + 按 `v_fbit` select，
仅在最终结果上做一次精确面过滤；代价是 seam tile 多搬 1 个面，换来迭代内零 `V_S`。

### 2.3 RGB 预打包 RGBA8

当前 `probes_rgb` 是 3 字节打包，`gather_rgb_texels_256` 需要：
2 次 `Gather<uint16_t>` + 4 次移位 + 4 次 Cast + 若干 Select（`vec_v2.h:937-995`）。
改为 RGBA8 后每角点一次 `Gather<uint32_t>`（4B），并用 `VShr` 取 R/G/B/a；
UB slot1 是 64KB，128×128×4B 正好 64KB，容量不增加。
需要在 capsule 烘焙/加载或 `ensure_rgb_face` 首次加载时做一次 3→4 字节转换。

### 2.4 batch_tile_cap 只有 100

`batch_tile_cap = (tiles_per_cam <= 100) ? 100 : MAX_BATCH_TILES;`（`lightfield.cpp:548`）
- 128×128：64 tiles/cam → 最多 1 个相机；
- 80×80：25 tiles/cam → 最多 4 个相机；
- `sort_keys` 低 8 bit 存 bt（≤255），lc 占 4 bit（≤15）。
把 cap 提到 252 可让 128×128 批 3 个相机（192 tiles），提高 p0/face 相同的相机间的缓存复用。

### 2.5 小 N_cams 并行度

`N_cams < bnum` 时 `total_jobs = N_cams * tiles_y`，且每 job 是一整行。
单相机 128×128 只有 8 个 job → 仅 8/48 核。可把 job 细化到 `(cam, ty, tx_chunk)`，
或当 `total_jobs < bnum` 时按 tile 拆分（每 chunk 16-64 tiles）。

### 2.6 UHD 路径

`S > 128` 时 `uhd_direct_cube` 分支走逐像素标量循环（`lightfield.cpp:821-866`），
`GetValue/SetValue` + `trace_single_probe_uhd` 标量查表。
建议按 64/256 像素批量，利用 `cone_bounds` 把 cubemap 相关子块 MTE2 到 UB，
用与 S≤128 相同的 256-lane 软件 TMU 路径。

### 2.7 oak 材质

`apply_oak_material_tile_256` 先 `vec_min_max_256(best_mat)`（带 V_S），
若存在 `mat < -1` 则逐像素标量 `apply_oak_material_if_needed`
（内部遍历 L 个 link、调用 `eval_natural_oak_wood_srgb` 多个噪声八度）。
可：
1. 在 `rasterize_tile_triangles_256` 里维护一个标量标志，避免无 oak 时的 `V_S`；
2. 把逐像素材质计算向量化为 256-lane（与接触阴影相同风格）；
3. 或把木纹烘焙成小纹理/查表，向量 `Gather`。

## 3. 测量建议（避免盲改）

仓库没有分阶段 profiling 数据。建议先加打点（`GetSystemCycle()` 或 msprof）量出：

1. 每 tile 的 **PIPE_V 时间 vs MTE2/MTE3 等待 vs 标量时间**；
2. `resolve_exact_face_mask` 的 `V_S`、Compare 后的 `PipeBarrier` 各占多少；
3. tstate GM 往返实际耗时（L2 命中情况）；
4. 动态路径中 oak、prefilter、rasterize、逐 tile 短表扫描各自占比；
5. 不同 `N_cams` / 分辨率下各核是否跑满。

调整优先级：

- 若 PIPE_V/同步占大头 → 先做 P0 三项（屏障、V_S 外提、RGBA8）+ P1 oak 向量化；
- 若 MTE 等待明显 → 再做 tstate 双缓冲、子矩形 DMA、输出双缓冲；
- A3 上先完成核数/workspace 参数化，再复测上述指标。

## 4. 优化时的约束（不能破坏）

- UB 预算 184KB TMP_UB_OFFSET，当前用 183.34KB；标量栈 < 384B；
- `SetMask64()` 必须在 `Gather<uint16_t/half>` 后恢复；Gather<half> 会把 mask 设成 128-lane；
- `dcci` 参数失效与输出回写在首尾必须保留；
- 与 CUDA 的 parity 目标（当前 Mode A 87.55 dB / Mode B 62.96 dB，Mode B 非 byte-identical）需回归验证；
- 场景规模上限（P≤42、V≤296/1024、可见三角≤528/1024）当前是硬编码，扩展需重新核算 UB 布局。
