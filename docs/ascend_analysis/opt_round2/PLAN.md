# Ascend SpatialRT · Round 2 Plan（2026-12-17）

> 依据 `PROFILE.md` 的 msprof + ablation 归因，按 `stage-opt-loop` ④ 选 lever。
> 所有收益估算均基于实测时间占比（Amdahl 上界），不含猜测；实施后必须走
> `verifier/pipeline.sh --tag opt_<name>`（完整改前/改后验证）才可合并。

## 一 候选 lever 排序

| 优先 | lever | 类型 | 预期收益（推算依据） | 风险 | 对应 skill |
|---|---|---|---|---|---|
| **P0-1** | **Job 粒度细化**：row-level job（已证）+ 小 N 的 tile-level job | 多核调度/负载均衡 | `row_jobs` ablation 实测位一致：N64 8.24→5.98 ms（**1.38×**）、N128 12.21→11.36（**1.08×**）、N1024 86.19→83.68（**1.03×**）、Mode A N64 1.79→1.65（1.08×）；N=1 仅用 8/48 核，tile 级理论再降 ~2.5–4×（0.88→~0.3–0.4 ms） | 低（仅调度，已验证输出位一致）；tile 级需处理跨核 camera 缓存/预筛重复成本 | `ascendc-op-craft` §三 #9、`ascendc-multicore-interaction`、`bottleneck-router`（小 N 并行度） |
| **P0-2** | **动态三角形短表扫描标量化消除**：lightfield 移植 gbuffer 的 row-ymask 过滤，或 prefilter 时直接按 tile 分桶（保持 tid 升序） | 标量内环→数据布局/算法 | canonical Mode B dyn 中短表扫描 **11.99 ms（13.9%）** + prefilter 1.26 ms；Mode A dyn 短表 3.44 + prefilter 1.26 ms（占 Mode A dyn 26%）；对照 gbuffer 短表仅 3.44 ms ⇒ 目标降到 ~2–3 ms，**Mode B dyn 预计 1.10–1.12×（86→~76 ms）**，Mode A dyn ~1.25× | 中低（UB 布局紧张：当前 183.34/184 KB；需保 tid 顺序保位等） | `ascendc-op-craft`（布局/UB/多核）、`external-cannbot-ops-ascendc-tiling-design`、`bottleneck-router`（标量内环） |
| **P0-3** | **UHD（S>128）标量路径向量化**：复用 S≤128 的 256-lane cubemap 软件 TMU，按 tile cone UV 子矩形 MTE2 入 UB（S=160/192/256 面尺寸 102–256 KB，需子块而非整面） | 算子慢·需自研（标量→SIMD） | s160 64² N256：80.5 ms 中 **95% 为静态 probe trace/RGB**，scalar 98.2%；同样像素量 S=128 路径按面积折算约 5–10 ms ⇒ 目标 **≥4×（≤20 ms）**；作者 RL render ~80 ms/step（总 step ~124 ms）⇒ 训练 SPS ~1.9×；S=192/256 同样收益 | 高（新 SIMD 路径 + 子矩形 tiling/UB 预算 + 0-ULP 精度契约） | `ascendc-op-craft`（能力四件套）、`external-cannbot-ops-ascendc-tiling-design`、`external-cannbot-ops-ascendc-performance-best-practices`、`external-cannbot-ops-ascendc-evolution-strategies` |
| **P1-1** | **Trace 迭代成本削减（探针先行）**：4a 每 tile 自适应早停（仅对已收敛 tile 不跑满 5 iter）；4b 单 face tile 专用 `dir_to_cubemap_uv` 快路径（scalar fmask 分支，省 6-face select） | 算法/向量指令数 | trace 迭代 + final depth 41.45 ms（static 65.7% / dyn 48.0%）；`iters=3/4` 全局减迭代省 19%/9% 但 depth MAE 197/70 mm（不可接受，仅证明可省空间）；若 30–50% tile 可早停 2 iter，预计省 8–14 ms（**1.10–1.18×**）；单 face 快路径为位等候选，预计省 5–8%（需探针测单 face tile 占比） | 中高（早停语义/精度；须先做 residual 分布与微基准；可能需 lossy 批准） | `ascendc-op-craft`（写法/位等阶梯）、`bottleneck-router`（标量/向量）、`external-cannbot-ops-ascendc-performance-best-practices` |
| **P1-2** | **动态光栅化优化**：`rasterize_tile_triangles_256` 每三角形固定 256-lane 计算，三角形小、占 6.2 ms（Mode B dyn 7.2%）/ 8.1 ms（Mode A dyn 46%） | 向量指令/算法 | 若光栅 2× ⇒ Mode B dyn −3 ms（1.04×），Mode A dyn −4 ms（**1.25×**）；需先 profile 每 tri 指令/命中像素比 | 中（数学边方程与 tie 判定须位等，L2） | `ascendc-op-craft`、`external-cannbot-ops-ascendc-performance-best-practices` |
| **P2-1** | RGB bilinear gather（10.64 ms，static 16.9%）进一步压缩：face 缓存与 depth 缓存解耦/复用、减少 2-plane 移位指令 | 向量/内存排布 | 理论上限 10.6 ms；已有 opt3/opt7（RGBA8 更慢）结论，建议先做 face-cache 命中率/MTE2（2.7 ms）探针再定 | 中（改布局牵连 capsule/缓存） | `ascendc-op-craft`、`external-cannbot-ops-ascendc-performance-best-practices` |
| **P2-2** | 其余小项：非 trace 10.8 ms 的去重（ray 生成每 stage 重算 3–4 次）、tstate GM 往返、oak 向量化（当前 +0.2%）；preseed 优化需分浅/深场景 | 微优化 | 单项均 <1.5% 或需重排循环（cache 失效风险）；oak 仅真桌面场景可能有意义 | 低-中 | `ascendc-op-craft` |

## 二 收益推算（Amdahl 上界）

以 canonical Mode B dynamic 128² N1024 = **86.13 ms**（static 63.06 ms）和 UHD s160 = **80.54 ms** 为基准：

| lever | 目标段原耗时占比 | 预计算子级加速 | 推得整体收益上限 |
|---|---|---|---|
| P0-1 row job（已实测） | 调度尾部 N64 36% / N1024 3–4% | 尾工作量 16→11 tile-row（N64） | N64 ≤1.45×（实测 1.38×）；N1024 ≤1.04×（实测 1.03×） |
| P0-1b tile job（小 N） | N1 仅 8/48 核、N8 32/48 核 | 最大核工作量 8→2 tiles（N1） | N1 ≤4×（扣每核预筛/launch 后约 2.5–3×） |
| P0-2 短表消除 | 短表 11.99 ms（13.9%）+ prefilter 1.26 ms | 扫描量 O(tiles×vis_cnt)→O(row_tri) ，参考 gbuffer 3.44 ms | 省 ~8–10 ms ⇒ 1.10–1.12×（Mode B dyn）；Mode A dyn 省 ~2.5–3 ms ⇒ 1.18–1.25× |
| P0-3 UHD 向量化 | s160 scalar 68.52 ms aiv（98.2%） | 标量→256-lane；目标 ≤20 ms | 80.5→≤20–25 ms（**≥3.2–4×**）；RL step 124→≤65 ms ⇒ SPS ≤1.9× |
| P1-1a 自适应迭代 | trace 迭代 41.45 ms（48% dyn） | 若 30–50% tile 省 2/5 迭代 | 省 8–14 ms ⇒ 1.10–1.18× |
| P1-1b 单 face 快路径 | trace 向量 33.7 ms | 假设省 20–30% UV 投影指令 | 省 3–5 ms ⇒ 1.04–1.06×（待探针） |
| P1-2 光栅优化 | raster 6.23 ms Mode B / 8.12 ms Mode A | 若子级 2× | Mode B 1.04×；Mode A dyn 1.25× |
| P2-1 RGB gather | 10.64 ms（16.9% static） | 假设子级 1.3× | 省 ~2.5–3 ms ⇒ 1.04×（风险/收益待探针） |

**组合目标（未叠加顺序冲突，取保守）**：canonical Mode B dyn 86→~68–72 ms（**1.2–1.27×**），
static 63→~55–58 ms；Mode A dyn 17.7→~10–12 ms（**1.5–1.8×**）；RL UHD S=160 80.5→≤20–25 ms
（**≥3.2–4×**）。所有目标必须在 `pipeline.sh` 完整门禁下实测确认。

## 三 选定与放弃

| 决定 | lever | 理由 |
|---|---|---|
| 本轮实施（先做） | **P0-1 row/tile job**、**P0-2 短表消除** | 低风险、位等/可证、有明确实测收益；`row_jobs` 已验证 1.38×（N64）且 SHA 位一致 |
| 本轮立项（并行推进） | **P0-3 UHD 向量化** | 作者 RL 路径（S=160）最大瓶颈；能力四件套见 §八 |
| 先跑探针再决定 | P1-1（自适应迭代/单 face）、P1-2（光栅）、P2-1（RGB cache） | 收益需先测单-face tile 占比 / residual 分布 / face-cache 命中；避免盲改 |
| 暂缓 | P2-2（sort/preseed/tstate/oak） | 单项 <1.5% 或当前场景 oak 无开销；cross-stage 循环重排有 cache 失效风险 |

## 四 假设与歧义

| 假设/歧义点 | 取舍 | 依据 |
|---|---|---|
| 短表重排/分桶是否改变像素输出 | 要求保持每个 tile 内三角形 **tid 升序** 与原有顺序一致，且 z-test tie 行为不变 | rasterize 逐 tri 顺序更新 best_z；乱序可能改变 tie 结果；先按位等验证 |
| job 粒度细化是否改变输出 | 每个 tile 输出只依赖本 tile 输入与缓存读取，跨 tile 无写竞争；`row_jobs` 已实测 SHA 位一致 | 输出 buffer 按 tile 独立写；缓存为 UB 私有 |
| UHD 向量化与标量路径数值 | 目标 0 ULP（同公式同顺序）；若 SIMD 数学顺序有差异，先出 ULP 实测再决定是否走 lossy 批准 | 原则 10/16：跨路径改数学须 L2 对拍 |
| 全局减迭代（iters=3/4）是否可接受 | **不接受**：depth MAE 197/70 mm、max 2.77 m（`raw/iters_accuracy.json`）；只允许不影响精度的自适应早停（若 threshold 导致 >0 ULP 须批准） | 实测精度数据 |
| oak 当前无开销 | 仅在 canonical dense robot 测得 +0.2%；真实桌面（author_align arena）重新测前不宣称无关 | `raw/prof_summary.json` |
| N=1 只用于在线 RL 延迟 | 单相机 N=1 有 8 行 job、8 核；tile job 可能重复每核 prefilter/project 成本，需测净收益 | `raw/n_scaling_sched.json` |

## 五 改动范围声明（S1，预备）

| 文件/路径片段 | 用途 |
|---|---|
| `ascend_npu/csrc/k_ascend_render_lightfield.cpp` | job 粒度、短表/分桶、UHD 向量化入口 |
| `ascend_npu/csrc/k_ascend_render_gbuffer.cpp` | job 粒度、短表策略（若同改） |
| `ascend_npu/csrc/splitspace_ascend910b_vec_v2.h` | UHD 向量采样、单 face 快路径、光栅（后续） |
| `ascend_npu/csrc/splitspace_ascend910b_common.h` | 共享 sampling/bounds helper（如需） |
| `ascend_npu/csrc/host_acl_helpers.cpp` | 若小 N 切分需调整 launch_cores/job 参数（不新增分配） |
| `verifier/pipeline.sh` + `verifier/run_confirm` | 每轮完整改前/改后验证（自动跑 `verifier/pipeline.sh --tag opt_<name>`） |

### 范围外改动（无则写「无」）

| 文件/路径片段 | 理由 |
|---|---|
| 无（profiling 脚本/ablation 构建只在 `verifier/profiling/` 与 `verifier/results/`，不进生产） | — |

## 六 精度核验分级

| lever | 分级 | 依据 |
|---|---|---|
| P0-1 job 粒度 | **L1** | 纯调度；`row_jobs` 已证 SHA 位一致；仍需 pipeline 全套位一致门禁 |
| P0-2 短表/分桶 | **L1（需位等证据）** | 不改数学；但须验证每个 tile 内三角形顺序/取舍不变 → smoke/parity/perf 输出 SHA 位一致 |
| P0-3 UHD 向量化 | **L2** | 新 SIMD 数值路径（bilinear/UV/累加顺序可能变化）→ 逐 op 对拍 UHD 标量参考；0 ULP 才可称无损；>0 ULP 走 lossy 批准 |
| P1-1 自适应迭代 / 单 face | **L2** | 改动迭代/数学表达式；单 face 优先要求 0 ULP；早停若引入阈值需批准 |
| P1-2 光栅优化 | **L2** | 改边方程/渲染顺序可能引入 >0 ULP；须对拍原 rasterize |
| P2-1 RGB 布局/缓存 | **L1/L2** | 若仅缓存替换且输出位等→L1；改字节布局→L2 |

> 每轮合入前跑完整流水线：
> `bash verifier/pipeline.sh --tag opt_<name>`（基线 `verifier/baseline` 自动重建 +
> 全量 L1/L2/L3 + 逐位一致/精度/性能门禁，`qualification_summary.md` status=PASS 才合入）。

## 七 继承 lever

无归档复用（本仓库自有 Ascend 后端，不涉及归档包）。

## 八 算子立项卡（P0-3 UHD 向量化，必填）

| 件 | 内容 |
|---|---|
| IO 契约 | 输入：`probes_rad_cm[P,6,S,S]` fp32、`probes_rgb[P,6,S,S,3]` u8、`cam_deg[N,6]`、mesh/poses；输出：`out[N,H,W,4]` FP16 RGB-D；吸收 UHD 标量路径（当前每像素标量读 GM）；**禁止中间物化到 GM**；UB 子块缓存 + 现有 scratch；无多消费者别名；数值目标：与现 UHD 标量路径 **0 ULP**；形状门控：`S>128`、`S∈{160,192,256}`、`P≤42`、`V/T` 现 caps |
| Tiling/多核/双流 | AIV-only，48 核走运行时 `GetBlockNum()`/platform caps（不硬编码）；每 tile 16×16 由 cone bounds 算每个 active face 的 UV 子矩形（如 16–64 px 边），MTE2 2D 子块 DMA 入 UB（深度+RGB 分离/复用），256-lane CPU-free gather 双线性 + 3 probe 累加；子块双缓冲预取下一 tile；AIC/AIV 保持现状（AIC 只跑策略 GEMM）；tail 用 P0-1 的 tile 级 job；blockDim/job 扫描作为 pre-register 探针 |
| 官方/参考实现 | 内部参考：`splitspace_ascend910b_vec_v2.h` S≤128 2-plane Gather 软件 TMU 路径（同仓库）；外部工艺：`external-cannbot-ops-ascendc-tiling-design`、`external-cannbot-ops-ascendc-performance-best-practices`、`external-cannbot-ops-ascendc-evolution-strategies`；对照四指标：带宽/占用/缓冲级数/同步数 |
| 预登记门 | 形状：s160 64² N256 P42 dense（主）、s192 128² N256、s256 128² N64；op 级目标：主形状 render ≤20 ms（≥4×）；微基准先过（子块 DMA vs 标量 GM 读带宽对账、UB 容量≤184 KB、0 ULP 对拍）；过门再进全档矩阵与 `pipeline.sh` |
| 重开新自由度 | 不适用（新 lever）；若子块 DMA 方案失败，下一自由度：按 face 分块全屏 pass / SIMT 路径（`external-cannbot-ops-ascendc-simt-best-practices`） |

## 九 后续实验（P1 探针计划，先于写码）

1. **单-face tile 占比 & residual 分布探针**：在 profiling build 中统计每个 tile 的
   `superset_fmask` bit 数与 trace 每轮 `max|Δt|` 分布（只落统计，不改生产），
   决定 P1-1a/P1-1b 上界；
2. **RGB face cache 命中率**：统计每 probe 每 camera 的 `ensure_rgb_face` 加载次数/字节
   vs 复用 tiles，评估 P2-1；
3. **tile-level job 原型**：改 job=(cam,tile) 并测 N=1/8/32/64/1024，对拍位一致与
   重复 prefilter/project 代价；
4. **P0-2 分桶原型**：lightfield 移植 gbuffer row-ymask 或 tile 分桶，0 ULP 对拍 + 全量
   `pipeline.sh` 验收。
