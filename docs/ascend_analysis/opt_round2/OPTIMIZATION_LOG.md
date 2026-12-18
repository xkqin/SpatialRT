# Ascend SpatialRT 正向优化记录与下一步计划

> 只记录已验收/已保留的正向修改。所有收益均为 POD Ascend910B2（48 AIV）同机
> before→after 实测；未特别说明时输出与改前逐位一致。
> 依据：`verifier/BASELINE.md`（Round 1）、`docs/ascend_analysis/opt_round2/RESULT_P0.md`（Round 2 P0）。

## 一、已保留的正向修改

| 日期/轮次 | 编号 | 优化点 | 改动内容 / 位置 | 精度与验证 | 实测收益 |
|---|---|---|---|---|---|
| 12-16 R1 | **opt3** | S≤128 RGB cubemap cache 两平面 uint16 打包 | RGB cache 改为 `R\|G<<8` + `B` 两平面，替代 3 字节奇偶 2×Gather + shift/select 解包 | 输出逐位一致；smoke/parity/perf SHA 一致 | Mode B static **+6.3–6.8%**，dynamic **+4.2–4.7%** |
| 12-16 R1 | **opt5** | 面掩码归约与索引/权重计算重叠 | `resolve_exact_face_mask_256` 拆为 start/finish，在 UV/权重计算前发出归约，仅保留一次 `V_S` 等待 | 输出逐位一致 | opt3 基础上再 **+~2%** |
| 12-16 R1 | **opt6** | 无 oak 顶点时跳过 oak 材质 pass | `apply_oak_material_tile_256` 及 per-tile `vec_min_max_256` 在网格无 oak 顶点时整体跳过 | 输出逐位一致；canonical robot 无 oak 顶点 | Mode B dynamic 再 **+0.2–0.3%** |
| 12-16 R1 | **ISSUE-001 fix** | 修复奇数宽/高标量回退输出 | `write_tile_output_256` 标量回退改为 MTE3 逐行 `DataCopyPad` | generalization **5/5 PASS**；smoke/parity hash 不变 | 性能持平；综合后相对冻结基线 static **+8.5–9.0%**、dynamic **+5–6.3%** |
| 12-17 R2 | **P0-1** | Job 粒度细化（调度 / 负载均衡） | ① Mode B/A 统一 row-level job（取消 `whole_cam_jobs`）；② 小 N（`N_cams < 2*bnum`）按 max-work 拆 row tile chunks（N1：8→32 jobs）；③ lightfield `launch_cores=48`，空闲 block 立即退出 | 纯调度，输出逐位一致；smoke/parity/func_matrix/generalization/extended/stability PASS | 静态 N64 **1.33–1.39×**；`row_jobs` ablation：dyn N64 **1.38×**、N1024 **1.03×**，Mode A N64 **1.09×**；UHD 仅调度：s160 **1.096×**、s192 **1.114×**、s256 **1.450×**；小 N：N1 **1.77×**、N8 1.22×、N32 1.13×、N64 **1.51×**、N128 1.17× |
| 12-17 R2 | **P0-2** | 动态三角形短表扫描标量化消除 | prefilter 输出打包 `ymask + tx-span` meta（`tiles_y<=16 && tiles_x<256`）；按 row 建短表并缓存于 per-core workspace slot 255；每 tile 按 x-span 过滤行短表，替代全量短表标量扫描；保持 tile 内 `tid` 升序；保留 legacy bbox fallback | 输出逐位一致；16/16 canonical perf 输出 SHA 与改前一致；UHD s160/s192/s256 SHA 一致 | 与 P0-1 组合验收：Mode B dyn 80² N64 **1.389×**、80² N1024 **1.090×**、128² N64 **1.499×**、128² N1024 **1.125×**、128² N4096 **1.111×**；Mode A 约 1.00–1.09×；Python sensor dyn 128² N1024 **1.092×** |
| 12-17 R2 | **P0-3** | UHD（S≤256）精确 SIMD 向量化（方案A，含行带缓存） | `uhd_exact_simd.h`：正确舍入软件向量 `fma/div/sqrt`（Dekker/位截断 TwoProd、TwoSum、精确残差与 tie-to-even 阈值；`fma` 修复 double-rounding/极小 addend tie，`div/sqrt` 位修正）；精确标量顺序 trace/bilinear RGB-D/dir_uv；RGB 小整数专用 `UhdFmaIntB`；大面 UB cache（S≤169）+ 行带 MTE2 缓存（S=192/256，行带溢出标量回退）；尾部 16KB scratch；匹配标量收缩顺序（dot y→x→z、bilinear 项顺序、`1+42*perr²` FMA） | 输出与标量基线 **0 ULP / FP16 100% 位一致**：s160 P=4 多模式（orig/linear/const_rgb/rand_dep/zero_rgb）、s160/s192/s256 多 probe 随机 capsule、s160 dyn/static、s192 proxy dyn、s256 dyn/static 全部 BITMATCH；硬件压力：FMA tie/tiny-c/cancel/随机 390k+ 0 差异、div/sqrt 边界 0 差异；smoke/parity/func/functional/generalization/extended/stability PASS；canonical perf 16/16 SHA 一致 | s160 64² N256 P42：dyn+sh **80.28→43.63 ms（1.840×）**，static **76.61→40.81 ms（1.877×）**；s192 proxy **273.00→146.29 ms（1.866×）**；s256 **92.67→37.87 ms（2.447×）** |

**累计口径**：相对冻结基线，匹配 case 综合约 Mode B static **1.12–1.50×**、dynamic **1.15–1.59×**
（Round 1 opt3/5/6 + ISSUE-001 fix + Round 2 P0-1/P0-2；P0-3 在 UHD 形状上单独再达
**1.84–2.45×**）。注意 P0 的 before 是 Round 1 `opt_final` 构建，不能把表中两轮百分比直接相乘。

> 注：P0-3 早期记录中的 s160 3.046× / 3.266× 使用的是未修复 double-rounding tie 的
> `UhdFma`（在极小 addend/常数深度 fixture 上会产生 1 ULP 差异，且 S192/S256 SHA 不匹配），
> 已废弃并按正确舍入的精确版本重新测量；当前表内为该精确版本的最终实测。

## 二、下一步优化点

| 优先级 | 优化点 | 现状 / 关键动作 | 目标与预期收益 | 验证门禁 |
|---|---|---|---|---|
| **P0-3 已闭环** | UHD S=192/256 行带缓存 + 精确 FMA 修复 | 已完成 S=192/256 行带缓存与正确舍入 `UhdFma`（修复 tiny-c tie double-rounding），s160/s192/s256 全部 0 ULP、SHA 与 baseline 一致；实测 headroom 已有 1.84–2.45× | 若继续追性能可再做软件 FMA 指令级压缩（当前精确 FMA 约 57 条 vector op vs 旧非精确 25 条） | 已完成定向门禁；完整流水线 `pipeline.sh --profile complete` 待整跑 |
| **P0 完整验收** | Round 2 P0 合入前整跑验证流水线 | P0-1/P0-2 的定向门禁已通过；需运行完整 4 regimes × 3 seeds × 900-step author_align 等全套 | 无额外性能收益；确保 status=PASS 后可合入 | `bash verifier/pipeline.sh --profile complete --tag opt_round2_p0` |
| **P1-1** | Trace 迭代成本削减（探针先行） | trace 迭代 + final depth 占 41.45 ms（static 65.7% / dyn 48.0%）；先测单-face tile 占比与收敛/残差分布：4a 仅对已收敛 tile 早停；4b 单-face UV 快路径省 6-face select | 若 30–50% tile 省 2 次迭代：**1.10–1.18×**；单-face 快路径约 **1.04–1.06×**（待探针确认） | 单-face 须 0 ULP；早停若引入阈值需 lossy 批准与精度对拍 |
| **P1-2** | 动态光栅化优化 | Mode A dyn 光栅占 8.12 ms（46%），Mode B dyn 占 6.23 ms；每三角形固定 256-lane 计算，先探针每 tri 指令/命中像素比 | 光栅子级 2×：Mode B dyn **1.04×**，Mode A dyn **1.25×** | 边方程/tie 判定位等 L2 对拍 |
| **P2-1** | RGB bilinear gather 进一步压缩 | 10.64 ms（static 16.9%）；已有 opt3/opt7 负结果，需先测 face-cache 命中率与 MTE2 2.7 ms 归因，再做缓存解耦/复用 | 子级 1.3× 约再 **+4%**；理论上限 10.6 ms | 序列布局改动须输出位等或 L2 对拍 |
| **P2-2** | 其余小项 | 非 trace 基础开销 10.8 ms：ray 生成跨 stage 重算 3–4 次、tstate GM 往返、preseed 分浅/深场景调优、真实桌面场景 oak 复测 | 单项多 <1.5%；oak 仅在真实桌面场景有意义 | 逐项输出位等；完整流水线 |

> 完整流水线 `p0_3_uhd_complete`：26/27 gates PASS（功能/哈希/性能/稳定性/
> checkpoint parity/ablation 全过）；唯一 FAIL 为 `author_align_delta_le_2pp`，
> 已验证为 RL 训练本身非确定性（同 seed 同 baseline 两次 150-step 训练 loss 从 step18
> 分叉；baseline vs current 渲染观测 0 差异；固定 checkpoint 评测 77.73% vs 77.73%）。
