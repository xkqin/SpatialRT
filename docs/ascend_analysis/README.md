# SpatialRT 昇腾（Ascend）后端分析文档

- 上游仓库：`https://github.com/xkqin/SpatialRT.git`
- 本地代码：`/home/songyz/code/spatialrt`
- 分析基线 commit：`92a6d7a1f58f56da7bb567cc9fa735a8579227b8`（2026-12-15）
- 许可证：Apache-2.0
- 分析范围：以 `ascend_npu/` 为主，必要处对比 CUDA 主路径 `csrc/`

## 文档索引

| 文档 | 内容 |
|---|---|
| [01_project_overview.md](./01_project_overview.md) | 项目定位、主要用途、多模块大模型接入方式、代码量、整体架构、CUDA 核心算子概览 |
| [02_ascend_implementation.md](./02_ascend_implementation.md) | 昇腾后端实现方式（Ascend C / AscendCL / ctypes）、功能矩阵、硬编码上限、A2/A3 可行性与性能数据、风险 |
| [03_ascend_scheduling_dataflow.md](./03_ascend_scheduling_dataflow.md) | 昇腾调度逻辑图、数据流图、UB 布局、全流程分析 |
| [04_optimization_opportunities.md](./04_optimization_opportunities.md) | 可优化空间（按优先级）与测量建议 |
| [05_validation_plan.md](./05_validation_plan.md) | 验证环境构建、精度/性能/RL 指标验证方法、门限与迭代验收流程 |
| [06_aic_aiv_and_rl_structure.md](./06_aic_aiv_and_rl_structure.md) | 确认 AIC/AIV 分工（AIV-only 渲染 + 模型 GEMM 双流并发）与项目“渲染引擎 + RL 验证”两块内容 |
| [07_ascend_code_path_map.md](./07_ascend_code_path_map.md) | Ascend 实现整体代码路径地图：Mode A/B、S≤128/UHD、调度/阶段/缓存/动态/输出/DR/验证路径 |
| [spatialrt_backend_qualification_guide.md](./spatialrt_backend_qualification_guide.md) | 作者给出的新硬件后端分级验收标准（L1–L4）、资产清单与交付回执要求 |
| [08_comprehensive_validation_method.md](./08_comprehensive_validation_method.md) | 综合验证方法：改前 vs 改后同机成对对比（不做 CUDA 对标）+ 作者验收述求映射与门禁 |
| [opt_round2/PROFILE.md](./opt_round2/PROFILE.md) | Round 2 profiling：msprof 管道占比 + ablation 分段归因 + UHD/小 batch 画像 |
| [opt_round2/PLAN.md](./opt_round2/PLAN.md) | Round 2 优化计划：候选 lever 排序、Amdahl 收益推算、精度分级与 UHD 算子立项卡 |
| [opt_round2/RESULT_P0.md](./opt_round2/RESULT_P0.md) | P0-1 job 粒度 + P0-2 短表消除实施结果：perf 1.01–1.5×、输出全位等、验证记录 |
| [opt_round2/AUDITFIX_VERIFICATION_REPORT.md](./opt_round2/AUDITFIX_VERIFICATION_REPORT.md) | PR #12 审计修复完整验证报告：complete pipeline 门禁矩阵、性能/位等结果、扩展功能回归用例与原始产物索引 |

## 核心结论摘要

1. **A2 后端已存在**：`ascend_npu/` 是独立、非 stub 的 Ascend C 实现，约 4,876 行设备/主机 C++，含 Mode B（光场）与 Mode A（G-Buffer）两个 `KERNEL_TYPE_AIV_ONLY` kernel。
2. **不是“全功能”**：只覆盖渲染核心；缺 Visual DR、ESDF/WorldMutator、Isaac/RH 预处理、主包 adapter 接入、多卡；
   且有固定场景规模上限（P≤42、V≤296/1024、可见三角≤528/1024），超限静默截断。
3. **性能**：910B2 相对 A800 单卡，静态约慢 4 倍，动态约慢 13–16 倍；
   证据为仓库自报 receipt，建议独立复现。
4. **A3（910C）**：同 `dav-c220-vec` 指令集，编译层面风险低；但 `DEFAULT_AIV_CORES=48` 与 tile workspace
   写死，A3 若 AIV 更多会跑不满，且无 910C 实测 receipt；需参数化 + 重新标定。
5. **优化空间大**：瓶颈判断为 PIPE_V 指令数 + 同步停顿（非 HBM 带宽）；
   优先项是 Compare 后的 `PipeBarrier<PIPE_V>()`、迭代内 `V_S` 面掩码、3 字节 RGB gather、
   batch 上限 100、标量 oak/UHD/动态预处理。
