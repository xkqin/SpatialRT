# Ascend SpatialRT · Round 2 Profile（2026-12-17）

> 按 AI4S-OptiPilot-Harness `stage-opt-loop` 节拍：①profiling → ②top-N/空泡定位 →
> ③bottleneck-router 分类 → ④PLAN lever。本文件只陈述 profiling 事实，优化方案见 `PLAN.md`。
> 所有原始聚合产物在 `docs/ascend_analysis/opt_round2/raw/`，采集脚本在 `verifier/profiling/`。

## 一 采集配置

| 项 | 值 |
|---|---|
| 设备/环境 | POD `10.119.9.18`，Ascend910B2（48 AIV/卡），CANN 9.3.0.P257，Python 3.12.13，torch_npu 2.10.0.post7 |
| 被测构建 | `verifier/build_current/`（当前 opt_final + fail-closed guard），Release `-O3 -DNDEBUG`；lf sha `30f7d520…`、gb sha `40b9588f…` |
| 主采集 | `msprof` L0 task-based（`--ai-core=on --aic-mode=task-based --task-time=l0 --ascendcl=on`），解析 `op_summary_*.csv` 的 `aiv_time / aiv_vec_time / aiv_scalar_time / aiv_mte2_time / aiv_mte3_time` |
| 采样协议 | 每 case 3 次 warmup + 6 次计时取中位数；同二进制重复测 4 次总时长漂移 <0.3%，>1% 视为有效差异 |
| Stage 归因 | 仅 profiling 用 ablation kernel（`verifier/profiling/build_*`，不进入生产）：cut trace / cut final RGB / cut preseed / cut sort / cut rasterize / cut prefilter / cut shortlist / iters=3,4 / force row jobs |
| 数据文件 | `raw/prof_summary.csv`（14 个 msprof case）、`raw/ablation_pipe.json`、`raw/stage_ablation.jsonl`、`raw/n_scaling_sched.json`、`raw/iters_accuracy.json` |

## 二 时间大头 top-N

### 2.1 代表性 case 的 msprof 结果（墙钟 / 设备 kernel 时间 / 管道占比）

| case | dur ms | aiv ms | vec% | scalar% | mte2% | mte3% | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| B canonical static 128² N1024 | 62.92 | 60.11 | 77.0 | 21.0 | 6.9 | 1.3 | 16.2K |
| B canonical dyn+shadow 128² N1024 | 85.99 | 82.41 | 65.3 | 34.9 | 5.0 | 0.9 | 11.9K |
| B canonical dyn 无 shadow | 83.37 | 80.08 | 66.1 | 35.5 | 5.1 | 1.0 | 12.2K |
| B canonical dyn+shadow 128² N4096 | 334.49 | 330.69 | 65.1 | 35.1 | 5.0 | 0.9 | 12.2K |
| B canonical static 80² N1024 | 27.00 | 25.77 | 75.4 | 21.1 | 8.4 | 1.2 | 37.7K |
| B light dyn+shadow 128² N1024 | 56.41 | 54.60 | 69.9 | 29.4 | 5.7 | 1.4 | 18.1K |
| A canonical static 128² N1024 | 1.30 | 1.26 | 82.6 | 23.5 | 2.4 | 15.9 | 735K |
| A canonical dyn+shadow 128² N1024 | 17.65 | 16.94 | 52.7 | 56.6 | 0.2 | 1.2 | 57.6K |
| **B proxy S=192 P16 12-link 128² N256** | **273.94** | 242.89 | **0.7** | **99.0** | 0.0 | 0.0 | 933 |
| **B s160 P42 dense 64² N256（RL 形状）** | **80.38** | 69.80 | **2.2** | **98.2** | 0.0 | 0.0 | 3.18K |
| **B s256 P16 128² N64** | **92.77** | 61.66 | **0.7** | **99.0** | 0.0 | 0.0 | 689 |
| B canonical dyn+shadow oak(3×alpha<−1.5) 128² | 86.19 | 82.51 | 65.3 | 34.9 | 5.0 | 0.9 | 11.9K |
| B canonical dyn 128² N1 | 0.79 | 0.64 | 50.4 | 48.6 | 4.9 | 0.7 | 1.1K |
| B canonical dyn 128² N64 | 8.09 | 5.17 | 65.1 | 35.2 | 4.9 | 0.9 | 7.8K |

**要点**：S≤128 Mode B 是 **PIPE_V 指令数 + PIPE_S 标量** 双主导（`vec+scalar≈100%`），
MTE2 仅 5–8%、MTE3 ≤1.4%，非显存带宽瓶颈；S>128 UHD 路径 **scalar 98–99%**（vec 仅 0.7–2.2%）。
Mode A 静态极快（1.3 ms），动态路径与 Mode B 共用动态/光栅逻辑。

### 2.2 Mode B（S≤128 canonical 128² N1024）分段归因（ablation，ms）

基准：static 63.06 ms / dyn+shadow 86.38 ms（`raw/stage_ablation.jsonl`）。

| # | 段 | static ms | dyn ms | 占总 dyn | 证据 |
|---|---|---:|---:|---:|---|
| 1 | probe trace 迭代 + final depth/err | **41.45** | **41.45** | 48.0% | `no_final_rgb − no_trace` |
| 2 | RGB bilinear gather（3 probe） | **10.64** | **10.64** | 12.3% | `base − no_final_rgb`；msprof vec 6.5 / mte2 2.7 |
| 3 | 非 trace 基础开销（rays/sort/preseed/tstate/输出） | **10.83** | ~10.8 | 12.5% | `no_trace`（vec 6.1 / scalar 4.3 / mte3 0.77） |
| 4 | 动态前置 `prefilter_cam_triangles_v2` | — | **1.26** | 1.5% | `no_shortlist − no_prefilter` |
| 5 | 每 tile 三角形短表扫描 + preload | — | **11.99** | **13.9%** | `no_raster − no_shortlist`（scalar 主导） |
| 6 | 动态光栅化 `rasterize_tile_triangles_256` | — | **6.23** | 7.2% | `base − no_raster`；msprof vec 6.52 / scalar 1.52 |
| 7 | 接触阴影（shadow on/off） | — | **2.5–2.8** | ~3% | msprof shadow on vs off |
| 8 | 顶点投影/其余动态开销 | — | ~1.2 | ~1.4% | 余量（`no_prefilter` 与动态增量对账） |

* 排序（insertion sort）ablation：`base − no_sort` = **0.85 ms（1.3%）**，不是大头；
* preseed sweep：canonical static 去掉 preseed 反而 62.17 vs 63.06 ms（略快），但 light 去掉后
  45.29→55.79 ms（多迭代 10.5 ms，preseed 对浅场景是净收益）；应保留并重新评估种子策略；
* `iters=3/4` ablation：static 63.06→51.34/57.32 ms（−19%/−9%），但深度 MAE 197/70 mm、
  max 2.77 m（位匹配 78%/90%），**不可直接减迭代**，说明应做"仅对已收敛 tile 早停"而非全局降迭代。

### 2.3 Mode A（canonical 128² N1024）

| # | 段 | ms | 证据 |
|---|---|---:|---|
| 0 | 静态 G-buffer copy 基线 | 1.30 | `raw/prof_summary.csv` |
| 1 | 动态总增量（17.65−1.30） | 16.35 | msprof vec 8.92 / scalar 9.58 |
| 1a | rasterize_tile_triangles_256 | **8.12** | `base − no_raster`（vec 6.54 + scalar 2.76） |
| 1b | row/tile 短表扫描 + preload | **3.44** | `no_raster − no_shortlist`（scalar 主导） |
| 1c | prefilter_cam_triangles_ymask_gb | **1.26** | `no_shortlist − no_prefilter` |
| 1d | 顶点投影 + 4-caster 阴影 + 输出 | ~3.5 | `no_prefilter − static` |

### 2.4 UHD（S>128）路径

| case | 墙钟 ms | aiv scalar% | vec% | 说明 |
|---|---:|---:|---:|---|
| s160 P42 dense 64² N256 静态 | 76.93 | — | — | 无动态 |
| s160 P42 dense 64² N256 dyn+shadow | 80.54 | 98.2 | 2.2 | 动态/阴影仅 +3.6 ms（4.5%） |
| s192 P16 12-link 128² N256 dyn+shadow | 274.65 | 99.0 | 0.7 | 同像素量较 S=128 慢 ~10×+ |
| s256 P16 12-link 128² N64 dyn+shadow | 92.77 | 99.0 | 0.7 | 同上 |

**95% 时间在 UHD 的逐像素标量 probe trace / RGB 采样**（`trace_single_probe_uhd` 5 次迭代，
每像素每 probe 直接从 GM 标量读 cubemap 4/12 个字节），向量单元几乎闲置。
作者 RL（`verifier/author_align`）默认 S=160 64² N=256，render ~80 ms/step，是训练 SPS
（~2K env-steps/s）的主要瓶颈之一。

### 2.5 小 batch / job 粒度（`raw/n_scaling_sched.json`）

| N | base Mode B dyn ms / FPS | row_jobs Mode B dyn ms / FPS | base Mode A dyn ms | row_jobs Mode A dyn ms |
|---:|---:|---:|---:|---:|
| 1 | 0.876 / 1.14K | 0.873 / 1.15K | 0.505 | — |
| 8 | 1.438 / 5.56K | 1.442 / 5.55K | 0.665 | — |
| 32 | 3.423 / 9.35K | 3.387 / 9.45K | 0.903 | — |
| 64 | **8.243 / 7.76K** | **5.977 / 10.71K（1.38×）** | 1.786 | 1.654 |
| 128 | 12.213 / 10.48K | 11.358 / 11.27K（1.08×） | 2.594 | — |
| 1024 | 86.188 / 11.88K | 83.680 / 12.24K（1.03×） | 17.754 | 17.675 |

* `row_jobs` ablation（强制行级 job）输出 SHA 与生产实现**逐位一致**（N=64/1024 Mode B 与
  N=64 Mode A 已核对），证明收益来自调度粒度而非数学变化；
* N=1/8/32（N<bnum 已走 row job）：`whole_cam_jobs=true` 时 N=64 每核 1–2 个相机 job
  （尾核 2×，wall/aiv 差 36%），行级 job 把最大工作量从 16 tile-row 降到 11 tile-row；
* N=1 仅 8 个行 job → **48 核只用了 8 核**；若把 job 细到 tile 级（64 tiles/48 核，最多
  2 tiles/core），理论延迟上限可再降 ~4×（需实验验证缓存局部性损失）。

### 2.6 oak 材质

canonical dense mesh 注入 1/3 顶点 `v_col.a=−2.0`：86.19 vs 86.38 ms（**−0.2%，无显著开销**）。
说明当前 canonical 场景几乎不命中 oak 像素；真实桌面场景（author_align arena）需另测，
不作为本轮主 lever。

## 三 流水空泡分析

| 项 | 值 | 判读 |
|---|---|---|
| host 侧占比 | canonical dyn：wall 86.13 vs kernel 85.99 ms（0.16%）；Mode A dyn 0.7%；N=1 约 10% | **device-bound**，非 host-bound/launch-bound |
| 核内 busy | `aiv_vec_time + aiv_scalar_time ≈ aiv_time`（>98%） | 无流水空泡；耗时是向量/标量指令本体 |
| MTE 占比 | MTE2 5–8%、MTE3 ≤1.4% | 非 HBM 带宽瓶颈（不需要先做 tiling 重排/带宽对账） |
| 依赖串行点 | 3 probe stage 全 tile 两趟 GM tstate（6KB/tile）；RGB face 复用 slot1 会驱逐 depth face | 结构性开销，但单段占比小（non-trace 10.8ms 内） |
| 负载尾部 | N1024 差 ~3–4%（48 核均分 ceil）；N64 差 ~36%；N1 仅 8/48 核 | job 粒度过粗 ⇒ 调度 lever（见 2.5） |
| 其他 | oak 0.2%、sort 1.3%、preseed 直接成本小 | 低优先 |

## 四 瓶颈初判（bottleneck-router 分类）

| 场景 | 瓶颈类型 | 判据（数据） | 主要目标 |
|---|---|---|---|
| Mode B S≤128 静态/动态 | **算子慢·需自研 / PIPE_V 指令数**（叠加标量 S 管） | vec 65–77%、scalar 21–35%、MTE 低、device-bound | trace 迭代 41.5ms、RGB 10.6ms、动态短表 12ms + 光栅 6.2ms |
| Mode A 动态 | **标量内环 + PIPE_V 光栅** | scalar 56.6%、vec 52.7%（aiv 16.9ms） | 光栅 8.1ms、短表 3.4ms |
| UHD S>128（RL S=160） | **标量内环慢（S 管逐条目）** | scalar 98–99%、vec 0.7–2.2%；动态仅占 4.5% | 逐像素标量 probe trace/RGB 采样向量化 |
| 小 batch N≤64 | **多核并行度/负载均衡不足** | N1 8/48 核；N64 尾差 36%；row_jobs 1.38× 且位一致 | job 粒度细化 |
| oak | 当前无显著瓶颈 | +0.2% | 暂缓（真桌面场景另测） |

## 五 路由落盘

| 项 | 值 |
|---|---|
| routed_to | `ai-for-science-ai4s-profiling` + `profiling-analysis`（采集/归因）；`bottleneck-router`（标量内环慢 / 算子慢·自研 / 多核）；`ascendc-op-craft`（写核手艺/能力四件套/复审四问）；`external-cannbot-ops-ascendc-tiling-design`、`external-cannbot-ops-ascendc-performance-best-practices`、`external-cannbot-ops-ascendc-evolution-strategies`（策略/工艺检索）；`ascendc-multicore-interaction`（多核切分） |
| 路由结果 | 命中（本地均存在；负结果台账 `negative_ledger --show` 无 scalar/vector/shortlist/UHD 同类阻塞记录） |

## 六 数据可复算

- `verifier/profiling/run_profile_case.py`：单 case 计时/哈希；
- `verifier/profiling/run_msprof_suite.sh` + `parse_msprof.py`：14-case msprof 套件；
- `verifier/profiling/build_prof_variants.sh` + `run_stage_ablation.sh`：ablation 构建与计时；
- `verifier/profiling/run_scaling_sched.py`：N scaling / row_jobs / UHD 分段；
- 原始聚合：`raw/prof_summary.csv`、`raw/ablation_pipe.json`、`raw/stage_ablation.jsonl`、
  `raw/n_scaling_sched.json`、`raw/iters_accuracy.json`。
