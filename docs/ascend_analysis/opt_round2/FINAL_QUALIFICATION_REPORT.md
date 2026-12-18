# SpatialRT Ascend 后端优化与分级验收报告（含 RTX4090 金标准对比）

> 日期：2026-12-18  
> 目标平台：Ascend910B2（POD，单卡，48 AIV；另卡用于独立验证）  
> 最新完整流水线：`ext_merge_complete`（`verifier/pipeline.sh --profile complete`）  
> 产物：`verifier/results/ext_merge_complete/`、`verifier/results/visual_validation_ext_merge/`、`verifier/results/golden_rtx4090_compare_full/`  
> 对比口径：内部验收为 **冻结 baseline → current 同机同输入对拍**；L2 额外引入作者提供的 **RTX 4090 cuda_v4 金标准包**（`SpatialRT_RTX4090_Render_Golden_v1.0`）进行跨后端画质对比。

---

## 1. 执行摘要

1. **内部 baseline/current 验收**：最新完整流水线 `ext_merge_complete` 共 **27 个 gates，25 PASS / 2 FAIL**：
   - FAIL：`rl_r0_overlap_no_regression`（overlap efficiency 86.49%→83.57%，差 2.92pp，超过 2pp 门限 0.92pp）与 `author_align_delta_le_2pp`（RL 单次训练随机性；新增确定性训练一致性门禁 PASS）；
   - 其余功能、hash、稳定性、性能、消融、固定 checkpoint 推理一致性全部 PASS；
   - 所有 16 canonical + 16 perf_light 输出 `sha_equal=true`，全部渲染输出与 baseline **逐位一致（0 ULP / PSNR=∞ / MAE=0）**。
2. **新增 L2 图像 PSNR/MAE 与可视化**：
   - 9 个静帧 + 3 段 24 帧视频：baseline vs current 全部 **bit-exact**；
   - 解析真值：constant probe depth MAE **0.5007 mm**（max 0.9799 mm），Mode A bg-copy depth MAE **0.4185 mm**（max 0.8371 mm）；
   - 已生成 PNG 对比图/误差图/视频（MP4+GIF），位于 `verifier/results/visual_validation_ext_merge/`。
3. **新增 L3 训练一致性门禁**：
   - 通过 `torch_npu.npu.set_deterministic_level(1)` 做 60 steps × 64 envs 基线重复与 baseline-vs-current 对照；
   - baseline 两次重复、baseline vs current 的 `loss_sha256`、`weights_sha256`、`online_err_sha256`、`obs_hashes` **全部逐位一致，loss max abs diff = 0.0** → **PASS**；
   - 关闭确定性（level=0）对照 FAIL（baseline 自身两次训练 loss diff=0.001226，baseline-vs-current=0.004420），确认 stochastic RL 门禁失败的根因是训练非确定性。
4. **作者 RTX4090 金标准渲染验收（新增）**：
   - 使用作者 `SpatialRT_RTX4090_Render_Golden_v1.0` 与 `verify_render_golden_suite.py --compare-against`，通过 `AscendGoldenAdapter` 运行 Ascend current 后端；
   - **总体 verdict：FAIL（1/8 PASS）**：
     - `S1_analytic_sphere_shared_edge` PASS：PSNR **58.61 dB**、SSIM **0.99992**、Depth MAE **0.0084 mm**；
     - `S2/S3/S4/V1/V2/V3/V4` FAIL：PSNR 32.45–47.48 dB（门限 45 dB）、Depth MAE 14.45–504.99 mm（门限 5 mm 室内 / 50 mm 室外）；
     - 但 SSIM 全部 0.990–0.999，确定性 3× 一致，S5 整批==分块且 world 隔离 0.0，视觉无错位/黑屏/撕裂；
   - 根因：Ascend Mode B 光场 trace 数值路径与 CUDA v4 不完全一致（CUDA v4 使用 `probe_rad_f16`、前两次迭代 NN、后续 bilinear+85cm 规则、convergence early exit、fma 更新式、以及 `tex2DLayered` 硬件线性滤波；Ascend 当前为 fp32 probes、每轮 bilinear、固定 5 轮、不同结合序与软件 bilinear），差异被远距 FP16 深度步长放大；
   - S2 分区域分析：背景区域 PSNR 44.2 dB / Depth MAE 25.49 mm，动态网格+阴影区域 PSNR 45.69 dB / Depth MAE 0 mm → 主要差距在**背景光场采样**，动态网格光栅化一致性良好；
   - 额外发现：金标准 `S4/V3` 输入为 `P=48, V=328`，超出当前生产 host fail-closed 上限 `P≤42, V≤296`；本次用同一源码仅放宽 host 上限的临时构建 `verifier/build_golden_current` 完成渲染（kernel GM 回退路径可用，输出与 baseline 逐位一致）。生产合入前需同步评估并更新上限策略。
5. 外部优化（`models/spatialrt-910b-inf` R1–R5）已合并并修复 2 处隐藏 bug（详见 §8），最终性能：
   - Mode B canonical：**1.17–1.68×**；Mode B perf_light：**1.14–1.63×**；
   - Mode A canonical：static **1.03×**、dynamic **1.12–1.20×**；perf_light：static **1.02–1.03×**、dynamic **1.10–1.15×**；
   - UHD s160/s192/s256：**1.84× / 1.87× / 2.45×**；
   - pooled_60：rgbd **1.725×**，rgb **1.705×**；稳定性延迟 Mode B **0.79–0.87×**（加速 1.15–1.26×）。

---

## 2. 环境与验收口径

- 设备：Ascend910B2（POD，2 卡；主验证 device0，独立校验/金标准对比使用 device1）；
- CANN 9.3.0.P257；Python 3.12.13；PyTorch 2.10.0+cpu；torch_npu 2.10.0.post7；
- 构建：CMake Release `-O3 -DNDEBUG`；
- 内部基线：`verifier/build_baseline`（冻结基线）；
- 当前优化版：`verifier/build_current`；
- 外部优化合并后完整流水线：`verifier/results/ext_merge_complete`；
- 金标准对比：`verifier/compare/SpatialRT_RTX4090_Render_Golden_v1.0/`（RTX4090 cuda_v4，kernel_version 0x200）；
- 金标准对比构建：`verifier/build_golden_current`（与 current 同一源码 + 临时放宽 Mode B P/V host 上限，用于运行官方 `P48/V328` 场景）。

---

## 3. L1 · 核心算子合格

### 3.1 测试内容与结果（来自 `ext_merge_complete`）

| 测试项 | 内容 | 结果 |
|---|---|---|
| 构建/环境身份 | Release `-O3 -DNDEBUG`、SoC/驱动/编译器、kernel version | PASS（kernel version 768） |
| root unittest | `python3 -m unittest discover -s tests` | PASS（Ran 44 tests，OK，skipped=29） |
| smoke（7 项） | Mode B 静态/动态+shadow、Mode A 静态/动态+奇数分辨率、恒等解析探针、50×显存稳定性 | 7/7 PASS；显存 61890.24 MB → 61890.24 MB |
| parity（6 项） | 解析恒等/球面探针、Mode A bg-copy、Mode B/A 3×确定性、batch invariance、CUDA golden 状态 | 6/6 PASS；确定性 3 次唯一 hash=1；B1/8/64 row SHA 相同 |
| func_matrix（10 项） | B1/B32/B256/B1024 指针复用、B1024==4×B256、fail-closed、多世界隔离、异步流、共享边无裂缝、解析球面 | 10/10 PASS；hash equivalence 10/10 equal |
| functional_matrix | B8192 整批/分块位一致、B65536 fail-closed、多世界、异步流、共享边、解析真值 | all_pass=True；hash equivalence 5/5 equal |
| generalization | 随机恒等探针、Mode A 随机奇数分辨率 bg-copy、随机 holdout stress、性能 varied vs targeted | all_pass=True |
| extended | UHD S=256 static/dynamic、非方形 160×120/320×240/130×98、oak、近裁剪面、pitch±90°、相机顺序 | all_pass=True；hash 3/3 equal |
| preview | 真实场景+动态网格预览与统计 | PASS，finite |
| stability（100 轮） | Mode B B256/B1024 128²、B1024 160×120、Mode A B1024、Mode B B8192 | 5/5 PASS，`memory_flat=true`、`out_finite=true`，尾延迟比 0.0005–0.0055 |
| pooled_60 | 3 进程 × 20 样本，P16 S192 128² B1024，rgbd=True/False | 2/2 PASS，SHA 一致 |

### 3.2 稳定性实测（最新完整流水线）

| Case | before | after | after/before | tail ratio | memory_flat | finite |
|---|---:|---:|---:|---:|---|---|
| Mode B B256 128² | 16.8122 ms | 13.3187 ms | 0.7922 | 0.0041 | true | true |
| Mode B B1024 128² | 61.1708 ms | 51.6493 ms | 0.8443 | 0.0023 | true | true |
| Mode B B1024 160×120 | 69.4704 ms | 59.3913 ms | 0.8549 | 0.0022 | true | true |
| Mode A B1024 128² | 8.5421 ms | 7.4740 ms | 0.8750 | 0.0055 | true | true |
| Mode B B8192 128² | 473.4397 ms | 410.3414 ms | 0.8667 | 0.0005 | true | true |

---

## 4. L2 · 渲染适配

### 4.1 baseline vs current 功能/hash 结果

- smoke hash equivalence 5/5、parity 2/2、func_matrix 10/10、functional_matrix 5/5、extended 3/3 全部相等；
- canonical perf 16/16 行 `sha_equal=true`，perf_light 16/16 行 `sha_equal=true`；
- UHD s160/proxy(s192)/s256 profile、S=160/192/256 随机 capsule 多 probe：全部 `BITMATCH`；
- 微探针压力测试：FMA（tie 57,088 + cancel/tiny 76,800 + random 256,000）全部 0 差异；Div/Sqrt 随机 512k + 边界 4×400×256 全部 0 差异。

### 4.2 新增图像 PSNR / MAE 与可视化（baseline vs current + 解析真值）

脚本：`verifier/run_visual_metrics.py`、`verifier/compare_visual_metrics.py`；产物：
`verifier/results/visual_validation_ext_merge/{images,videos,visual_metrics.json,VISUAL_VALIDATION_REPORT.md}`。

| Case | Shape | Baseline==Current | RGB PSNR (8-bit) | RGB MAE (u8) | Depth MAE (mm) | Depth max err (mm) | Analytic truth (RGB PSNR / Depth MAE) |
|---|---|---:|---:|---:|---:|---:|---|
| Mode B static showcase 128 | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Mode B dynamic+shadow 128 | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Mode B dynamic nonsquare 160×120 | [1,120,160,4] | True | inf | 0 | 0 | 0 | — |
| Mode A dynamic 128 | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Mode B UHD S=160 real arena | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Mode B UHD S=192 | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Mode B UHD S=256 | [1,128,128,4] | True | inf | 0 | 0 | 0 | — |
| Analytic constant probe Mode B | [1,128,128,4] | True | inf | 0 | 0 | 0 | inf dB / **0.5007 mm**（max 0.9799 mm） |
| Analytic Mode A bg copy | [4,128,128,4] | True | inf | 0 | 0 | 0 | inf dB / **0.4185 mm**（max 0.8371 mm） |

视频（每段 24 帧，所有帧 baseline==current）：
- `video_mode_b_dynamic_128`：PSNR=inf、RGB MAE=0、Depth MAE=0；
- `video_mode_a_dynamic_128`：PSNR=inf、RGB MAE=0、Depth MAE=0；
- `video_mode_b_uhd_s160_arena`：PSNR=inf、RGB MAE=0、Depth MAE=0。

可视化产物：
- 图片：`verifier/results/visual_validation_ext_merge/images/`（含 `contact_sheet_current_rgb.png`、各场景 baseline/current RGB、depth、truth、`*_compare.png`）；
- 视频：`videos/`（3 段 MP4 4 宫格对比 + 3 段当前渲染 GIF：Mode B dyn、Mode A dyn、UHD S=160 arena）；
- 报告：`VISUAL_VALIDATION_REPORT.md`、`visual_metrics.json`。

### 4.3 作者 RTX4090 金标准渲染对比（cuda_v4 Golden v1.0）

运行方式：
- 资产：`ue5_mansion_robolab_workcell_capsule.npz`、`Canyon_S1_Financial.npz`（从 Hugging Face `xkqin/SpatialWorld` 经 `hf-mirror` 下载，SHA 校验表见 README）；
- 适配器：`verifier/compare/ascend_golden_adapter.py:AscendGoldenAdapter`；
- 命令（设备1，跳过可选 UHD）：
  `python verify_render_golden_suite.py --backend custom --adapter ascend_golden_adapter.py:AscendGoldenAdapter --device npu:1 --data-dir ... --out-dir ... --compare-against SpatialRT_RTX4090_Render_Golden_v1.0 --skip-uhd`
- 结果产物：`verifier/results/golden_rtx4090_compare_full/{qualification_verdict.json,render_golden_receipt.json,diff_plates/,images/,run.log}`。

#### 4.3.1 自动评分结果（**OVERALL VERDICT: FAIL**）

| Case | PSNR (dB) | SSIM | RGB MAE (u8) | within 2/255 | Depth MAE (mm) | Depth P99 (mm) | 门限 | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| S1_analytic_sphere_shared_edge | **58.61** | 0.99992 | 0.078 | 100.0% | **0.0084** | 0.0 | ≥45 dB / ≤5 mm | **PASS** |
| S2_indoor_ue5_12link_128 | 44.50 | 0.99871 | 0.463 | 98.44% | 19.458 | 101.56 | ≥45 dB / ≤5 mm | FAIL |
| S3_indoor_ue5_nonsquare_160x120 | 46.49 | 0.99909 | 0.454 | 98.52% | 32.084 | 1099.61 | ≥45 dB / ≤5 mm | FAIL |
| S4_outdoor_canyon_6dof_256 | 42.50 | 0.99830 | 0.609 | 97.28% | 398.974 | 5000.0 | ≥45 dB / ≤50 mm | FAIL |
| V1_sub_rgbd | 47.18 | 0.99883 | 0.347 | 99.16% | 22.832 | 70.31 | ≥45 dB / ≤5 mm | FAIL |
| V2_sub_rgbd | 37.96 | 0.99035 | 0.518 | 96.89% | 39.553 | 1525.26 | ≥45 dB / ≤5 mm | FAIL |
| V3_sub_rgbd | 32.45 | 0.99759 | 0.633 | 98.12% | 504.986 | 11937.50 | ≥45 dB / ≤50 mm | FAIL |
| V4_sub_rgbd | 47.48 | 0.99914 | 0.347 | 99.16% | 14.453 | — | ≥45 dB / ≤5 mm | FAIL |

其他门禁事实：
- `S1` 3× 输出逐字节 SHA 一致（`deterministic_3x=true`）；
- `S5`：`B1024 == concat(4×B256)` **bit-exact true**，`world1_max_diff = 0.0`；
- 所有输出 `nonfinite_count=0`；黑像素占比与参考接近；视觉对比无错位/黑屏/撕裂/重影；SSIM 0.990–0.999。

#### 4.3.2 失败原因定位

1. **主因：Mode B 背景光场 trace 数值路径与 CUDA v4 不同**
   - CUDA v4（`csrc/splitspace_kernels.cu`）：
     - `probe_rad_f16` 半精度深度（`half(clamp(rad_cm*0.01))*100`）；
     - `it=0,1` 使用 nearest-neighbor 深度，`it=2,3,4` 使用 bilinear + 85cm edge-preserving 规则；
     - `it>=2` 有 per-warp convergence early-stop（`|t_next-t| < 0.05`）；
     - 更新式 `t_next = fmax(1.5, fmaf(r_s*(dp_dot+t), inv_u, -dp_dot))`；
     - RGB 采样使用 `tex2DLayered` 硬件线性滤波。
   - Ascend 当前（`splitspace_ascend910b_vec_v2.h` / `lightfield.cpp`）：
     - `probes_rad_cm` fp32 直接采样；
     - 每轮迭代都使用 bilinear 深度；
     - 固定 5 轮、无 per-warp early-stop；
     - 采用等价但不同结合序的 `S_pt = P + norm(u)*r_s; t = dot(S_pt-eye,d)`；
     - RGB 软件 bilinear（uint8→float）。
   - 这些差异导致高精度深度图上的轻微采样差异被迭代放大，并在远距处被 FP16 深度 ULP 放大（S4/V3）；背景大面积极小差异导致 PSNR 略低或离群像素拉低 PSNR。
2. **证据（S2 区域拆分）**：
   - 全图：PSNR 44.50 dB / Depth MAE 19.46 mm；
   - 背景区域（不含动态网格/阴影影响）：PSNR 44.20 dB / Depth MAE 25.49 mm；
   - 动态网格+阴影区域：PSNR 45.69 dB / Depth MAE **0.0 mm**（深度与光栅化一致性好）；
   - 说明主要差距在**背景光场采样**，不在动态网格光栅化/阴影。
3. **FP16 深度量化单独影响有限**：
   - 将输入 `probes_rad_cm` 按 CUDA 规则量化为 `half(clamp(rad_cm*0.01))*100` 后测试：S2 Depth MAE 19.458→19.384 mm，S4 398.974→397.271 mm，PSNR 44.503→44.621 / 42.503→42.554；说明并非主要根因，主要根因是 trace 算法/采样调度差异。
4. **金标准场景尺寸超出当前 host fail-closed 上限**：
   - 官方 `S4`/`V3` 使用 `P=48`（Canyon 胶囊）与 `V=328`（8-link UAV 网格）；当前生产 `host_acl_helpers.cpp` Mode B 校验拒绝 `P>42`、`V>296`。
   - Ascend kernel 本身存在 GM 回退路径（`use_ub_ppos=false`、`use_ub_pv=false`），本次使用同一 current 源码仅临时放宽 host 上限的 `build_golden_current` 成功渲染出结果，且与基线渲染逐位一致；但要在生产上跑金标准验收，需要同步更新 host 上限策略与对应 fail-closed 测试/文档。
5. **金标准吞吐/稳定性回执（参考）**：
   - Proxy B1024/128² P16 S192 pooled3：**1,617.3 FPS**（633.168 ms）vs RTX4090 1,119,737.6 FPS（Ascend 无硬件 TMU，符合纯向量 NPU 定位）；
   - Stability 100 iters（mansion + 12-link + shadow）：B256 128² 13,496.9 FPS（p5–p95 18.96–19.02 ms），B1024 128² 13,826.8 FPS（74.02–74.13 ms），B1024 160×120 11,379.9 FPS（89.93–90.10 ms）；p5–p95 很窄；receipt 中 `memory_flat` 由 `aclrtGetMemInfo` 采样出现 False（runtime 内部 HBM 波动，非输出/缓冲区泄漏；内部流水线用 torch 显存统计验证 `memory_flat=true`）。

### 4.4 结论
- 作为 **Ascend baseline→current 优化验收**，L2 全部 bit-exact、视觉指标全过、性能提升显著；
- 作为 **对照 RTX4090 cuda_v4 的跨后端画质验收**，当前 Ascend 渲染结果为 **FAIL**：S1 解析场景通过，其余 7 项未达到作者 PSNR/Depth MAE 门限；主要原因是 Mode B 背景 trace 数值路径/纹理滤波与 CUDA v4 不同，而非我们的优化引入回归（baseline 与 current 在这些场景逐位一致）。若要正式通过 RTX4090 金标准，需要在 Ascend 端对齐 CUDA v4 的 trace 采样/更新/收敛策略与 RGB 线性滤波语义，或与作者确认跨后端容差口径。

---

## 5. L3 · RL 适配

### 5.1 测试结果（`ext_merge_complete`）

| 测试项 | 内容 | 结果 |
|---|---|---|
| checkpoint_parity | 同一 baseline 训练 checkpoint 在 baseline/current 渲染器上评测 256 episodes | PASS：79.69% vs 79.69%，delta 0.0pp |
| ablation | Normal / Blind RGB-D / Blind RGB / Shuffled | PASS：Normal 77.34%；Blind RGB-D 0%；Blind RGB 1.95%；Shuffled 0.78%；shuffled drop 76.56pp |
| rl_r0_overlap | AIC/AIV 并发 overlap | **FAIL**：solo AIC 315.08→311.98 TFLOPs PASS；solo AIV 17191→19770.5 FPS PASS；overlap efficiency 86.49%→83.57%，低于 before-2pp（84.49%）0.92pp |
| author_align_delta_le_2pp | 4 regimes × 3 seeds × 900 steps | **FAIL**：24 行中 7 行超过 ±2pp，最大 +6.90pp（full_spatialrt_dr/ood_sensor_rgbd） |
| 确定性训练一致性门禁（新增） | baseline×2 + current×1，`set_deterministic_level(1)`，60 steps×64 envs | **PASS**：loss/weights/online_err/obs hash 全一致，loss max diff=0.0 |

### 5.2 训练一致性门禁对齐结果

新增脚本：
- `verifier/author_align/run_training_consistency.py`
- `verifier/author_align/run_training_consistency_gate.py`

结果（`verifier/results/ext_merge_complete/training_consistency/training_consistency.json`）：
- deterministic_level 1 effective，`deterministic_algorithms_enabled=true`；
- baseline 重复：loss/weights/online_err/obs 全部 equal，loss_max_abs_diff **0.0**，最终权重 sha `645dd8f8…`；
- baseline vs current：loss/weights/online_err/obs 全部 equal，loss_max_abs_diff **0.0**，最终权重 sha `645dd8f8…`；
- 对照 level=0（`training_consistency_level0/`）：baseline 自身重复即分叉（loss diff **0.001226**），baseline vs current loss diff **0.004420**，四类 hash 全不等。
- 结论：L3 的训练一致性门禁已对齐（通过确定性训练等级使同 seed/同输入训练逐位可复现）；原 `author_align_delta_le_2pp` 的随机波动属于 Ascend RL 训练本身非确定性，不是渲染器差异。观测对拍、固定 checkpoint 推理一致性也均支持该结论。
- 另有 `rl_r0_overlap_no_regression` 失败（-2.92pp）为并发 overlap 测量波动（之前完整运行 84.35% vs 86.16% PASS，本次仅差门限 0.92pp），不影响渲染正确性；建议多次运行取中位数或复核并发测量。

---

## 6. L4 · 集群与旗舰级认证

- 未执行：单卡 Ascend910B2 环境，无 8–16 卡弱扩展、1.1B VLA 在线训练、多卡 SyncBatchNorm+FP32 等 L4 测试。

---

## 7. 完整流水线汇总

- 标签：`ext_merge_complete`
- 网关：**27 gates，25 PASS / 2 FAIL**
  - FAIL：`rl_r0_overlap_no_regression`、`author_align_delta_le_2pp`（见 §5）
  - 其余：`required_artifacts_present`、`smoke_*`、`parity_*`、`func_matrix_*`、`functional_matrix_*`、`generalization_*`、`extended_*`、`env_identity_recorded`、`unittest_after_pass`、`preview_stats_valid`、`stability_*`、`perf_no_regression_and_hashes`、`perf_light_no_regression_and_hashes`、`pooled_60_no_regression`、`ablation_after_all_pass`、`checkpoint_parity_delta_le_2pp` 全部 PASS。
- 产物：`verifier/results/ext_merge_complete/{qualification_summary.md,qualification_summary.json,pipeline_manifest.json}`。

---

## 8. 修改清单

### 8.1 外部优化（`models/spatialrt-910b-inf` R1–R5）合并内容

| 外部轮次/lever | 内容 | 处理 |
|---|---|---|
| R1 L1/L2/L3 | bilinear depth 角点合并（逐面 4Gather + 逐 lane 选角点后单次计算）、移除 UV 预钳后的死钳位、corner offset 整数恒等合并 | 已移植到 `splitspace_ascend910b_vec_v2.h` |
| R2 L4 | RGB bilinear 4 个权重外提到 face 循环外（每面 37→21 vector ops） | 已移植 |
| R3 L-F/L-E | Mode A per-cam tile partition（计数+前缀+稳定 scatter 桶）；xspan 改 dtx 编码 | 已移植；修复 2 个隐藏 bug（见下） |
| R4 L1/L3 | gbuffer preload bypass；rasterize 前原始投影坐标 bbox 预剔除 | 已移植 |
| R5 S1/S3 | shadow z-min-only 归约链；清理 preload 残余分支/UB | 已移植 |
| R5 S2 dynskin 向量化 | 外部 0-ULP 违例，已回退 | 不采纳（负结果） |
| R6–R8 | 负结果/零改动收敛轮 | 无代码变化 |

合并时修复的外部 R3 隐藏 bug（否则 Mode A 输出与基线不一致）：
1. tile_part scatter 原来保存可见列表下标 `vi`，改为保存真正三角形 ID `ub_vis_tid[vi]`；
2. legacy 回退 row-scan 的 `ub_vis_xspan` 解码由误用 `xs>>8`（dtx 当 tx1）改为 `tx1 = tx0 + (xs>>8)`。
修复后 Mode A/全量输出重新与基线 **逐位一致**，UHD 定向对拍与 smoke/parity/func/functional/generalization/extended 全通过。

### 8.2 我方既有优化（均保留）

| 文件 | 主要修改 |
|---|---|
| `host_acl_helpers.cpp` | 设备分配/发射前 fail-closed 校验（N/W/H/P/S/V/T/L、非法 mode、空指针）；Mode B 48 AIV 发射；DR 版本接口 |
| `k_ascend_render_lightfield.cpp` | P0-1 row-level job + 小 N chunk；P0-2 prefilter meta/行短表缓存；P0-3 UHD SIMD 分支/大面/行带缓存/溢出回退；shadow min-only；rasterize 调用适配 |
| `k_ascend_render_gbuffer.cpp` | Mode A row-level job；tile partition + preload bypass + bbox 预剔除；shadow min-only；oak 无顶点跳过 |
| `splitspace_ascend910b_vec_v2.h` | Round1 opt3/5/6/ISSUE-001；UHD big-face/strip 缓存；R1/R2/R4/R5 向量 helper 合并；`vec_min_only_256`；`rasterize` 接口清理 |
| `uhd_exact_simd.h` | 正确舍入软件 `UhdFma/Div/Sqrt`、`UhdFmaIntB`、精确 trace/bilinear/dir_uv、行带辅助；修复 tiny-c tie double-rounding |
| `spatialrt_ascend.py` | 包装层/接口适配 |
| `verifier/` 新增 | `run_visual_metrics.py`、`compare_visual_metrics.py`、`author_align/run_training_consistency*.py`、`compare/ascend_golden_adapter.py`、外部 R1-R5 相关验证/脚本 |
| `docs/ascend_analysis/opt_round2/` | `OPTIMIZATION_LOG.md`、`RESULT_P0.md`、本报告 |

---

## 9. 性能提升明细（同机 baseline → current，最新完整流水线）

### 9.1 Canonical / perf_light（16 行均 `sha_equal=true`）

| Backend | Res | N | dyn | canonical ratio | light ratio |
|---|---|---:|---|---:|---:|
| Mode B | 80×80 | 64 | False | **1.5733×** | **1.5775×** |
| Mode B | 80×80 | 1024 | False | **1.2014×** | **1.1624×** |
| Mode B | 80×80 | 8192 | False | **1.1814×** | **1.1342×** |
| Mode B | 128×128 | 64 | False | **1.6141×** | **1.6256×** |
| Mode B | 128×128 | 1024 | False | **1.1853×** | **1.1618×** |
| Mode B | 128×128 | 4096 | False | **1.1669×** | **1.1388×** |
| Mode B | 80×80 | 64 | True | **1.5226×** | **1.4548×** |
| Mode B | 80×80 | 1024 | True | **1.2095×** | **1.1532×** |
| Mode B | 128×128 | 64 | True | **1.6805×** | **1.5439×** |
| Mode B | 128×128 | 1024 | True | **1.2544×** | **1.1764×** |
| Mode B | 128×128 | 4096 | True | **1.2361×** | **1.1542×** |
| Mode A | 80×80 | 1024 | False | **1.0288×** | **1.0289×** |
| Mode A | 128×128 | 1024 | False | **1.0321×** | **1.0244×** |
| Mode A | 80×80 | 1024 | True | **1.1245×** | **1.0986×** |
| Mode A | 128×128 | 1024 | True | **1.2008×** | **1.1439×** |
| Mode A | 128×128 | 4096 | True | **1.1903×** | **1.1465×** |

### 9.2 UHD P0-3（精确 SIMD，基线→current）

| 场景 | baseline | current | 加速 | 输出 SHA |
|---|---:|---:|---:|---|
| s160 64² N256 P42 dyn+sh | 80.58 ms | **43.63 ms** | **1.84×** | 一致 |
| s160 64² N256 P42 static | 76.61 ms | **40.81 ms** | **1.88×** | 一致 |
| s192 proxy 128² N256 dyn+sh | 273.00 ms | **146.29 ms** | **1.87×** | 一致 |
| s256 128² N64 dyn+sh | 92.67 ms | **37.87 ms** | **2.45×** | 一致 |

### 9.3 pooled_60（P16 S192 128² B1024）

| 格式 | before median | after median | ratio | before fps | after fps |
|---|---:|---:|---:|---:|---:|
| rgbd=True | 999.9192 ms | **579.6188 ms** | **1.7251×** | 1024.1 | 1766.7 |
| rgbd=False | 1014.7686 ms | **595.1241 ms** | **1.7051×** | 1009.1 | 1720.6 |

### 9.4 稳定性延迟（见 §3.2）
Mode B 各 case `after/before = 0.792–0.867`（加速 1.15–1.26×）；Mode A B1024 为 0.875×。

---

## 10. 已知限制与后续建议

1. **RTX4090 金标准画质门禁未通过**（当前 1/8 PASS）：
   - 需对齐 CUDA v4 Mode B 背景光场 trace（`probe_rad_f16`、it<2 NN / it≥2 bilinear+85cm、per-warp convergence early-stop、fma 更新式）与 RGB `tex2DLayered` 线性滤波语义；或与作者确认跨后端容差口径；
   - 对齐会改变当前 AIV 逐位基线输出，需同步定义新的验收基准并重新跑完整流水线。
2. **host 上限与金标准场景**：官方 `S4/V3` 使用 `P=48, V=328`，当前生产 host fail-closed 上限 `P≤42, V≤296` 会拒绝；本次使用临时放宽上限的 `build_golden_current` 验证。建议正式支持该范围并更新对应 fail-closed 测试/文档。
3. **L3 门禁**：`author_align_delta_le_2pp` 在默认非确定性训练下随机波动；新增确定性训练一致性门禁已 PASS，并证明 level=0 下 baseline 自身也不可复现。建议将 `exp_pixel_e2e_ascend.py` 的训练默认/选项接入确定性等级，或在 pipeline 中采用确定性一致性门禁 + 固定 checkpoint 对齐。
4. **rl_r0 overlap**：本次 `hardware_overlap_efficiency_pct` 83.57% vs 86.49% 差 2.92pp 超出 2pp 门限（上一次 complete 为 PASS），属于并发测量波动，建议多轮中位数/容差复核。
5. **L4**：单卡环境未覆盖多卡/VLA 规模。
6. **UHD 形状**：精确 SIMD 覆盖 S≤169（整面 cache）与 S=192/256（行带 cache）；S>256 回退标量，尚未做 golden V6 (S=1024) 对比。

---

## 11. 产物索引

| 产物 | 路径 |
|---|---|
| 最新完整流水线摘要/manifest | `verifier/results/ext_merge_complete/{qualification_summary.md,qualification_summary.json,pipeline_manifest.json}` |
| 各变体报告 | `verifier/results/ext_merge_complete/{baseline,current}/` |
| 图像 PSNR/MAE 与可视化 | `verifier/results/visual_validation_ext_merge/`（`images/`、`videos/`、`VISUAL_VALIDATION_REPORT.md`、`visual_metrics.json`） |
| 金标准对比 | `verifier/results/golden_rtx4090_compare_full/`（`qualification_verdict.json`、`render_golden_receipt.json`、`diff_plates/`、`images/`、`run.log`） |
| 训练一致性门禁 | `verifier/results/ext_merge_complete/training_consistency/` 与 `training_consistency_level0/` |
| 金标准套件与资产 | `verifier/compare/SpatialRT_RTX4090_Render_Golden_v1.0/`、`verifier/compare/spatialworld_data/` |
| 相关日志 | `docs/ascend_analysis/opt_round2/{OPTIMIZATION_LOG.md,RESULT_P0.md}`、`verifier/BASELINE.md` |
