# 05 验证环境与验证方法设计

> 说明：你给的图片路径在本机可访问，但当前模型不支持图片输入，无法读取图片内容。
> 如果图里有特定验收指标/结构要求，请把文字贴出来；下面先基于仓库现有验证资产设计可落地的方案。

## 1. 现状盘点：仓库里已经有什么，缺什么

### 已有资产

| 文件 | 做什么 | 对优化的价值 | 缺口 |
|---|---|---|---|
| `ascend_npu/benchmarks/verify_parity_and_bench_910b.py` | Ascend vs CUDA golden 的 RGB/RGB-D 指标（PSNR/MAE/≤1/255/depth MAE/p99/FP16 位匹配）+ FPS scaling sweep | 指标函数可直接复用 | `data_dir` 写死 `/mnt/qinxukun/spatialrt_ascend910b_port/data`；无阈值/无 pass-fail；无 determinism；无 batch invariance；FPS 单次计时无中位数/IQR |
| `ascend_npu/benchmarks/bench_h2h_strict.py` | 严格 H2H：输入/capsule/golden SHA256 校验、3× bit-identical、golden parity、tier1 kernel-only、tier2 H2D+sync、receipt | **最完善的基线骨架**，应作为回归主脚本 | 依赖三份外部 NPZ（`ue5_mp3d_robolab_workcell_capsule.npz`、`cuda_golden_suite.npz`、`h2h_canonical_inputs.npz`）及其固定 sha；无阈值判定；只测吞吐，不测 RL/e2e 指标 |
| `ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py` | AIV 渲染 ∥ AIC 7B GEMM 双流并发：solo Cube TFLOPS / solo AIV FPS / concurrent；输出带 sha256 的 JSON | **原作者核心 RL 架构假设的直接验证** | 未提交 receipt；需要 torch_npu；需在目标机实测 |
| `benchmarks/exp_pixel_e2e_visual_dr_ablation.py` | 原作者 RL 指标：在线 DAgger 像素到动作（reaching），`success_rate_pct`、`last5_hold`、5 个域（in_domain + 4 个 OOD）、`train_env_steps_per_sec`、`train_wall_s`；4 种 DR regime × 3 seeds | 定义了“RL 指标”的具体口径 | 依赖 CUDA `SplitSpaceSensor` + `VisualDRCfg`；Ascend 没 DR、没高层 fiber API；不能直接跑 |
| `benchmarks/validate_visual_closed_loop.py` | MuJoCo + 简单 image-only 控制器（target_approach / obstacle_stop），success/collision/clearance，paired disagreement | 可改造成 Ascend 闭环冒烟 | 用的是 `BoxRenderer`（Metal）/解析参考；无学习策略 |
| `benchmarks/validate_backend_parity.py` | CUDA vs Metal 的跨后端数值 parity | 写法可参考 | 未覆盖 Ascend |
| `benchmarks/validate_render_quality.py` / `validate_near_clip_motion.py` / `validate_material_shadow.py` / `validate_vertex_colors.py` / `validate_color_contract.py` | 渲染质量/近平面/材质阴影/顶点色/色彩契约 | 用例可移植 | 目前 CUDA/Metal 口径 |
| `tests/`（7 个文件，约 1.5k 行） | 颜色、近平面、Visual DR、Metal、smoke | 可补 Ascend 单测 | **没有 Ascend 测试** |
| `ascend_npu/results/*.json` | 现有 receipt | 基线参考 | 属于自报数据，且无法从仓库内复现（缺数据文件） |

### 关键缺口

1. **输入 fixture / CUDA golden 不可复现**：仓库只有读取外部数据，没有生成脚本；`bench_h2h_strict.py` 还固定了三个文件的 SHA256。
2. **精度没有 PASS/FAIL 门禁**：只有指标打印，没有阈值与回归比较。
3. **Ascend 侧无 RL/e2e 验证**：缺 Visual DR、缺高层 sensor 的 reset/clean output、缺 adapter；作者 RL 指标不能直接跑。
4. **性能测量不够严谨**：现有脚本大多单次计时，无 warmup/median/IQR、无频点/温度记录、无 per-phase 剖析。
5. **AIV∥AIC 双流没有实测数据**。
6. **A3 / 多核适配、batch invariance、ascend 单元测试缺失**。

---

## 2. 验证体系：四层结构

```text
L0 环境与构建冻结
   CANN/驱动/SOC/二进制 sha256/git commit/频点温度/内存 → 写入 baseline receipt
        │
L1 精度验证（每次优化必过）
   Golden parity + 解析真值 + determinism + batch/order invariance + 边界用例
        │
L2 性能验证（每次优化必测）
   Tier1 kernel-only / Tier2 H2D+sync / Tier3 Python sensor
   warmup + 中位数/IQR + scaling + per-phase profile + AIV 利用率
        │
L3 RL / 端到端指标（优化不破坏学习/训练）
   R0 AIV∥AIC 并发保留率
   R1 无 DR 的闭环 reaching（简化版原作者指标）
   R2 补最小 DR 后的 DR/OOD ablation
   R3 真实下游任务（MuJoCo / OpenFlyV2 / 真实 VLA）
```

原则：

- **先冻结 baseline，再改代码**；所有数字与 hash 落盘为 receipt；
- 每个候选优化都跑 L1 + L2 + 当前可用的 L3 门禁，过不了就回滚；
- 精度门与性能门分开：性能提升不能以精度越界为代价；若确需改变数值（如 RGB→RGBA8 打包、FP16 深度缓存），单独评估精度影响并签字；
- 计时运行中必须同时校验输出 hash/抽样 parity，避免“空跑”作弊。

---

## 3. L0：验证环境构建

### 3.1 硬件与软件基线

```bash
# 目标机（910B2 / 910C）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info                    # 记录 SOC、核数、显存、频率、温度
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"
git rev-parse HEAD
ls -l ascend_npu/build/libspatialrt_ascend910b.so
sha256sum ascend_npu/build/libspatialrt_ascend910b.so
```

需要写入 receipt 的字段：

- `git_commit`、`kernel_version`、`operator_binary_sha256`
- `soc_name`、可用 AIV/AIC 核数、HBM 容量、driver / CANN / torch / torch_npu 版本
- `input_sha256`（fixture、capsule、golden、canonical）
- 频率/温度/功耗（若 `npu-smi` 可读），用于解释性能波动

### 3.2 构建与冒烟

```bash
cd ascend_npu
bash build.sh                      # 默认 SOC_VERSION=Ascend910B2；A3 需改 SOC_VERSION
export LD_LIBRARY_PATH="$(pwd)/build:$(pwd)/build/lib:${LD_LIBRARY_PATH:-}"
python -c "from ascend_npu.spatialrt_ascend import AscendRuntime; r=AscendRuntime(); print(r.soc_name, r.mem_info())"
```

冒烟用例（不依赖外部数据）：

- 单相机静态 Mode B，128×128，1 帧；
- 单相机 + 12 连杆机器人 Mode B；
- Mode A G-Buffer；
- 重复 10 次，检查无内存增长（`rt.mem_info()`）；
- 检查输出 shape/dtype/有限值/depth 范围。

### 3.3 可复现 fixture 与 golden

当前 `verify_parity_and_bench_910b.py` 的 `data_dir` 是 `/mnt/qinxukun/...`，不在仓库内。
建议建立 `ascend_npu/validation/fixtures/`：

1. **`make_fixture.py`（纯 numpy，无需 NPU/CUDA）**
   - 生成确定性 synthetic capsule：`P=16` 或 `42`，`S=128`，`probes_pos_cm/rgb_u8/rad_cm`；
   - 生成 12-link 机器人（96 verts/144 tris，或 294 verts/524 tris 以测上限）；
   - 生成多组位姿 `poses [N_worlds,L,7]`、相机 `cam_deg [N,6]`；
   - 生成 Mode A 背景 `bg_rgb_u8 / bg_depth_cm / bg_indices`（80/128/256 分辨率）；
   - 保存 `fixture.npz` + 字段说明 + SHA256 manifest；
   - 同时生成 `h2h_canonical_inputs.npz` 结构（`ring_poses_16`、`ring_cams_16`、`bg_rgb_*`、`bg_dep_*`）。
2. **`gen_golden_cuda.py`（在 CUDA 机器上运行一次）**
   - 用同一 fixture 调 CUDA `SplitSpaceSensor` 或 C-ABI；
   - 输出每个 case 的 FP16 RGB-D / u8 RGB 参考张量到 `golden/*.npy` 或 `*.npz`；
   - 记录 CUDA 版本、GPU、commit、输入 hash、输出 hash。
   - 注：仓库里没有 `run_cuda_golden.py`，需要自己补这一个脚本。
3. **可选真实场景**：如果能拿到作者数据目录，把 `ue5_mp3d_robolab_workcell_capsule.npz` 和
   `cuda_golden_suite.npz` 放进 `validation/data/`，直接复用现有 `bench_h2h_strict.py`。
4. **解析真值用例**（不依赖 CUDA，可进 CI）：
   - 常量探针（所有深度=固定值、RGB=固定值）→ 渲染结果应精确/近精确等于常量；
   - 已知几何体的深度/轮廓解析对比（如一个盒子在固定位姿）；
   - 近平面跨越三角形、cubemap 面缝、`W/H` 非 16 倍数、`W>256` 的 G-Buffer 回退。

---

## 4. L1：精度验证

### 4.1 用例矩阵

| 维度 | 用例 |
|---|---|
| 模式 | Mode B（光场）、Mode A（G-Buffer） |
| 场景 | 静态、+12 连杆机器人、+PBR 机器人+桌面、+接触阴影开/关、oak 程序材质 |
| 分辨率 | 80×80、128×128、256×256、非 16 倍数（如 130×98）、1080p（可选） |
| 探针 | P=1、16、42；S=128、S=256（UHD 路径） |
| 相机 | 单相机、多相机 `cams_per_world=2/4`、N_cams=1/8/64/1024 |
| 边界 | 近平面 `z≈1.2cm`、cubemap 面缝、V=296/T=528 上限、超上限（记录行为） |
| 异步 | `torch_npu` stream 异步 vs 同步，结果一致 |

每个用例输出固定 JSON：
`case`、`psnr_db`、`mae_u8`、`max_abs_err_u8`、`exact_0_ulp_pct`、`within_1_u8_pct`、
`depth_mae_mm`、`depth_p99_err_mm`、`depth_max_err_mm`、`exact_fp16_bit_match_pct`、
`output_sha256`、`input_sha256`、`pass`。

### 4.2 基线指标与建议门限（来自 `h2h_ascend910b2_receipt.json`）

| 用例 | 指标基线 | 建议 PASS 门限（允许轻微回退） |
|---|---|---|
| Mode B + PBR 机器人 + shadow | PSNR 62.957 dB；≤1/255 99.968%；depth MAE 26.25 mm；p99 39.06 mm；FP16 位匹配 91.217% | PSNR ≥ 62.0 dB；≤1/255 ≥ 99.9%；depth MAE ≤ 30 mm；p99 ≤ 45 mm；FP16 ≥ 90% |
| Mode B 静态 | PSNR 67.426 dB；≤1/255 99.991%；depth MAE 30.31 mm；p99 54.69 mm；FP16 89.634% | PSNR ≥ 66.5 dB；≤1/255 ≥ 99.95%；depth MAE ≤ 35 mm；p99 ≤ 60 mm；FP16 ≥ 89% |
| Mode A + 机器人 + shadow | PSNR 32.885 dB；≤1/255 89.069%；depth MAE 0.0003 mm；p99 0.0 mm；FP16 91.067% | PSNR ≥ 32.0 dB；≤1/255 ≥ 88.5%；depth MAE ≤ 0.01 mm；p99 ≤ 0.5 mm；FP16 ≥ 90% |
| Mode A 静态（README 口径） | PSNR 87.55 dB；≤1/255 100% | PSNR ≥ 86 dB；≤1/255 ≥ 99.9%；depth MAE ≤ 0.01 mm |
| 确定性 | 3× 运行 bit-identical（SHA 一致） | 必须 100% 一致 |
| 批不变性 | 同一相机在 N=1/8/64 下同结果 | 位一致；或 ≤1 ULP 且 ≥99.99% |

> 注意：表格中 Mode B 的 depth MAE 是 **26–30 mm 量级**，并非 0（README 的 0.0002 mm 是 Mode A）。
> 门限必须按实际 receipt 定，不能按宣传口径定。
>
> 这些门限是**回归护栏**，不是优化目标。优化目标是 L2 性能；任何精度指标恶化超过门限即 FAIL。

### 4.3 确定性与不变性

- **重复性**：每个 case 连续跑 3 次，输出 SHA256 必须相同（Ascend 同机同输入）。
- **batch 不变性**：把同一相机复制 N 份，分别以 N=1、8、64、1024 运行，比较每个相机输出；
  这能直接抓出 job 划分、batch 分组、排序、缓存复用、tstate 残留等 bug。
- **顺序不变性**：打乱相机顺序，按索引还原后应一致。
- **多流/异步**：`torch_npu` 当前流异步启动 + 同步，和独立流结果一致。
- **内存稳定性**：连续 1000 次 render，`mem_info` 可用内存不下降（阈值待定，如 <64MB 残留）。

---

## 5. L2：性能验证

### 5.1 分层指标

| Tier | 测什么 | 口径 | 用途 |
|---|---|---|---|
| Tier-1 | kernel-only（输出常驻设备，无 H2D/D2H） | FPS、step_ms（wall + event）、输出字节数 | 优化主指标，屏蔽 host 开销 |
| Tier-2 | 每步 H2D（pose+cam）+ render + stream sync | FPS、step_ms、payload MiB | 模拟真实 RL 步 |
| Tier-3 | `SplitSpaceAscendSensor.render`（ctypes + torch_npu 零拷贝） | FPS、wall、端到端 | 真实 Python 使用路径 |

`bench_h2h_strict.py` 已实现 Tier-1/Tier-2，建议在此基础上增强测量统计与门禁。

### 5.2 测量协议

1. **warmup**：至少 1 次完整 launch（编译/首次分配/缓存冷启动不算）。
2. **重复**：每个配置 timed iters ≥ 20 或累计 ≥ 1s；重复 5 轮取 **median / IQR / min / max**。
3. **设备与主机都测**：`torch.npu.Event` 或 ACL event 测设备时间，`perf_counter` 测 wall；
   记录 `wall_vs_event_divergence_pct`（现有 strict 脚本已有）。
4. **频点/温度**：每次前后记录 `npu-smi` 频率/温度；避免热降频误判。
5. **防作弊 guard**：计时循环内不得跳过工作；在计时之外抽检输出 SHA/PSNR（与 L1 golden 对齐）。
6. **scaling sweep**：
   - `N_cams`: 1, 8, 64, 256, 1024, 4096, 8192, 32768, 65535
   - 分辨率: 80, 128, 256, 720p, 1080p
   - 场景: static / dynamic robot / PBR+oak / shadow on/off
   - S: 128 / 256 / 1024（UHD）
7. **相对比较**：同机同环境跑优化前后；跨卡（A800/A3）只做参考，不作为回归门禁。

### 5.3 性能 PASS/FAIL 门限

- 每个优化：目标 case 的 median step_ms 必须改善（或持平）且不得回退超过噪声（建议 3%）。
- 全局：不允许任何 case 回退超过 5%（或 2×IQR），除非有单独说明。
- 必须同时满足 L1 精度门。
- 优化记录：receipt 中保存 `before/after` JSON、commit、.so sha、逐项差值。

### 5.4 Per-phase 剖析（优化定位的关键）

仓库没有分阶段 profiling，建议做两件事：

1. **msprof / CANN profiler**：采集 kernel 级 pipe 利用率（PIPE_V / MTE2 / MTE3 / scalar）、
   每核时长、HBM/L2 带宽、cache 命中。
2. **代码内打点**（profile build，不进入发布二进制）：
   - 在 `k_ascend_render_lightfield` 的 prologue、batch 组装、preseed、stage0/1/2、
     阴影、动态预处理、光栅、oak、输出写回等位置用 `GetSystemCycle()` 或等价周期计数，
     按 core 累加到 GM 的 profile buffer，host 侧读回汇总。
   - 输出：各阶段 cycle 占比、每 tile 平均 cycle、每探针平均迭代数、early-exit 命中率、
     cubemap 面 DMA miss 数/字节、`V_S`/`PipeBarrier` 次数。
3. 这些数据直接对应 `04_optimization_opportunities.md` 的优先级验证：
   - 若 PIPE_V/同步占大头 → 先做 Compare 屏障、`V_S` 外提、RGBA8；
   - 若 MTE 等待明显 → tstate 双缓冲、子矩形 DMA；
   - 若标量占比高 → oak/UHD/短表扫描向量化。

---

## 6. L3：RL / 端到端指标验证（原作者口径）

原作者所测的“RL 指标”在仓库里主要有三类：

1. **AIV 渲染 ∥ AIC 模型训练并发保留率**（`bench_aiv_aic_concurrent_verify.py`）：
   - Solo AIC Cube TFLOPS（7B 规模 `[4096,4096]×[4096,11008]` BF16）
   - Solo AIV 渲染 FPS
   - 双流并发 wall time、`hardware_overlap_efficiency_pct`
2. **像素到动作闭环学习（DAgger reaching）**（`exp_pixel_e2e_visual_dr_ablation.py`）：
   - 正确率：`success_rate_pct`、`final_step_success_pct`、`last5_hold_success_pct`
   - 域：`in_domain` + `ood_appearance` / `ood_camera_geom` / `ood_sensor_rgbd` / `ood_full_sim2real`
   - 训练效率：`train_env_steps_per_sec`、`train_wall_s`
   - 4 种 DR regime × 3 seeds（no_dr / photo_2d_only / geom_mat_3d_only / full_spatialrt_dr）
3. **视觉闭环控制**（`validate_visual_closed_loop.py`）：
   - `target_approach` / `obstacle_stop` 的 success、collision、clearance、
     paired success disagreement、max clearance delta。

### Ascend 当前能跑什么、不能跑什么

| 指标 | Ascend 现状 | 方案 |
|---|---|---|
| AIV∥AIC 并发 | **可跑**（脚本已有，需 torch_npu） | 先在目标机跑并固化 receipt |
| 像素到动作 reaching（无 DR） | 可行，需薄封装 | 参考 `exp_pixel_e2e` 的 `TabletopReachingEnv`，把 `SplitSpaceSensor` 换成 Ascend 版，去掉 `VisualDRCfg`；策略在 torch_npu 上跑（或 CPU） |
| 完整 DR/OOD ablation | **不可直接跑** | Ascend 无 Visual DR；需要先移植最小 DR（光度/深度后处理）或在 torch 侧做等效 DR |
| Isaac Lab / RoboLab / OpenFlyV2 真实任务 | **不可直接跑** | 依赖 CUDA/PhysX 或未接 Ascend；需单独适配 |
| 多卡 HCCL / 分布式 RL | 未做 | 后续 |

### 分阶段推进

- **R0（立即可做）**：跑 `bench_aiv_aic_concurrent_verify.py`，记录：
  - solo/concurrent TFLOPS、solo/concurrent FPS、`hardware_overlap_efficiency_pct`；
  - 门限（建议）：concurrent AIC TFLOPS / solo ≥ 90%，concurrent AIV FPS / solo ≥ 90%，
    overlap efficiency ≥ 85%（先以实测基线为准）。
- **R1（1 周内可做）**：Ascend 无 DR 的可控闭环 reaching：
  - 薄封装 `AscendSplitSpaceEnv`：暴露 `reset(env_ids)`、`render_from_isaac_states` 等价接口、
    `[N,H,W,4]` 输出（目前 `SplitSpaceAscendSensor.render` 固定调 Mode B，Mode A 走 C-ABI）；
  - 策略：小型 CNN+MLP（与 `exp_pixel_e2e` 同构），在 torch_npu 上训练/推理；
  - 指标：`success_rate_pct`、`env_steps_per_sec`、`train_wall_s`，固定 3 seeds；
  - 与 CUDA/CPU 参考在同一输入下对齐（至少同初始化、同 expert 规则）。
- **R2（中期）**：补最小 Visual DR（可先在 NPU 上做后处理：曝光/噪声/深度退化），
  再跑 DR/OOD ablation，对标原作者的 2.6%→88.3% 趋势；或至少跑 `no_dr` vs `photo` 两档。
- **R3（完整）**：接 MuJoCo（CPU 物理）+ Ascend 渲染 + 学习策略的闭环，
  或接真实下游 VLA 训练任务，记录任务 reward / success / 样本效率。

### L3 回归门限（优化验收）

- **并发指标**：concurrent/solo 比例不得比 baseline 下降超过 2 个百分点；overlap efficiency 不得下降。
- **闭环 reaching**：固定 3 seeds、固定策略初始化/超参；
  `success_rate_pct` 相对 baseline 无显著下降（建议 |Δ| ≤ 2% 绝对，或差异在 2σ 内）；
  `env_steps_per_sec` 不回退；OOD 各 suite 不得显著变差。
- **MuJoCo 闭环**：paired success disagreement = 0；collision 不增加；clearance 差异在容差内。
- 若只做渲染优化且数值精度变化在 L1 门限内，RL 指标应只受渲染速度影响，不应变化；
  一旦 RL 指标异常，优先怀疑 L1 精度/边界回归。

---

## 7. 优化迭代验收流程

```text
Baseline（冻结）
  ├─ L0 环境 receipt
  ├─ L1 parity + determinism + invariance（含 SHA）
  ├─ L2 tier1/tier2/scale + per-phase profile
  └─ L3 R0/R1（当前可跑的）
        │
        ▼
候选优化（一次只改一个主题，可单独 revert）
  1) build（记录 .so sha）
  2) L1 全量（任何 FAIL → 回滚）
  3) L2 全量（median/IQR；对比 baseline；允许噪声阈值）
  4) L3（R0/R1/R2；固定种子/策略）
  5) 产出 before/after diff 报告 + receipt
  6) 通过 → 合并；失败 → 回滚
```

建议的**最小可用门禁**（先跑起来）：

1. `run_smoke`（不依赖数据）：3 个 kernel 模式 + 内存泄漏检查。
2. `run_parity`：synthetic fixture + CUDA golden，覆盖 Mode A/B、static/dynamic、shadow、S=256、边界；
   含 3× determinism 与 batch invariance。
3. `run_perf`：tier1/tier2 的 80/128/256 + N_cams scaling，warmup + 5 轮 median/IQR。
4. `run_r0`：AIV∥AIC 并发。
5. （后续）`run_r1`：无 DR reaching；`run_r2`：DR ablation。

---

## 8. 建议新增的脚手架

```text
ascend_npu/validation/
  README.md                 # 运行顺序、硬件要求、receipt 说明
  fixtures/
    make_fixture.py         # 纯 numpy 生成确定性 capsule/mesh/poses/bg
    manifest.json           # 字段与 SHA256
  golden/                   # 由 CUDA 机生成的参考输出（不入 git 或放 LFS）
  gen_golden_cuda.py        # 在 CUDA 机跑一次，生成 golden + hash
  thresholds.json           # 上表的 L1/L2/L3 门限
  run_smoke.py              # 冒烟 + 内存稳定性
  run_parity.py             # 复用 verify_parity 的指标函数；含 determinism/invariance
  run_perf.py               # 基于 bench_h2h_strict / scaling sweep；median/IQR
  run_profile.py            # msprof / cycle 打点解析
  run_rl_r0.py              # 封装 / 复用 bench_aiv_aic_concurrent_verify.py
  run_rl_r1.py              # Ascend 无 DR 的闭环 reaching（后续）
  run_all.sh                # 串起 L0→L3，输出带 sha 的汇总 receipt
  results/                  # 每次运行的结果
```

可直接复用的部分：

- 指标计算：`verify_parity_and_bench_910b.py:24-62`（`compute_rgb_metrics` / `compute_rgbd_f16_metrics`）
- 严格测量/收据：`bench_h2h_strict.py`（`AscendBackend`/`CudaBackend`、tier1/tier2、3× determinism、
  input hashes、receipt 格式）
- 并发测试：`bench_aiv_aic_concurrent_verify.py`（只需在目标机跑并保存 JSON）
- 闭环 reaching 的建模方式：`benchmarks/exp_pixel_e2e_visual_dr_ablation.py`
  （去掉 `VisualDRCfg`、替换 sensor 即可复用 env/策略/eval 逻辑）
- MuJoCo 闭环：`benchmarks/validate_visual_closed_loop.py`（替换渲染源为 Ascend，保留参考对比）

### 建议命令（目标机）

```bash
# 0) 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd ascend_npu && bash build.sh
export LD_LIBRARY_PATH="$(pwd)/build:$(pwd)/build/lib:${LD_LIBRARY_PATH:-}"

# 1) 现有脚本先跑通（如果手上有作者的数据目录）
python ascend_npu/benchmarks/verify_parity_and_bench_910b.py
python ascend_npu/benchmarks/bench_h2h_strict.py \
  --backend ascend --lib ascend_npu/build/libspatialrt_ascend910b.so \
  --data-dir <data_dir> --out-json ascend_npu/results/baseline_ascend_h2h.json

# 2) AIV || AIC 并发（RL 架构假设）
python ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py \
  --num-envs 4096 --res 128 --out ascend_npu/results/baseline_aiv_aic.json

# 3) 后续 scaffold 跑通后：
# python ascend_npu/validation/run_parity.py --data-dir ... --out ...
# python ascend_npu/validation/run_perf.py   --data-dir ... --out ...
```

---

## 9. 关键风险与注意事项

1. **Golden 来源**：现有 receipt 依赖外部的 `cuda_golden_suite.npz`，仓库内不可复现；
   必须补 `make_fixture.py` + `gen_golden_cuda.py`，把 golden、输入 manifest、CUDA 环境一起固化。
2. **精度口径别用宣传数字**：Mode B 的 depth MAE 是 26–30 mm 量级（receipt），
   Mode A + 机器人 PSNR 是 32.9 dB（receipt），不要拿 87.55 dB（Mode A 静态）当通用门限。
3. **优化会改变浮点顺序**：屏障/向量化/RGBA8 可能会改变末位；门限要按“精度不显著恶化”而不是
   “逐位不变”；但同一版本内部仍需 3× bit-identical。
4. **DR 缺失**：原作者 RL 结论的很大一部分来自 Visual DR（2.6%→88.3%）；
   Ascend 上目前只能先做 no-DR 的 RL 回归，DR/OOD 要等 DR 移植。
5. **适配层缺失**：`SplitSpaceAscendSensor` 只有 Mode B、没有 `reset/clean_*`、未接
   `DynamicMeshRegistry`/adapter；做 R1 前需补薄封装。
6. **A3 未验证**：所有基线都来自 910B2；A3 需重新跑 L0/L1/L2，并先修 `48核` 硬编码与 workspace。
7. **测量污染**：编译、首次分配、D2H、Python 开销、频点/温度都会影响结果；务必按 tier 分开、
   记录环境、做 warmup 与多轮统计。
8. **可视化/回归产物**：建议把 parity plate（RGB / 10× diff / depth colormap）与 per-phase profile
   一起存档，便于人工判断是否出现局部回归。
