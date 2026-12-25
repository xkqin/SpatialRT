# 08 综合验证方法（改前 vs 改后 + 作者验收述求）

> 适用对象：`ascend_npu/` 昇腾后端优化/修复的验收。
> 依据：作者文档 `docs/ascend_analysis/spatialrt_backend_qualification_guide.md`（下称《验收指南》）、
> 已冻结的 `verifier/baseline/`、`verifier/` 现有套件、`verifier/author_align/`。
> 执行环境：10.140.158.149 的 `/deeplink/songyzhang/spatialrt`（与 POD 共享 PVC），
> 实际运行/编译/验证在 POD `10.119.9.18`（`syz-spatialrt-test1-worker-0`，2×Ascend910B2，CANN 9.3.0，
> Python 3.12.13 + torch 2.10.0+cpu + torch_npu 2.10.0.post7）。

## 0. 已达成的一致原则

1. **只做改前 vs 改后对比，不做 CUDA 对标**：不要求 `run_parity.py --golden`、不要求 "
   real UE5 胶囊 vs CUDA main 的 PSNR/Depth 数值"。作者《验收指南》中所有"对标 CUDA"的条款，
   替换为**独立解析真值 + 改前/改后同机同输入成对比较 + 输出视觉核验**。
2. **验证的"level"不降级**：保留作者 L1–L4 的等级划分与"每级的硬门槛"；凡是本机能够完成的
   功能契约、统计口径、稳定性、内存平坦、吞吐协议、因果消融，一律按作者原口径执行（阈值不放水）。
   只在**客观不可行**的条目上明确标注 `BLOCKED / N/A` 并给出替代证据，不用软指标凑数。
3. **改前/改后必须在同一台 POD、同一 CANN/driver、同一构建类型下重测**：
   2026-12-16 在 A3 / CANN 9.2.1 上的历史回执只作参考，**不作为本次门禁数据**。
4. **改前基线冻结**：`verifier/baseline/csrc_baseline/` + `verifier/baseline/spatialrt_ascend_baseline.py`
   （对应上游 commit `92a6d7a` 的未优化快照）；
   **改后**为当前工作树 `ascend_npu/csrc/` + `ascend_npu/spatialrt_ascend.py`（当前与 `verifier/opt_final_src/` 一致）。
   后续每轮优化都重新冻结"上一轮已验收版本"，做相邻版本成对比较。
5. **所有回执绑定身份**：git HEAD、工作树 diff 快照、3 个 `.so` 的 SHA256、fixture 输入 SHA256、
   POD/设备/CANN/driver/torch 版本、编译参数（Release）、执行命令、时间戳、温度/频点前后值。

### 本机客观限制（需在交付中声明）

| 作者条款 | 本机是否可行 | 处理方式 |
|---|---|---|
| 与 CUDA main 逐像素 PSNR/Depth 对标 | ✗（无 CUDA，且已约定不做） | 用独立解析真值 + 改前/改后成对等价性 + 可视化核验替代 |
| CUDA 训好的官方权重零样本闭环 | ✗（无 CUDA + Ascend 无高层 VLA 适配，ISSUE-005） | 用改前/改后**成对冻结 checkpoint 闭环评测**替代（ΔSR ≤ ±2 pp） |
| 8–16 卡弱扩展 ≥90%、1.1B VLA 在线训练（L4） | ✗（本 POD 仅 2 卡，无 HCCL/多卡适配） | 标注 `BLOCKED (L4)`，不宣称 L4；只记录 2 卡可见性与单卡结论 |
| 真实 UE5 场景胶囊 / OpenFlyV2 / 官方权重 | 需外网：huggingface.co 被 reset，**hf-mirror.com 可通**（hf CLI 2.5.0 已装） | 先尝试 `HF_ENDPOINT=https://hf-mirror.com` 拉最小必测资产；若受限/耗时过大则记录 `BLOCKED`，用**同规格合成 fixture**（S=128/256、320×240、N≥8192）做等价压力验证，并明示不是真实场景验收 |
| Visual DR（RL OOD 消融） | 部分可行（`verifier/author_align/dr_post.py` + Ascend kernel DR ABI 已移植） | 继续使用 author_align 的 4 regime 协议，不要求对齐作者绝对数值 |

---

## 1. 冻结与构建（L0）

### 1.1 环境与构建产物

在 POD 上执行（每次验证会话固定）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
# 构建改前 baseline 与改后 current 到各自独立目录（禁止互相覆盖）
bash verifier/build_variant.sh baseline     # -> verifier/build_baseline/
bash verifier/build_variant.sh current      # -> verifier/build_current/
# 记录：SOC_VERSION=Ascend910B2, CMAKE_BUILD_TYPE=Release, -O3 -DNDEBUG
```

需要新增 `verifier/build_variant.sh`：把对应 csrc/py 复制到隔离临时目录，以
`SOC_VERSION=Ascend910B2`、Release 构建，并把 `libspatialrt_ascend910b.so` 及
`lib/libspatialrt_ascend910b_{lf,gb}.so` 拷贝到 `verifier/build_<variant>/`；同时输出
`build_<variant>/build_receipt.json`（git HEAD、源文件 SHA256、3 个 `.so` SHA256、编译日志尾、CANN 版本）。

### 1.2 L0 门禁（必须全部有回执）

| 项 | 做法 | 通过标准 |
|---|---|---|
| 环境回执 | 扩展 `verifier/run_env_check.py`：增加 `git rev-parse HEAD`、`git diff --stat`、`-O3 -DNDEBUG` 检查、`npu-smi info -t usages/temp/freq` 前后快照（需 source 后执行）、`torch_npu`/CANN/driver 版本、`kernel_version`、`soc_name`、HBM 总量 | 字段齐全；POD 上 `soc_name` 为 `Ascend910B2` |
| 输入冻结 | fixture 全部由代码确定性生成（seed 固定），记录每个 fixture 的 `input_sha256` 到每个回执 | 改前/改后输入 SHA 完全一致 |
| 目录隔离 | `git diff --stat HEAD -- . ':!ascend_npu'`（后端改动范围检查） | 后端改动只落在 `ascend_npu/`；`docs/`、`verifier/` 为验证资产，不算侵入 |
| 根仓库 CPU 单测 | `python3 -m unittest discover -s tests -v`（无 CUDA 时跳过 CUDA 用例，需在日志中标注 skip 原因） | 无失败；改前/改后 skip 集合一致 |
| 编译产物 | 两个 variant 的 build_receipt | 生成成功；3 个 `.so` SHA 记录完整；重复构建源码哈希一致 |

---

## 2. 改前/改后的比较总规则

设 `B` = 改前（baseline variant）、`A` = 改后（current variant），同机、同 fixture、同命令成对运行：

1. **默认数值规则：位级一致（bit-identical）**。
   对确定性用例（smoke 5 个输出、parity 4 个输出、perf 全量输出、generalization stress 的非缺陷用例），
   要求 `sha256(A) == sha256(B)`。当前已验收的 opt3/opt5/opt6 全是位级一致，继续沿用。
2. **仅当改后明确声明"有意改变数值"**（在改动说明中签字）时，才允许用容忍度替代位级一致：
   - Mode B（光场）：PSNR ≥ 62 dB，≤1/255 像素 ≥ 99.9%，Depth MAE ≤ 30 mm，Depth p99 ≤ 45 mm，FP16 位匹配 ≥ 90%；
   - Mode A 静态：PSNR ≥ 80 dB，Depth MAE ≤ 0.01 mm；
   - Mode A + 动态机器人：PSNR ≥ 32 dB，≤1/255 ≥ 88.5%，Depth MAE ≤ 0.01 mm；
   - 未声明数值改变的 case 一律不允许退化。
3. **已知基线缺陷例外**：改前 baseline 带有 ISSUE-001（非 4 对齐宽度的多核标量写回损坏）。
   受影响用例（如 `130×98`、`33×47`、`98×130` 多 cam）**不要求 A 与 B 位一致**；
   B 记录为 `KNOWN_BASELINE_DEFECT`，A 必须通过独立解析真值/背景拷贝检查。
4. **确定性与不变性仍必须满足（A 侧）**：同版本 3× 运行 SHA 相同；batch 不变性（N=1/8/64，及 1024）
   位一致或 max diff ≤1e-3；单相机 vs 批内某行位一致；相机顺序打乱还原后一致；异步流与同步路径一致。

---

## 3. L1 · 功能/精度（作者"7 项基础契约" + 解析真值 + 泛化 + 可视化）

### 3.1 作者 7 项基础契约（全部新增/加严为硬门禁）

| # | 契约 | 测试方法（新增/扩展现有脚本） | 通过标准 |
|---|---|---|---|
| ① | 批次矩阵 | `run_batch_matrix.py`：B ∈ {1, 32, 256, 1024}（另加 8192）；连续复用同一 output/workspace，记录指针地址 | 全部有限；复用指针地址不变；输出 shape/dtype 正确 |
| ② | 整批与分块严格一致 | B=1024 一次调用 vs concat(4×B=256) 四次调用，Mode B 与 Mode A 均测 | **位级相等**（SHA256 相同/逐字节相等） |
| ③ | 越界 fail-closed | 构造超限输入：`P=43`、`V=296+1/1024+1`、`T=528+1/1024+1`、`N=0`、`W/H=0`，以及声明的 `B_max+1`；先用哨兵 pattern 填满 output/workspace 缓冲区；检查返回码、设备分配量、哨兵是否被改写。**必须在设备 guard/流查询/指针提取/kernel launch 之前拦截** | 返回非 0（或抛异常）；**零显存分配、哨兵未被改写、无 device 错误残留**。⚠ 当前代码对 P/V/T 上限是静默截断，这是本轮验证需要先补的 host 侧 guard（ISSUE-005） |
| ④ | 多世界/多相机隔离 | 两个 world/camera，改 world 0 的连杆 pose，world 1 输出与改前基准比较 | world 1 输出**位级不变**（Mode B/A） |
| ⑤ | 异步流顺序与生命周期 | 用 `torch_npu` 当前流：生产者写 pose → 当前流渲染 → 消费者读输出；对照全局同步路径；并静态检查调用路径无 `aclrtSynchronize*`/主机拷贝（C-ABI 计时路径） | 异步输出与同步输出位一致；无全局同步、无隐式 H2D/D2H |
| ⑥ | 双三角形共享斜边无裂缝 | `run_edge_crack.py`：构造共享斜边的两个三角面（正方形沿对角线分两个三角），多组旋转/子像素平移、128×128 与 160×120；统计对角线像素出现背景透缝的数量，输出 4× 最近邻放大图 | 裂缝像素 = **0**（Mode A/B 均测） |
| ⑦ | 独立解析真值 | `run_analytic.py`（扩展现有 constant probe）：恒定半径球面探针 + 非单位旋转相机（pitch/yaw/roll 随机 5 seeds，含 pitch=±90°），FOV 55/78/95，非方形分辨率 | RGB 绝对误差 **≤ 1e-3**；深度误差 **≤ 2 mm**（当前 `run_parity` 阈值 0.02/0.03 太松，需加严；新增 `thresholds.json` 严格项） |

### 3.2 已有 smoke/parity/generalization 的增强

- `run_smoke.py`（保持 7 项）：内存稳定性从 50 次/32 MB 放宽门限升级为另设严格协议（见 §4.2）；
  `mode_a_odd_resolution_copy` 增加多相机 `N_cams≥2`（原单 cam 靠运气通过）。
- `run_parity.py`：golden 检查**按约定禁用**（不调用 `--golden`，回执标 `skipped_by_agreement`）；
  增加 **相机顺序置换不变性**、**异步流一致性**。
- 新分辨率/边界矩阵（`run_generalization.py` 扩展或独立脚本）：
  - 分辨率：80×80、128×128、**160×120（非方形）**、320×240、256×256、130×98、33×47、**≥1080p 可选**；
  - 探针：P=1/16/42；**S=128、S=192（代理负载）、S=256（UHD 路径）**；
  - 几何：box(96v/144t)、dense(276v/504t)、**oak 材质顶点**（`v_col.a < -1.5`）、
    **近平面跨越**（z≈1.2 cm，三角跨 near plane）、cubemap 面缝/多面（P=42）、极端姿态 pitch=±90°（万向节/四元数无死锁）；
  - 相机：单 cam、多 cam、`cams_per_world>1`、N=1/8/64/1024/8192；
  - 超限场景：记录行为；若未 fail-closed 则按 §3.1-③ 判 FAIL。
- 每个用例回执字段：`psnr_db / mae_u8 / max_abs_err_u8 / exact_0_ulp_pct / within_1_u8_pct /
  depth_mae_mm / depth_p99_err_mm / depth_max_err_mm / exact_fp16_bit_match_pct /
  output_sha256 / input_sha256 / pass`，并同时写入改前与改后。

### 3.3 可视化预览与统计快照（作者硬门槛）

新增 `verifier/run_preview.py`，对真实/合成静态 + 动态场景各输出：
- `preview_rgb.png`、`preview_depth.png`、4× 最近邻放大图 `preview_*_4x.png`；
- `preview_stats.json`：`rgb_min/mean/max`，米制 `depth_min/mean/max`，`finite` 标记；
- 改前/改后各一份，并生成差值可视化；人工核对：无撕裂、无半透明重影、无黑块、无深度条纹。

---

## 4. L2 · 性能与稳定性（作者吞吐/稳定性协议）

### 4.1 吞吐协议（作者 3.1 原口径）

新增 `verifier/run_pooled_bench.py`（作者要求的 pooled_60）：
- 构建：Release 非插桩（见 §1.1）；单流设备常驻 FP16 RGB-D `[N,H,W,4]`；
- 标准代理负载：**12 连杆（96v/144t）、P=16、S=192、128×128、B=1024**；
  同时测 `rgbd=True`（8B/像素）与 `rgbd=False`（RGB 8-bit 3B/像素，若 ABI 暂未暴露则记 `BLOCKED`）；
- 采样：**3 个独立新进程**，每进程 **5 次 warmup + 20 次设备 Event 计时**，汇总 `pooled_60`；
- 输出：每进程 `median_ms / fps_median`；池化 60 样本 `median_ms / fps_median / min_ms / max_ms`；
- 计时外抽检输出 SHA256，防空跑；记录测试前后 `npu-smi` 温度/频点/功耗；
- 改前(B)/改后(A) 按 B→A→B 交替顺序各跑一轮，若温度/频点漂移超限或 B 两轮中位数差 >3%，重测。

真实场景/大规格负载（作者 3.1-2，视资产可得性）：
- 室内（若 `ue5_mansion_robolab_workcell_capsule.npz` 可拉）：+12 连杆，128×128（N=1024/8192）、320×240（N=4096）；
- 室外 S=256：256×256，N=1 与 N=1024–2048；
- 不可得时：用同规格合成 fixture（S=256 / 320×240 / N=8192）做等价验证，回执明确标注非真实场景。

现有 `run_perf.py`（canonical fixture，16 个 Tier-1 + 2 个 Tier-3 Python sensor）**保留为回归主表**，
补充：
- `--fixture canonical` 与 `--fixture light` 都做改前/改后；
- 增加 `S=256`/`320×240`/`160×120`/`N=8192`（动态）等大规格行（可用 `--full` 扩展）；
- 每行同时记录 `output_sha256`，改前/改后须位一致（除非声明数值变更）。

**性能门禁**（同机成对）：
- 每个 case `fps_after / fps_before ≥ 1/1.03`（回退不得超过 3%；若波动 > 2×IQR 则复测判定）；
- 主要目标 case 必须有改进；
- 作者绝对底线参考：无 TMU 向量 NPU 在 128²/12 连杆下 ≥ **10K FPS**（仅作健康度检查，不作改前/改后门禁），
  `1.10B+ VLA` 训练时渲染+I/O ≤5% 仅能在有该训练负载时测（本机 `BLOCKED`）。

### 4.2 长时程稳定性、尾延迟、显存平坦（作者 3.2 原口径，新增 `run_stability.py`）

每项 `iters=100`，生产路径连续运行：

| 用例 | 记录指标 | 通过标准 |
|---|---|---|
| B=256 / 128×128 | median/p5/p95/min/max ms、fps_median、memory_allocated_start/end、out_finite | **memory_flat = true（严格 0 字节泄漏）**；**out_finite = true**；`(p95-p5)/median ≤ 10%` |
| B=1024 / 128×128 | 同上 | 同上 |
| B=1024 / **160×120 非方形** | 同上 + 主点中心/W/H 射线解析检查 | 同上；无拉伸/错位（解析探针误差同 §3.1-⑦） |
| B≥8192（或 320×240） | 同上 + 峰值显存 | 支持分块/并发不 OOM；显存平坦；100 轮有限 |
| 内存长稳 | `run_smoke` 的 50 次缓存渲染 + 本项 100 次 | 改后不劣于改前；严格项以 `memory_allocated_start==end` 为准 |

改前/改后同机各跑一遍；改后不得出现泄漏或尾延迟退化（p95/median 不劣于改前 + 噪声）。

---

## 5. L3 · RL / 端到端（改前/改后成对，替代 CUDA 零样本）

### 5.1 R0：AIV 渲染 ∥ AIC 7B GEMM 并发（已有 `verifier/run_rl_r0.py`）
- 指标：solo AIC TFLOPS、solo AIV FPS、concurrent wall、overlap efficiency、longer-stream overlap ratio；
- 改前/改后各 3 次运行取中位数；门禁：concurrent/solo 比例与 overlap efficiency 相对改前下降 ≤ 2 pp
  （且 overlap efficiency ≥ 85%）。

### 5.2 R1/R2：作者方法对齐的 Pixel-E2E DAgger（已有 `verifier/author_align/`）
- 协议保持：4 regimes（no_dr / photo_2d_only / geom_mat_3d_only / full_spatialrt_dr）
  × 3 seeds × 900 steps × 256 envs + 5 eval suites；
- **改前/改后成对**（同 seed、同输入、同策略初始化、同超参）：
  - 先验证 rollout 观测一致性：同 seed 下渲染观测输出位一致（或按 §2 容忍度）；
  - `success_rate_pct` 各 regime/suite：`|Δ| ≤ 2 pp`（固定 seed 配对）；train SPS 回退 ≤ 3%；无 NaN/crash；
  - 不要求与作者 88.28% 绝对值对齐（无 CUDA 参考，按约定），但保留作者方向性趋势检查
    （no_dr OOD 低、full_dr 相对 no_dr 显著提升、in_domain ≈ 99%）。
- 已有诊断资产（`DIAGNOSIS.md`）继续作为解释材料，不改判门禁。

### 5.3 视觉因果消融（作者关卡 3，新增 `verifier/author_align/run_ablation.py`）
对固定/训练好的策略 checkpoint 在改后后端上跑：
1. **Blind（RGB / RGB-D 全零）**：成功率必须 **< 2%**（≈0%）；
2. **Shuffled（跨环境错配观测）**：成功率相对正常视觉下降 **≥ 50 pp**（理想为 0%）。
改前/改后均测；若改前无阶段产物，则对改后必须通过。

### 5.4 替代"预训练权重零样本对齐"（作者关卡 1，本机降级版）
- 无 CUDA 参考权重闭环 → 采用**改前/改后成对冻结 checkpoint 评测**：
  用同一份已保存的策略/DAgger checkpoint，在新旧渲染器上做闭环评测，
  门禁 `|SR_after - SR_before| ≤ 2 pp`、action 最大差异在数值误差范围内；
- 若能从 hf-mirror 获取官方 AeroBrain/SpatialRT 权重且项目有对应 Ascend 闭环境（当前 ISSUE-005：
  无 OpenFlyV2/R2R-CE/AeroBrain 适配），则可扩展为真实零样本；否则标注 `BLOCKED（无适配）`。

### 5.5 RL 数值确定性（作者关卡 4）
- 若存在策略梯度/在线 RL 训练（当前 author_align 是 DAgger，不是 PG）：
  实测 rollout 与 learner 复算 `max |logp_new - logp_old| < 0.01 nats`；
- 当前 DAgger 下替代：固定 seed 训练/评测可复现性检查（重复评测动作/成功率一致），
  以及已有的 NPU vs CPU 前向/反向/AdamW 数值核对（`DIAGNOSIS.md` §4）；
- 若后续接入 PPO/GRPO，必须补 `old_logprob` 漂移回执。

### 5.6 L4（明确不声称）
本 POD 仅 2 张 910B2，且无多卡/HCCL 适配与 1.1B VLA 在线训练负载；
8–16 卡弱扩展 ≥90%、SyncBatchNorm+FP32、VLA 在线训练占比等全部标 `BLOCKED (L4)`，不在本次验收声明内。
如后续提供多卡/任务环境再补。

---

## 6. 脚本/代码缺口清单（执行前需补齐）

| 文件 | 状态 | 用途 |
|---|---|---|
| `verifier/build_variant.sh` | **新增** | 隔离构建 baseline/current 两个 variant 并输出 receipt |
| `verifier/run_func_matrix.py`（或扩 `run_smoke.py`） | **新增/扩展** | 作者 7 项契约（批矩阵、整批=分块、越界 fail-closed、多世界隔离、异步流、共享斜边、严格解析真值） |
| `verifier/run_stability.py` | **新增** | 100 轮 p5/p95、memory_flat、out_finite、160×120、N≥8192 |
| `verifier/run_pooled_bench.py` | **新增** | 3 独立进程 × (5 warmup + 20 timed) pooled_60（标准代理 P=16/S=192/128²/B=1024） |
| `verifier/run_preview.py` | **新增** | preview_rgb/depth/4× + stats.json |
| `verifier/author_align/run_ablation.py` | **新增** | Blind / Shuffled 视觉因果消融 |
| `verifier/run_env_check.py` | 扩展 | git HEAD、编译标志、npu-smi 温度/频点、输入 hash |
| `verifier/run_parity.py`、`run_smoke.py`、`run_generalization.py`、`run_perf.py` | 扩展 | 顺序不变性、异步流、多 cam 奇分辨率、S=192/256、160×120、320×240、oak、近平面、pitch±90°、大 N、大规格 perf |
| `ascend_npu/csrc/host_acl_helpers.cpp`（及 wrapper） | 待确认/补 | 越界 fail-closed guard（P>42、V/T 超 cap、非法 N/W/H；在设备分配/发射前拦截） |
| `verifier/run_all.sh` | 扩展 | 串起 L0→L3，分别支持 `--variant baseline|current` 与汇总报告 |
| `verifier/compare_reports.py` | **新增** | 读取 before/after 回执，产生逐项 delta 表与 PASS/FAIL 汇总 JSON/MD |

说明：现有 `verifier/thresholds.json` 的解析阈值（0.02 / 0.03 m）需按作者要求加严到
`rgb_abs_err_max ≤ 1e-3`、`depth_abs_err_m_max ≤ 0.002`；原有宽松项保留作健康检查。

---

## 7. 执行顺序（POD 上）

```
Phase 0  冻结/构建/环境
  - 拉取最小资产尝试：HF_ENDPOINT=https://hf-mirror.com hf download xkqin/SpatialWorld ...
    （失败/过大则记录 BLOCKED，采用合成等价 fixture）
  - build baseline & current；run_env_check ×2；unittest discover -s tests

Phase 1  L1 功能/精度（改前 + 改后成对）
  - run_smoke / run_parity(禁用 golden) / run_generalization / 7 项契约 / 预览图
  - 改前 vs 改后：位一致检查（或数值容忍度）；对照解析真值；记录已知基线缺陷例

Phase 2  L2 性能/稳定性（改前 + 改后成对，交替 B→A→B）
  - run_perf (canonical + full) / run_pooled_bench / run_stability
  - 记录频率温度；汇总吞吐 delta 表；检查无回退 >3%

Phase 3  L3 RL/端到端（改前 + 改后成对）
  - run_rl_r0（3 次中位数）
  - author_align：先 rollout parity，再 4 regimes × 3 seeds × 900 steps
  - 视觉因果消融（Blind / Shuffled）
  - 冻结 checkpoint 的改前/改后闭环成对评测

Phase 4  汇总与验收
  - compare_reports 生成 before/after 汇总 + 判定
  - 打包 verifier/results/qualification_<sku>_<date>/（见 §8）
  - 任何门禁 FAIL：回滚或修复后重跑对应 Phase；不得用“平均没退化”掩盖单项退化
```

---

## 8. 交付回执清单（对齐作者第五章，按本机改造）

在 `verifier/results/qualification_<sku>_<date>/` 下存放：

1. `env.txt` / `env_baseline.json` / `env_current.json`：git HEAD + diff 摘要、芯片 SKU/架构、
   驱动/CANN/编译器/Python/torch/torch_npu 版本、Release 编译参数（`-O3 -DNDEBUG`）、
   3 个 `.so` SHA256、温度/频点、输入 fixture SHA256；
2. `pytest_cpu.log`（根仓库 `unittest` 完整日志，含 skip 说明）；
   `func_matrix_current.json`（7 项契约）、`func_matrix_baseline.json`（缺陷记录）；
3. `smoke_*.json`、`parity_*.json`（golden `skipped_by_agreement`）、`generalization_*.json`、
   `analytic_*.json`、`edge_crack_*`、`preview_*`（png/json）；
4. `bench_b1024_pooled.json`（3 进程 pooled_60，before/after）、
   `stability.json`（B256/B1024/160×120/大 N 100 轮 p5/p95、memory_flat、out_finite）、
   `perf_baseline.json` / `perf_current.json` 与增补大规格表；
5. `rl_r0_before.json` / `rl_r0_after.json`；`author_align_*`（4 regime × 3 seeds 成对结果）、
   `ablation_blind_shuffled.json`、`checkpoint_parity_before_after.json`；
6. `before_after_summary.json` + `before_after_summary.md`：逐项 delta、门禁判定、
   作者条款映射（PASS/FAIL/BLOCKED 原因）、偏差声明（无 CUDA 对标、L4 不可行、资产替代等）。

每个回执文件均包含：`git_commit`、`variant`、`so_sha256`（lf/gb/host）、`soc_name`、`cann_version`、
`timestamp`、`command`、`inputs_sha256`。

---

## 9. 作者条款 → 本方案映射速查

| 作者《验收指南》要求 | 本方案条款 | 改前/改后判定 |
|---|---|---|
| L1 目录隔离零侵入、root unittest、内存/异步流安全、共享边无裂缝、解析真值 | §1.2、§3.1 | 改后全过；改前已知缺陷记录 |
| L1 Release 3 进程 pooled_60 吞吐、100 轮显存平坦稳定性 | §4.1、§4.2 | 改前/改后成对；改后无回退、memory_flat=true |
| L2 真实 UE5 胶囊对比 CUDA PSNR≥45/Depth≤5mm | 改为 §2 位一致/数值容忍 + §3 解析真值 + §3.3 视觉核验；真实胶囊吞吐 §4.1 若可拉取 | 不做 CUDA 对标（一致约定） |
| L2 N≥8192 整批/分块一致、非方形、四元数无死锁 | §3.1-②、§3.2（160×120/320×240/N≥8192/pitch±90°）、§4.2 | 改后必须通过 |
| L2 吞吐底线 NPU ≥10K FPS | §4.1 绝对健康度检查 | 参考项 |
| L3 零样本权重闭环（≤±2pp） | §5.4 改为改前/改后冻结 checkpoint 成对评测（无 CUDA） | 改后 Δ≤2pp |
| L3 在线 RL 闭环（DAgger/PPO/GRPO） | §5.2 author_align 4 regimes × 3 seeds × 900 steps；PPO/GRPO `BLOCKED`（无训练负载） | 改前/改后 Δ≤2pp、SPS 无回退 |
| L3 视觉因果消融 Blind≈0%、Shuffled 降≥50pp | §5.3 `run_ablation.py` | 改后必须通过 |
| L3 old_logprob 漂移 <0.01 | §5.5 条件适用；DAgger 用固定 seed 可复现替代 | 若接入 PG 则必测 |
| L4 8–16 卡弱扩展 ≥90%、1.1B VLA ≤5% | §5.6 `BLOCKED (L4)` | 不声称 |
| 交付回执清单 | §8 | 齐全且带身份哈希 |
| 可视化预览图/统计 | §3.3 | 改后无撕裂/重影/黑块/条纹 |

---

## 10. 当前可声明的验收等级（预期）

- **L1**：目标完全达标（补齐 fail-closed guard、严格解析阈值、100 轮稳定性、pooled_60 后）。
- **L2**：除"真实 UE5 胶囊 vs CUDA 对标"按约定替换外，功能/性能/稳定性/大 N/非方形/无死锁各项按作者原口径达标；
  真实胶囊项取决于 hf-mirror 资产可得性（可得则做改前/改后+视觉核验，不可得则用合成同规格并明示）。
- **L3**：R0、author_align DAgger 改前/改后、Blind/Shuffled 消融、checkpoint 成对评测可达标；
  官方权重零样本与在线 PG/GRPO、VLA 训练受限于无 CUDA/无适配，标 `BLOCKED` 并说明代码缺口（ISSUE-005）。
- **L4**：本机不可行，不声称。

---

## 11. 实施状态（2026-12-17，POD 已搭建）

已在 POD `10.119.9.18`（Ascend910B2，CANN 9.3.0）上完成验证环境的落地：

- 构建隔离：`verifier/build_variant.sh` 已构建 `verifier/build_baseline/` 与
  `verifier/build_current/`，均 Release `-O3 -DNDEBUG`，生成 `build_receipt.json`。
  已删除旧 `ascend_npu/build/`（否则根仓库 Apache 头检查会扫描生成文件导致失败）。
- 新增脚本：`run_func_matrix.py`（7 项契约）、`run_stability.py`（100 轮稳定性）、
  `run_pooled_bench.py`（3 进程 pooled_60）、`run_preview.py`、`run_extended.py`
  （UHD/oak/near-plane/非方形/顺序/world 隔离）、`compare_reports.py`、
  `author_align/run_ablation.py`、`VALIDATION_ENV.md`（运行手册）。
- 扩展脚本：`run_env_check.py`（identity/torch/npu-smi/git/build receipt）、
  `run_all.sh`（variant + 全流程）、`common.py`（`SPATIALRT_VARIANT` 选择构建与
  Python 封装、ACL 设备事件计时）、`thresholds.json`（解析阈值加严到 1e-3 / 2 mm）。
- 后端修复（仅 current 变体）：`host_acl_helpers.cpp` 增加设备分配/发射前的
  fail-closed 参数校验（非法维度、P>42、Mode B V>296/T>528、Mode A V/T>1024、空指针）。
  baseline 保留原行为，预期在 `out_of_range_fail_closed` 与 `130×98` 已知缺陷项失败并如实记录。
- 基线/改后基础验证已试跑：smoke/parity（含严格解析阈值）两侧 6+7 项通过，已有多项
  output hash 位级一致；root `unittest discover -s tests` 在 POD 通过（44 tests, 29 skipped，
  均为 CUDA/Metal 用例）。完整 Phase 1–3 回执待执行（见 §7）。

### 11.1 自动化流水线（2026-12-17 新增）

`verifier/pipeline.sh --tag <name>` 把 §7 的 Phase 0–4 固化为单命令流水线：
源码快照 → baseline/current 隔离构建 → 根 unittest → L1/L2/L3 全部阶段（含
100 轮稳定性、pooled_60、canonical+light perf、3 次 R0、author_align P4 + overlap、
Blind/Shuffled 消融、冻结 checkpoint 跨后端 parity）→ `compare_reports.py` 全部门禁
→ `qualification_summary.{json,md}` + `pipeline_manifest.json`。

- 只有 `status=PASS` 才能判定该次优化验收通过；缺少任何必需回执或使用 `--profile dev`
  会被强制标记 `INCOMPLETE` 并 exit 非 0。
- 每次运行都保存源码快照与 SHA256，确保回执可追溯且绑定本次改后代码。
