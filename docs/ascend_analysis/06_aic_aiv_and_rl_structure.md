# 06 确认：AIC/AIV 分工与“两块内容”（引擎 + RL 验证）

> 目的：核对作者说的两点：
> 1) 设计是充分利用 AIC 和 AIV，“一步执行”；
> 2) RL 验证整体精度/性能一般要跑约 2 小时，RL 训练要真实转起来；项目本身是不是有
>    “引擎”和“RL 验证”两块内容。

## 1. AIC / AIV 到底怎么用

### 源码事实

- SpatialRT Ascend 渲染 kernel 明确是 **AIV-only**：
  - `ascend_npu/csrc/k_ascend_render_lightfield.cpp:438`
    `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);`
  - `ascend_npu/csrc/k_ascend_render_gbuffer.cpp:97`
    `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);`
- 全仓库不存在 AIC-only / MIX（AIC+AIV 融合）kernel，也没有 Cube/matmul 调用在
  `ascend_npu/csrc/` 内。渲染代码只使用 Vector 核 + UB + MTE。
- AIC 的“参与”来自 **同卡并行运行的模型侧算子**（`torch_npu` 的 BF16/FP16 矩阵乘）：
  - `ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py:116-150`
    创建两个流：`s_cube`（AIC 上 `torch.matmul([4096,4096]×[4096,11008])`）和
    `s_aiv`（`SplitSpaceAscendSensor.render`，`KERNEL_TYPE_AIV_ONLY`），并发启动后
    `torch.npu.synchronize()`。
  - `SplitSpaceAscendSensor.render` 支持 `torch_npu` 张量零拷贝，并把 kernel 发到调用者
    传入的流（`spatialrt_ascend.py:323-382`）；因此可以与模型流并行。
- 因此“充分利用 AIC 和 AIV、一步执行”的准确含义是：
  - **不是**“渲染 kernel 内部同时用 AIC+AIV”；
  - 而是“一个环境/RL step 内，AIV 流渲染 RGB-D，同时 AIC 流跑策略/世界模型的 GEMM；
    两者物理核算子不同、走不同 stream，最后 sync 一次”。AIV 渲染期间 AIC 留给模型；
    只有同时有模型负载时才真正“充分利用 AIC”，单独跑渲染时 AIC 空闲。

### 我们的实测（R0）

`verifier/results/run_all/rl_r0_concurrency.json`（A3 单卡，4096 envs，128×128）：

| 项 | 值 |
|---|---:|
| Solo AIC 7B-scale GEMM | 317.35 TFLOPS |
| Solo AIV Mode B dynamic | 17,327.1 FPS |
| Concurrent wall | 5.6910 s |
| Serial sum (solo AIC + solo AIV) | 5.8597 s |
| `hardware_overlap_efficiency_pct` | 90.56% |
| 长流耗时 / 并发 wall（越接近 100% 越接近完全重叠） | 99.69% |

结论：**双流并发/物理分核现象在这个 benchmark 上成立**（渲染几乎不拖慢 AIC 计算）。
但要注意：这是“一个 7B 规模 GEMM + 渲染”的重叠，不是完整 PPO/GRPO/VLA 训练循环
（还有 optimizer、通信、rollout KV、反向等）；要验证作者宣称的“端到端训练追平/反超
GPU”，必须在真实训练循环里跑并记录 SPS/显存/收敛。

## 2. 项目是不是有“引擎”和“RL 验证”两块内容

**是，代码上确实是两层/两块**，但要区分“仓库内已有”与“需要外部/需移植”：

### 块 A：渲染引擎（operator / runtime）

- `spatialrt/`：Python 运行时、`SplitSpaceSensor`、baker、Scene Capsule、`VisualDRCfg`、
  `DynamicMeshRegistry`、`WorldMutator`、simulator adapters；
- `csrc/`：CUDA v4 算子 + Metal + UE5 插件；
- `ascend_npu/`：Ascend C 算子 + AscendCL host + ctypes Python 封装（目前只覆盖渲染核心）。

### 块 B：下游验证 / RL 实验（benchmark / examples / protocol）

| 内容 | 位置 | 说明 |
|---|---|---|
| 像素到动作闭环实验（作者常用 RL 口径） | `benchmarks/exp_pixel_e2e_visual_dr_ablation.py` | 在线 DAgger 视觉运动 reaching：4 种 DR regime × 3 seeds × 360 train steps × 256 envs；eval 5 suites × 256 episodes；指标含 `success_rate_pct`、`train_env_steps_per_sec`、`train_wall_s`、OOD 成功率。依赖 CUDA `SplitSpaceSensor` + `VisualDRCfg` |
| 视觉闭环控制 | `benchmarks/validate_visual_closed_loop.py` | MuJoCo + 图像控制器，target_approach / obstacle_stop，success/collision/clearance |
| 并发架构验证 | `ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py` | AIV render ∥ AIC GEMM |
| RL/仿真示例 | `examples/simulators/mujoco_visual_rl.py`、`openflyv2_group_rollout.py`、`isaaclab_robolab.py`、`airsim_multi_agent.py` | MuJoCo visual RL 冒烟、OpenFlyV2 Flow-GRPO/EG-FPO 组 rollout、Isaac/RoboLab 接入、AirSim 多智能体 |
| `SpatialWorld-Bench` 协议 | `docs/spatialworld_bench.md` | 3600 episodes / 5 tracks / `WorldMutator` 反事实评测协议；数据资产不在本仓库（仓库仅 4 MB 级） |
| 适配器 | `spatialrt/adapters/{robolab,mujoco,airsim,openflyv2,ue5_daemon}.py` | 提供 obs/reward/rollout/碰撞；真实 7B VLA/PPO/GRPO 训练器是外部框架（仓库只提供 adapter/示例） |

另外 `docs/visual_dr.md:107` 明确写了边界：`exp_pixel_e2e_visual_dr_ablation.py` 是
**simulated closed-loop RGB-D visuomotor end-effector reaching（在线 DAgger）**，
不是接触丰富的物理抓取、也不是 model-free RL；真实硬件/RL 训练需另行验证。
所以“原作者测 RL 指标”更准确的说法是：**他测的是 pixel-e2e 闭环视觉运动学习 +
Visual DR/OOD 泛化 + AIV∥AIC 并发**，不是在本仓库里跑完整 7B VLA 的 PPO/GRPO 训练。

### 关于“要跑 2 小时”

- `exp_pixel_e2e_visual_dr_ablation.py` 的默认规模：3 seeds × 4 DR regimes ×
  (360 steps × 256 envs) + 4×3×5×256 episodes 评估；
- 作者文档称完整 Visual DR 只增加约 10% 端到端训练 wall-clock，而 OOD 成功率
  2.60% → 88.28%（CUDA/A800 口径）；
- 全量多 seed/多 regime 跑完确实到小时级（2 小时量级合理，取决于 GPU）。
- **但在 Ascend 上目前没有现成的这条链路**：需要先补
  1) 高层 sensor 封装（`reset`、`clean_rgbd`、`DynamicMeshRegistry`）；
  2) Visual DR 的 Ascend 实现（或等效 NPU 后处理）；
  3) env/policy 的 `torch_npu` 适配；
  4) 再用 fixed seeds 跑完整训练/评估并记录 accuracy + env-steps/s + wall-clock。
  在此之前，Ascend 侧只验证了“渲染核心正确性/性能 + 合成 AIC∥AIV 并发”，
  没有验证 RL 训练本身的精度/性能。

## 3. 一句话结论

1. **AIC/AIV**：设计是 AIV 流出图 ∥ AIC 流跑模型 GEMM，一步内双流并发 + 一次同步；
   渲染 kernel 本身是 AIV-only，不含 AIC 融合算子。我们的 R0 实测重叠率 90.56%，
   支持“分核并发”这一点，但还不能替代真实训练循环验证。
2. **两块内容**：是。块 A 是 SplitSpace 渲染引擎；块 B 是下游 RL/闭环验证与协议
   （pixel-e2e DAgger reaching、Visual DR/OOD、MuJoCo 闭环、OpenFlyV2 rollout、
   SpatialWorld-Bench、adapter）。块 B 的完整 RL 训练/2 小时级实验目前是 CUDA 侧口径，
   Ascend 只完成了渲染算子与合成并发验证，RL 端到端还需移植适配后才能真实转起来。
