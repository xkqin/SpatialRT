# 对齐作者方法：Pixel-E2E Visual DR Ablation（Ascend 移植方案）

> 目标：以 `benchmarks/exp_pixel_e2e_visual_dr_ablation.py` 为唯一基准，在 Ascend 单卡上
> 复现作者的 RL/闭环验证方法与指标，而不是另造一套玩具 RL。

## 1. 作者方法（源码逐项确认）

基准脚本：`benchmarks/exp_pixel_e2e_visual_dr_ablation.py`（691 行）+ `spatialrt/ops/visual_dr.py`

### 1.1 任务与环境

- `TabletopReachingEnv`：11-link 桌面操作台视觉运动 reaching（2 段解析手臂 + target cube +
  distractor cylinder + 桌子/桌腿），批大小 `N=256` 并行世界。
- 关键常量（`exp_pixel_e2e_visual_dr_ablation.py:47-51`）：
  `TABLE_Z=0.72`，`CUBE_HALF=0.055`，`SUCCESS_THRESH_M=0.030`，`EPISODE_LEN=24`，
  `MAX_STEP_M=0.048`。
- 相机：`SplitSpaceCameraCfg(width=64, height=64, fov_deg=60, contact_shadow=True,
  visual_dr=dr_cfg)`；Cam pos/quat 固定（`cam_pos=[-0.12,-0.06,1.20]`，
  `cam_quat=[0.932,-0.020,0.356,0.062]`）。
- 观测：`obs_rgbd [N,4,64,64]`（RGB + depth/3 clamp）+ `proprio [N,3]`（ee - base_anchor）。
- 动作：3D end-effector delta，`action*MAX_STEP_M` 后裁剪到桌面工作空间。
- 监督：**online DAgger expert-velocity supervision**（不是 PPO/GRPO，也不是 model-free RL）。
  专家动作 = 朝目标 hover-grasp 点 `(tx,ty,tz+0.015)` 的单位方向 × 距离限幅。
- 成功：`err < 0.030 m` 连续保持 2 步；或 24 步超时。

### 1.2 策略与训练超参

- `PixelE2EVisuomotorPolicy(in_ch=4, res=64)`：CoordConv CNN + SpatialSoftArgmax +
  proprio MLP + tanh 3D 输出（约 118K 参数）。
- 训练：`seeds=[0,1,2]`，`train_steps=360`，`num_envs=256`。
- 在线 DAgger：
  - replay ring 4,096；
  - 512 batch（buffer>=512 后每步 3 次更新，否则 1 次）；
  - AdamW `lr=2.5e-3, weight_decay=1e-4`；Cosine `T_max=train_steps*3, eta_min=1.5e-4`；
  - grad clip 1.5；MSE loss；
  - 执行动作 `beta*target + (1-beta)*pred`，`beta=max(0, 0.40*(1-step/(0.30*train_steps)))`。
- 4 个训练 regime（`make_training_dr_cfg`）：
  1. `no_dr`：`visual_dr=None`
  2. `photo_2d_only`：仅 2D 光度/模糊/噪声 DR（`blur_range=(0,0.35)`）
  3. `geom_mat_3d_only`：相机外参/内参 + link 材质/颜色 + key light + procedural tabletop DR
  4. `full_spatialrt_dr`：`VisualDRCfg.tabletop_manipulation_preset(... include_depth_dr=True)`
     + 相机/材质/桌面 + 光度/深度 edge/patch dropout
- 5 个评估 suite（`make_eval_suite`，各 256 episodes/seed/cell = 768：
  `in_domain`、`ood_appearance`、`ood_camera_geom`、`ood_sensor_rgbd`、
  `ood_full_sim2real`）。
- 指标：`success_rate_pct`、`final_step_success_pct`、`last5_hold_success_pct`、
  `mean_final_err_cm`、`train_wall_s`、`train_env_steps_per_sec`。
- 规模：4 regimes × 3 seeds = 12 个训练 run，每个 360 steps × 256 envs =
  92,160 env-steps；加 12×5×256=15,360 评估 episodes。作者口径完整跑约小时级（~2h）。

## 2. Ascend 复用/改造清单

### 2.1 可直接复用（已验证）

- `DynamicMeshRegistry`（`spatialrt/ops/splitspace.py:89`）：输出 **LH/cm + 四元数 (x,y,z,w)**
  的 mesh dict，和 Ascend kernel 的 `project_and_shade_one_vert` 输入约定完全一致：
  - `common.h:394-401` 直接用 `p_link=[tx,ty,tz]`、`q_link=[qx,qy,qz,qw]` 旋转局部顶点；
  - `build_dict()` 的 `v_pos/v_nrm/v_col/v_link/tris` 可直接喂 `SplitSpaceAscendSensor`。
- 作者 registry 实测：`build_manip_registry()` 生成
  **V=280, T=516, L=11**，在 Ascend 上限内（`V2_MAX_UB_VERTS=296`,
  `V2_MAX_UB_VIS_TRIS=528`），tabletop `roughness=-2.0` 对应 Ascend 已有的 oak 分支。
- `TabletopReachingEnv` 的运动学/重置/成功判定、`PixelE2EVisuomotorPolicy`、DAgger 训练与
  eval 循环逻辑可逐行保留（只换设备与 sensor）。
- `build_demo_arena_capsule`（`spatialrt/baker/mesh_baker.py:376`）是纯 PyTorch 光线投射；
  已在容器 NPU 上验证 `device='npu:0', face_res=64` 5.8s 成功生成（含 16 probes + ESDF）。

### 2.2 必须新增/移植

1. **Ascend Sensor Wrapper**（对齐 `SplitSpaceSensor.render_from_isaac_states`）：
   - 输入：`base_pos_w`（RH 米）、`base_quat_wxyz`、`dynamic_link_states_w [Nw,L,7]`
     （RH 米, wxyz）。
   - 转换（严格按 CUDA `k_prepare_isaac_cameras:2201` / `k_convert_rh_links:2362`）：
     - camera eye LH cm = `[x*100, -y*100, z*100]`；
     - camera RH quaternion → basis `f/r/u` → y 取反得 LH basis → 反解 Ascend 的
       `pitch/yaw/roll`（`build_camera_inline:335`：`fwd=[cp*cy,cp*sy,sp]`，
       滚转 `right=cr*right0 - sr*up0`, `up=sr*right0+cr*up0`）；
     - link pose：`t_lh_cm=[tx*100,-ty*100,tz*100]`，
       `q_lh_xyzw=[-qx,qy,-qz,qw]`（归一化）。
   - 调 `SplitSpaceAscendSensor.render(cams_npu, poses_npu, out=None, stream=...)`，
     输出 `[N,64,64,4]` FP16 留在 NPU HBM（零拷贝给策略网络）。
   - 需要 `reset(env_ids)`（no-DR 可 no-op；DR 时重采样参数）。
2. **Capsule 加载**：
   - `build_demo_arena_capsule` 输出 `probes_pos_m`（米）；Ascend 需要 `probes_pos_cm`（cm），
     其余 `probes_rgb_u8`、`probes_rad_cm` 直接可用；ESDF 可选。
   - 建议 `face_res=160`（对齐作者）在 NPU 上烘一次并缓存
     （`verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz`）。
3. **设备/种子**：`torch.cuda.*` → `torch.npu.*`；`torch.Generator(device)` 需在 NPU 上
   验证，否则用 CPU generator 生成后搬 NPU（保持 seed 固定）。
4. **Visual DR**：
   - `VisualDRController`（`visual_dr.py:208-554`）本身是纯 PyTorch 张量逻辑，可移到 NPU；
     但 3D DR 的参数目前由 CUDA kernel 消费，Ascend kernel 尚未接收：
     - `ext_pos_delta_m / ext_quat_delta / cam_intrinsics`（fov/cx/cy）
     - `link_mat_dr [W,L,4]`、`world_light_dr [W,4]`、`world_table_dr [W,8]`
   - 需要分阶段：
     - **post-DR**（`photo_2d_only`、`ood_sensor_rgbd` 的亮度/白平衡/hue/饱和/模糊/vignette/
       shot+read noise/depth noise/edge+patch dropout）：在 torch_npu 上实现与
       `spatialrt_cuda_apply_sensor_dr_batch` 等价的后处理；参数来自 `VisualDRController`。
     - **3D 相机 DR**：外参 jitter 可并入 `cam_deg`；fov/主点 jitter 需要扩展 Ascend
       params（当前 `fov_deg` 是整批单一值、无 cx/cy）或在 host/后处理等效。
     - **3D 材质/光照/桌面 DR**：需扩展 Ascend host C-ABI 与 kernel，支持 per-world
       link material / light / tabletop params；这是实现 `geom_mat_3d_only`、
       `full_spatialrt_dr`、`ood_appearance`、`ood_full_sim2real` 的硬前提。
5. **与已知问题关系**：
   - 作者环境 `res=64`（`64 & 3 == 0`）走 MTE3 输出快路径，不触发 ISSUE-001；
     但后续做分辨率扫描前应修 ISSUE-001。

## 3. 分阶段落地计划

| 阶段 | 内容 | 产物 | 对齐程度 |
|---|---|---|---|
| **P0** | 烘 arena capsule（NPU，face_res=160）+ 实现 `DeclareAscendSensorWrapper` 含相机/位姿精确转换 + 单元自检 | capsule 缓存、wrapper 模块、转换单测 | 数据契约完全对齐 |
| **P1** | 移植 `TabletopReachingEnv` + `PixelE2EVisuomotorPolicy` + DAgger 训练/eval 到 `torch_npu`，先跑 `no_dr` | `exp_pixel_e2e_ascend.py`；1 seed smoke → 3 seeds × 360 steps × 256 envs + `in_domain` 评估 | 方法/超参/指标对齐；无 DR |
| **P2** | 实现 post-DR（torch_npu）；跑 `photo_2d_only` + `ood_sensor_rgbd` | DR 模块、对应指标 | 2/4 regimes + 2/5 suites |
| **P3** | Ascend kernel/host 增加 3D DR 参数（per-cam fov/cx/cy、per-world link material/light/tabletop）；跑 `geom_mat_3d_only`、`full_spatialrt_dr` 与 `ood_appearance`/`ood_camera_geom`/`ood_full_sim2real` | kernel 扩展 + 4 regimes × 3 seeds 汇总表 | 与作者方法完整对齐（RNG 统计上对齐，非逐位相同） |
| **P4** | 全量 4×3 运行（作者约 2h 口径）；可选把策略 matmul 放 AIC 流与 AIV 渲染并行，记录 SPS/重叠 | 完整 receipt/曲线/对比表 | 端到端 RL 精度+性能 |

## 4. 需要注意的对齐细节

- 作者脚本里 `build_demo_arena_capsule` 在 `face_res=160` 下 16 个 probe，Ascend 上限
  `P<=42` 没问题；cam fov 60、`contact_shadow=True` 均支持。
- 作者 mesh 有 11 links、`v_col` 含 `roughness=-2.0` 桌面 oak；Ascend 的 oak 分支是
  scalar 每像素实现（已知性能点），运行正确性需在 P1 验证。
- 作者用 CUDA RNG（`torch.Generator` on cuda）采样环境/DR；Ascend 上无法逐位复现 RNG 序列，
  只能对齐 seed 机制、分布、步数与指标统计（3 seeds 均值±std）。
- 若要严格对照“作者数字”（如 2.60% → 88.28%），还需要在同环境跑一次 CUDA 参考或拿到
  作者现有 receipt；我们目前只有 docs 中的口径描述。
- 作者 5 个 OOD suite 中 3 个依赖 3D DR（`ood_appearance`、`ood_camera_geom` 部分、
  `ood_full_sim2real`），在 P3 前只能跑 `in_domain` + `ood_sensor_rgbd`（P2 后）。

## 5. 进展记录

### 2026-12-16：P0 + P1（no_dr）已完成

实现文件：
- `verifier/author_align/ascend_env.py`：`AscendTabletopReachingEnv` + CUDA→Ascend
  相机/连杆转换 + capsule 加载（probes_pos_m→cm）。
- `verifier/author_align/exp_pixel_e2e_ascend.py`：作者 DAgger 训练/eval 循环的 NPU 版
  （复用作者 constants / registry / policy，设备换成 `npu:0`）。

已跑通结果（A3 单卡 `Ascend910_9382`，CANN 9.2.1，`res=64`）：
- arena capsule（face_res=160，NPU 烘）：21.2 s，5.3 MB。
- smoke：24 steps × 64 envs，1.67 s，918 env-steps/s（未收敛，仅通路验证）。
- P1 `no_dr` 3 seeds × 360 steps × 256 envs：
  - 每 seed 41.5–42.1 s（~92,160 env-steps），**2,209 env-steps/s**；
  - `in_domain`：`success_rate_pct = 99.35 ± 0.18`，
    `final_step = 98.44 ± 0.84`，`last5_hold = 98.31 ± 0.97`，
    `mean_final_err_cm = 0.81 ± 0.12`。
- receipt：`verifier/results/author_align_no_dr_3seeds.json`、
  `verifier/results/author_align_smoke.json`。

说明：
- 作者脚本的 `no_dr` 精确数字不在仓库内（docs 只给了完整 DR 的 OOD 结论）；要逐项对照
  仍需在 NVIDIA 机跑一次作者脚本。
- 当前只覆盖 author regime `no_dr` + suite `in_domain`；P2（post-DR）与 P3（3D DR
  kernel/host 扩展）待做。
- `res=64` 满足 `W & 3 == 0`，避开了 ISSUE-001；修好 ISSUE-001 后再做多分辨率。


### 2026-12-16：P2 + P3 + P4 已完成

实现：
- `verifier/author_align/dr_post.py`：torch-NPU 版 post-DR（光度/模糊/噪声/vignette/
  深度 edge+patch dropout/二次噪声/量化），消费上游 `VisualDRController` 参数。
- `ascend_npu/csrc`：新增 per-cam `cx/cy/focal` 覆盖、per-world link material/light/
  tabletop DR；扩展 `SpatialRTAscendParams` 与 C-ABI
  `spatialrt_ascend_render_lightfield_batch_dr`；重新编译成功（CANN 9.2.1）。
- `verifier/author_align/exp_pixel_e2e_ascend.py`：支持全部 4 regimes、5 eval suites、
  共享 `AscendRuntime`；`run_all.sh` 串起 P4。
- `verifier/author_align/bench_overlap.py`：训练策略（118K CNN）与 AIV 渲染双流并发测量。

P4 完整结果（A3 单卡，4 regimes × 3 seeds × **900 steps** × 256 envs，5 eval suites）：

| Regime | Train SPS | in_domain | ood_appearance | ood_camera_geom | ood_sensor_rgbd | ood_full_sim2real |
|---|---:|---:|---:|---:|---:|---:|
| no_dr | 2213 | 99.61±0.32 | 0.39±0.55 | 52.60±8.94 | 17.84±9.46 | 1.82±0.66 |
| photo_2d_only | 2126 | 99.87±0.18 | 1.04±0.49 | 53.13±5.01 | 19.40±16.34 | 1.43±0.66 |
| geom_mat_3d_only | 2059 | 80.73±24.50 | 76.82±29.21 | 74.74±29.94 | 4.56±2.05 | 4.17±0.81 |
| full_spatialrt_dr | 1915 | 69.79±23.81 | 59.51±28.64 | 64.45±21.20 | 65.10±21.17 | 45.96±20.27 |

对照作者 docs 表（A800，3 seeds × 900 steps）：
- no_dr OOD full：我们 1.82±0.66% vs 作者 2.60±1.76% —— 对齐良好。
- full_spatialrt_dr OOD full：我们 45.96±20.27% vs 作者 88.28±1.59% —— 方法协议对齐、
  方向一致（1.82→45.96），但绝对值和稳定性仍有明显差距。
- 原因候选（待 CUDA 参考对齐确认）：
  1. DR RNG 为 torch generator 而非 CUDA per-pixel hash（统计等价、非逐位一致）；
  2. 3D DR 在 Ascend v3.1 渲染器上实现（shading/tonemap/软件 TMU 与 CUDA v4 有差异）；
  3. Ascend clean lightfield depth 局部跳变比例高（~20–30% 像素超过 DR edge 阈值），
     使 depth edge dropout 比 CUDA 更狠；
  4. 训练稳定性：seed1 在 geom/full 下 collapse（~46%/36%），3-seed std 大；
     NPU 训练数值/RNG 顺序与 CUDA 不同可能是诱因。

AIC∥AIV：
- 7B GEMM ∥ render：overlap **90.56%**（`verifier/results/run_all/rl_r0_concurrency.json`）。
- 118K DAgger policy updates ∥ render：overlap **0.55%**（`verifier/results/author_align_overlap.json`），
  小策略更新基本不与渲染重叠（可能主要走 Vector/存在流串行化）。

Receipts：`verifier/results/author_align_p4_full_900.json`（+log）、
`author_align_overlap.json`、`author_align_p3_smoke.json`、`author_align_p2_smoke.json`。
