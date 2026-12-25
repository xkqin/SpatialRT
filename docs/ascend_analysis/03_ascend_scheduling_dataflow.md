# 03 昇腾调度逻辑、数据流与全流程分析

本节以 Mode B（`k_ascend_render_lightfield`）为主路径；Mode A（`k_ascend_render_gbuffer`）差异单独说明。
代码行号均相对 `ascend_npu/csrc/`。

## 1. 调度逻辑图

```text
Python: SplitSpaceAscendSensor.render()          [ascend_npu/spatialrt_ascend.py:323]
  │ ctypes 零拷贝（torch_npu tensor.data_ptr / NpuBuffer）
  ▼
Host: spatialrt_ascend_render_lightfield_batch() [host_acl_helpers.cpp:151]
  ├─ ensure_param_ring(stream)
  │    ├─ param ring: 256 slots × SpatialRTAscendParams
  │    ├─ dummy_zero 4KB
  │    └─ tile_ws = 48 cores × 256 tiles × 1792 floats × 4B = 84 MB  [host_acl_helpers.cpp:30-33]
  ├─ tiles_x = ceil(W/16), tiles_y = ceil(H/16)
  ├─ total_strips = N_cams × tiles_y
  ├─ launch_cores = min(total_strips, 48)        [host_acl_helpers.cpp:187]
  ├─ 填 SpatialRTAscendParams → ring slot (aclrtMemcpyAsync)
  └─ ascend_launch_lightfield_internal(launch_cores, stream, ...)
        └─ k_ascend_render_lightfield<<<block_dim, nullptr, stream>>>   [lightfield.cpp:1166]
             KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)            [lightfield.cpp:438]
```

每个 AIV block（最多 48 个）内部：

```text
[Prologue]
  dcci(params)
  TPipe / TBuf 分配 UB（183.34 KB / 184 KB TMP_UB_OFFSET）
  UbCubemapCache.init(2 × 64KB)，VecScratchFile.init(LUT + v[16] + CMPMASK SPR)
  P ≤ 42: probes_pos 标量拷入 UB (512B)
  job 划分:                                                        [lightfield.cpp:546-552]
     if N_cams ≥ bnum && tiles/cam ≤ 256 && tiles_x,y ≤ 255:
         total_jobs = N_cams            （job = 1 个相机）
     else:
         total_jobs = N_cams × tiles_y  （job = 1 行 strip）
     每核连续分块: [bidx*ceil(J/B), min(..., J))                  ← 静态分配

[Main while cursor < job_end]                                      [lightfield.cpp:576]
 ┌─ A. 组 batch（≤ batch_tile_cap 个 tile）─────────────────────────────┐
 │ whole_cam 模式:                                                     │
 │   32-cam 滑动窗口，按最近探针 p0 分组（find_nearest_p0_fast）        │
 │   匹配的 cam：build_camera_inline → select_top3_probes（按 eye 缓存）│
 │   发射所有 (lc, tx, ty) 到 bt_lc_u8 / bt_tx_u8 / bt_ty_u8          │
 │   注意: batch_tile_cap = (tiles_per_cam ≤ 100) ? 100 : 256          │
 │   → 128×128 (64 tiles/cam) 时一个 batch 只能放 1 个相机             │
 │ row 模式: 1 cam，最多 256 个 tx                                    │
 └─────────────────────────────────────────────────────────────────────┘
 ┌─ B. Pre-seed（S ≤ 128 且 k ≥ 2），给 stage0 准备 d_init1 ───────────┐
 │ for bt: 中心射线 → 面 → key = (pid1<<15 | face<<8 | bt)            │
 │ 插入排序 → generate_tile_rays_256 → NN 查 probe1 深度               │
 │ → MTE3 写 GM ws[bt] + TILE_WS_FLOATS (1KB)                        │
 └─────────────────────────────────────────────────────────────────────┘
 ┌─ C. for stage st = 0..k_use-1（primary-first: k=0→1→2）────────────┐
 │   每 stage 重排: key = (pid_k<<15 | lc<<11 | face<<8 | bt)          │
 │   插入排序 (O(n²) 标量)                                             │
 │   for each sorted tile bt:                                         │
 │     cone_bounds → generate_tile_rays_256        （每 stage 重算）   │
 │     wait pending MTE3 output                                       │
 │     ├─ S > 128: 逐像素标量 raymarch（UHD 直读 GM）                  │
 │     ├─ st == 0:                                                      │
 │     │    读回 d_init1 (1KB) → NN 查深度 → VMin                 │
 │     │    trace_and_accum_probe_256(n_iters=5, first=true)          │
 │     └─ st > 0:                                                       │
 │          MTE2 读 tstate (6KB)  GM→UB  + 等 MTE2_V                   │
 │          算 e0_min/e0_max (V_S)                                     │
 │          if pw < 0.0015 且收敛 → 跳过该探针                          │
 │          n_iters = 5 / 1（复用 d1） / 0（重投影）                    │
 │          trace_and_accum_probe_256(append)                         │
 │     ├─ 非 final: MTE3 写 tstate 6KB  UB→GM + 等 MTE3_V             │
 │     └─ final:                                                        │
 │          颜色归一化 → 接触阴影（4-caster，AABB early-out）           │
 │          动态网格: 每相机一次 project_and_shade_verts_simd          │
 │                          + prefilter_cam_triangles_v2              │
 │                    每 tile: 标量扫可见三角 → rasterize_tile_triangles_256 │
 │                            → apply_oak_material_tile_256（标量）    │
 │          write_tile_output_256: FP16 planar → LUT Gather → MTE3     │
 └─────────────────────────────────────────────────────────────────────┘
[Epilogue]
  wait pending MTE3 → PipeBarrier<PIPE_ALL> → dcci(out_frames)        [lightfield.cpp:1138-1145]
```

Mode A（`k_ascend_render_gbuffer`）调度更简单：

```text
job = (N_cams ≥ bnum) ? 1 camera : 1 camera-row        [gbuffer.cpp:182-186]
  for ty strip:
    fast_full_strip = (W ≤ 256 && W % 8 == 0 && tile_h == 16)
      → 一次 MTE2 读整条 16×W depth(16KB) + RGB(12KB) 到 UB   [gbuffer.cpp:255-271]
    row 过滤短表（ymask，≤1024 tris/row）
    for tx tile:
      从 UB strip Gather 背景 depth/RGB → 4-caster 阴影 → 动态三角光栅
      → oak 材质 → write_tile_output_256
  else 分支：逐像素标量从 GM 读 bg（慢回退）
```

## 2. 数据流图（Mode B）

```text
                       GM / HBM / L2                                   UB SRAM (192KB, 用 183.34KB)
┌──────────────────────────────────────────┐        ┌──────────────────────────────────────────────┐
│ params (ring slot) ──dcci────────────────────────►│ params（标量）                                │
│ probes_pos[P,3] ──标量拷(P≤42)──────────────────►│ ub_probes_pos            512 B                │
│ cam_deg[N,6] ──标量─────────────────────────────►│ build_camera_inline → SpatialRTAscendCam      │
│ poses[W,L,7] ──标量─────────────────────────────►│ ub_link_mat 1.5KB / ub_sh_rig 480B            │
│                                          │        │                                              │
│ probes_rad[P,6,S,S] f32                  │        │ ┌─ depth_slot[0]  64KB  (128² f32) ─┐        │
│   └ MTE2 64KB/face（LRU miss 时）──────────────►│ │  depth_slot[1]  64KB  (别名 rgb_u8 48KB)│        │
│ probes_rgb[P,6,S,S,3] u8                 │        │ └────────────────────────────────────┘        │
│   └ MTE2 48KB/face────────────────────────────►│   rgb_u8 = slot1 别名（ensure_rgb 会驱逐 slot1）│
│                                          │        │                                              │
│ v_pos/v_nrm/v_col/v_link/tris            │        │ ub_pv 9.5KB（V≤296 时驻留）                   │
│   └ 每相机标量加载 + 向量着色───────────────►│ 动态网格准备（每相机一次）                     │
│                                          │        │                                              │
│ pv_scratch (V≤296 可留 UB，否则写 GM)    │        │   t_dx/dy/dz/cos  4KB（tile 射线）             │
│                                          │        │   w_b0..w_b4      5KB（工作/种子/深度/工作区）  │
│                                          │        │   ts_ar/ag/ab/aw/bt/be  6KB  ← "tstate"        │
│ core tile_ws (每核 256×7KB)              │        │   vec scratch 25.3KB（LUT 4KB + lx/ly 2KB     │
│   ◄── MTE3 6KB (st<final)─────────────────────────│        + v[16] 16KB + red + 常量 + CMPMASK）    │
│   ──── MTE2 6KB (st>0)────────────────────────────►│   work 剩余: pv 9.5KB, vis 列表, shadow rig    │
│   ◄── MTE3 1KB d_init1 (preseed)         │        │   ub_out_f16 2KB（FP16 RGB-D 输出缓冲）        │
│                                          │        │                                              │
│ out_frames[N,H,W,4] fp16 ◄── MTE3 2D strided 16×32B ── ub_out_f16（LUT Gather 交织）           │
└──────────────────────────────────────────┘        └──────────────────────────────────────────────┘

PIPE_V（256-lane = 16×16 tile = 4×64-lane repeat 软件 SIMD）
  生成射线 → dir_to_cubemap_uv_256（Compare/Select 混用，无分支）
          → sample_probe_depth_nn_256：Gather(UB 深度)
          → trace_and_accum_probe_256:
               for it in n_iters:
                 dir_to_cubemap_uv → 4 角 Gather 深度 → 85cm 门控 → 迭代 t
               最终：深度残留 + 4 角 × RGB 双线性（每次 2×u16 Gather + 拆字节）
          → acc 加权融合（weight = pw/(1+42*err²)）
```

UB 预算（lightfield，`k_ascend_render_lightfield.cpp:444-503`）：

| 区域 | 大小 | 用途 |
|---|---:|---|
| `buf_depth0/1` | 2 × 64 KB | 双槽 FP32 cubemap 面缓存；slot1 别名 48KB RGB |
| `buf_tstate` | 6 KB | acc_r/g/b/w、best_t、best_err（6×256 f32） |
| `buf_vec` | 25.3 KB | LUT、基准坐标、v[16]、red、常量、CMPMASK 指针 |
| `buf_work` | 24 KB | 射线 4KB、w_b0..4、pv 9.5KB、可见三角表、shadow rig、probes_pos |
| **合计** | **183.34 KB** | 距 184KB TMP_UB_OFFSET 只剩 ~0.7KB；192KB 顶部留给 <384B 标量栈 |

GM 侧主要缓冲：

| 缓冲 | 大小 | 说明 |
|---|---:|---|
| param ring | 256 槽 | 异步下发参数 |
| `tile_ws` | 48 × 256 × 1792 × 4B = 84 MB | 每核 256 tile 的中间状态 workspace |
| `pv_scratch` | N_cams × V × 8 × 4B（或留 UB） | 投影后的顶点 |
| `out_frames` | N_cams × H × W × 4 × 2B | FP16 RGB-D 输出 |

## 3. 全流程分析

### 3.1 做得好的地方

- **零栈**：大数组全部放 UB，规避 AIV 384B 栈限制；
- **软件 TMU**：256-lane `Gather` + FMA 双线性，`dir_to_cubemap_uv_256` 无分支 Compare/Select；
- **CMPMASK SPR + Mode-2 Select**：避免 `Select` 走 `TMP_UB_OFFSET`；
- **双槽 LRU cubemap 缓存** + 6-bit 面掩码 + 解析锥体裁剪；
- **probe 加权早停**：`pw` 阈值 + 收敛判断，n_iters 从 5→1→0，primary-first + d_init1 预种子；
- **接触阴影 AABB early-out**；输出 MTE3 异步（有 pending 标志）。

### 3.2 瓶颈判断（有源码依据）

按 `ascend_npu/README.md` 的 Mode B 动态 128×128 @32768：10,728 FPS
→ 32768/10728 ≈ 3.05 s/批；输出 4.29 GB → 约 1.4 GB/s；
tstate staging 估算 ≈ 27 KB/tile × 2.1M tile ≈ 57 GB → 约 18.5 GB/s。
离 1.6 TB/s HBM 差两个数量级，说明 **PIPE_V 指令数和同步停顿**是主因，而不是显存带宽。
（以上为粗略 roofline 推算，需 profiling 验证。）

**1) 热循环里到处都是同步/提交**

- `VCmp4` / `VCmpBC1_4` / `VCmpVar` / `VCmpBC1_Var` **每次 Compare 后都 `PipeBarrier<PIPE_V>()`**
  （`vec_v2.h:296,306,397,408`），而 `dir_to_cubemap_uv_256`、bilinear、trace 里密集调用 Compare/Select。
- `resolve_exact_face_mask_256` 内部有 `V_S` 等待 + 标量读回（`vec_v2.h:538-541`），
  而 `sample_probe_depth_bilin_256` **每次迭代**都调用它（`vec_v2.h:927`）
  → 5 迭代 × 3 探针 ≈ **15 次 V_S/tile**。
- `vec_min_max_256` 每次带 `V_S`（`vec_v2.h:208-211`）；接触阴影 early-out 里连续做 4 次
  （`lightfield.cpp:987-999`），gbuffer 也 3 次。
- `ensure_depth_face` / `ensure_rgb_face` 是同步 DMA（`vec_v2.h:641-645,670-674`），无预取。

**2) 每 tile 的 GM 往返很重**

preseed 1KB 写 + 2 次读；tstate 每 stage 6KB 读写（3 探针约 24KB）；
每次都有 `V_MTE2/MTE2_V/MTE3_V` 等待。即使命中 L2，也把流水线切成一段段。

**3) 标量路径占比不低**

- `num_bt` 插入排序每 stage 一次（O(n²)，n 最大 100/256）；
- 动态网格：每 tile 扫描 `vis_cnt` 短表（最多 528，`lightfield.cpp:1094-1109`）；
  `project_and_shade_verts_simd` 逐顶点标量读 GM（`vec_v2.h:1553-1568`）；`prefilter` 逐三角标量；
- `apply_oak_material_tile_256` 逐像素标量 + `GetValue/SetValue` + 每 link 循环/noise
  （`vec_v2.h:1966-2011`），木纹材质 tile 很贵；
- `S > 128` UHD 路径完全标量逐像素（`lightfield.cpp:821-866`）。

**4) 并行度/批处理损失**

- `batch_tile_cap = 100`（`lightfield.cpp:548`）：128×128 时 `tiles_per_cam=64`，
  一个 batch 只放得下 **1 个相机**，32-cam 窗口分组被浪费；
- whole_cam 模式静态连续分块，无动态负载均衡；job 时长随场景内容方差大；
- `N_cams < bnum` 时退化成按 camera-row 分 job：单相机 128×128 只有 8 个 job（8 行），
  48 AIV 里 40 个空闲；
- `DEFAULT_AIV_CORES = 48` 写死（`host_acl_helpers.cpp:30`），A3 可能浪费核。

**5) 冗余计算**

- `generate_tile_rays_256` + `compute_tile_ray_cone_bounds` 每 stage 重算（3 次）；
- RGB 是 3 字节打包，`gather_rgb_texels_256` 每个角点要 2 次 u16 Gather +
  多次移位/类型转换/Select（`vec_v2.h:937-995`）；每个面 4 角 = 8 次 Gather + 约 40 条 V 指令。
