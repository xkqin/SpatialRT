<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

SpatialRT splits every frame into the part of the world that never moves and the part that does.

1. **The static world** (buildings, rooms, terrain, lighting) is baked once into a **Scene Capsule**: a set of 360-degree RGB-D probes plus an exact 3D-ESDF. One read-only copy sits in GPU memory and every environment on the GPU reads it, so static scene memory stays O(1) in the number of environments. See [Scene Capsules](scene_capsules.md).
2. **What moves** (robot links, grasped objects, other agents) is posed each step from the simulator's link states, shaded, and depth-tested against the capsule inside the same kernels.

There is no scene graph, no draw call and no graphics API: the whole frame is computed by the CUDA operator **SplitSpace**.

## The SplitSpace operator (CUDA v4)

Source: [`csrc/splitspace_kernels.cu`](../csrc/splitspace_kernels.cu) (ABI in [`csrc/splitspace_kernels.h`](../csrc/splitspace_kernels.h), `spatialrt_cuda_kernel_version() == 0x000200`). Legacy v1–v3 entrypoints (`spatialrt_cuda_render_lightfield_batch` / `spatialrt_cuda_render_gbuffer_batch`) remain intact for backward compatibility and `spatialrt._C`.

Each simulation step runs a fused pure-CUDA v4 pipeline with **flat 1D grids** (removing the `65,535` `gridDim.y` ceiling) and **L2-cache-aware world chunking** (`_compute_v4_scratch_plan` queries GPU L2 size and SM count to keep tile scratch L2-resident and cut peak scratch VRAM by up to `7×`):

| Kernel | Grid × block | What it does |
| :--- | :--- | :--- |
| `k_prepare_isaac_cameras` & `k_convert_rh_links` | `(⌈N_cams/128⌉) × 128` | Fused GPU state prep from simulator tensors (`ros`/`opengl`, strided `.expand()` views, 13-float Isaac Lab body states). Builds orthonormal camera bases directly from quaternions (zero `±90°` nadir gimbal lock) and applies episode-constant Visual DR extrinsics/intrinsics. |
| `k_project_and_shade_verts_v4` | `(⌈N_cams·V/128⌉) × 128` | Transforms link vertices by batched SE(3) poses `[N_worlds, L, 7]` and shades them (hemisphere, key, fill light, ACES tone mapping, optional 3D material/lighting DR). |
| `k_bin_triangles_v4<uint16_t\|int>` | `(⌈N_cams·T/128⌉) × 128` | Clips triangles against the 1.2 cm near plane, rejects degenerate/offscreen pieces, and bins them into `16×16` screen tiles with dynamic `max_tile_tris` and compact `uint16_t` tile indices (`T ≤ 32,768`, automatic `int32` fallback; entries encode `triangle_id * 2 + piece`). |
| `k_raster_lightfield_tiles_v4<DYN, TT>` | `(num_tile_groups·N_cams) × (16, 16)` | Broadcasts `SpatialRTCam` via shared memory (`4 blocks/SM`), reads **L1D/L2-resident FP16 meter depth** (`2 B/texel`) with exact 4-corner `85 cm` discontinuity gating, performs coarse-NN → fine-bilinear fixed-point tracing with warp early exit and LOS-verified adaptive probe-2 skip, samples RGB via `RGBA8` **2D-layered hardware texture** (`tex2DLayered`, zero cross-face seam bleed; Pitch2D fallback for `P > 341`), z-buffers pre-normalized `SharedTriV4` dynamic meshes (one reciprocal for the winning dynamic surface), and writes fused clamped FP16 RGB-D via 64-bit `__stcs` streaming stores. |
| `k_raster_gbuffer_v4<DYN, TT>` & `k_pack_gbuffer_bg_f16` | `(num_tiles·N_cams) × (16, 16)` | Mode-A G-buffer variant used by `GBufferSplitSpaceSensor`: coalesced FP16 RGB-D background packing, 64-bit `__ldg → __stcs` empty-tile fast path (`L < 12`), shared-memory 4-caster contact-shadow cache (`L >= 12`), and `SharedTriV4` dynamic foreground rasterization. |
| `k_apply_sensor_dr` | `(num_tiles·N_cams) × (16, 16)` | Optional single-pass photometric + stereo/structured-light RGB-D degradation into decoupled `obs_rgbd`, using tile-shared `5×5` coarse patch-grid caching (`40×` less Box-Muller compute) and 64-bit `__stcs` stores. |

Near clipping can produce two pieces per input triangle. Tile capacities account
for both pieces, up to the existing per-tile limit; clipping does not eliminate
that limit. `SharedTriV4` interpolates `RGB/z` and `1/z`, then recovers surface
RGB using the winning depth. CUDA v4, legacy CUDA and Metal use the same sRGB
transfer and lighting directions.

Dynamic depth ties within roughly two parts per million prefer the lower encoded
triangle ID. This makes coincident-surface color selection stable within FP32
roundoff; background occlusion remains strict. This is a numerical tie policy,
not a physical material-blending rule or a solution to tile overflow. Metal
keeps its CPU pose conversion and native rendering entrypoint separate from the
CUDA v4 simulator-state preparation kernels.

### Reference RTX 4090 throughput (strictly general workloads, CUDA v4 vs pre-v4 `main`)

Measured in isolated subprocesses on a single idle 24 GB NVIDIA RTX 4090 (CUDA 12.8, PyTorch 2.10) with arbitrary moving 6-DoF cameras in Mode B and multi-view G-buffers in Mode A:

| Workload | Pre-v4 `main` | **CUDA v4** | Speedup | Peak VRAM (`main` → **v4**) |
| :--- | ---: | ---: | :---: | :---: |
| Mode B 6-DoF Static (`80×80`, `65,535` worlds) | `1,060K FPS` | **`2,792K FPS`** | **`2.63×`** | `4.94` → **`3.32 GB`** |
| Mode B 6-DoF + 12-Link (`128×128`, `1,024`w, Isaac API) | `452K FPS` | **`850K FPS`** | **`1.88×`** | `1.32` → **`0.31 GB`** (`4.2×`) |
| Mode B 6-DoF + 12-Link (`128×128`, `8,192`w, Isaac API) | `545K FPS` | **`929K FPS`** | **`1.70×`** | `9.91` → **`1.41 GB`** (`7.0×`) |
| Mode B 6-DoF + 12-Link (`128×128`, `131,072`w, Isaac API) | OOM | **`930K FPS`** | **Fits 24 GB** | OOM → **`16.83 GB`** |
| Mode B 6-DoF + 12-Link (`320×240`, `4,096`w, Isaac API) | `135K FPS` | **`247K FPS`** | **`1.83×`** | `13.10` → **`3.60 GB`** (`3.6×`) |
| Mode B Multi-Agent Rig `K=4` (`128×128`, `8,192` cams) | `602K FPS` | **`1,045K FPS`** | **`1.74×`** | `9.91` → **`1.41 GB`** (`7.0×`) |
| Mode B Tabletop + Arm + Full Visual DR (`128×128`, `8,192`w) | `402K FPS` | **`577K FPS`** | **`1.43×`** | `11.44` → **`2.95 GB`** (`3.9×`) |
| Mode A GBuffer `B=4` + 12-Link Shadow (`128×128`, `32,768`w) | `2,046K FPS` | **`2,888K FPS`** | **`1.41×`** | `14.39` → **`4.45 GB`** (`3.2×`) |

## Code layout

```text
SpatialRT/
├── csrc/                  # the CUDA operator, the only copy of the CUDA kernel source
│   ├── splitspace_kernels.cu / .h
│   ├── torch_bindings.cpp # optional ahead-of-time PyTorch extension (spatialrt._C)
│   └── ue5_plugin/        # Unreal Engine 5.8.2 batch sensor and /dev/shm bridge
├── ascend_npu/            # standalone Huawei Ascend 910B/910C (DaVinci c220 AIV) Ascend C operator
│   ├── csrc/              # 256-lane PIPE_V software TMU, Dual-Slot 128 KB UB cache, Mode A & Mode B kernels
│   ├── spatialrt_ascend.py# zero-copy torch_npu & standalone AscendCL runtime wrapper
│   └── benchmarks/        # SHA-256 H2H parity/roofline suite & AIV||AIC concurrency verifier
├── spatialrt/             # Python package
│   ├── ops/               # kernel loader and JIT compiler, SplitSpaceSensor, ESDFCollider
│   ├── baker/             # capsule bakers: meshes on any CUDA GPU, or live UE 5.8.2
│   ├── adapters/          # Isaac Lab / RoboLab, MuJoCo, UE5, AirSim, OpenFlyV2
│   ├── world/             # SceneCapsule loader and checks, WorldMutator
│   └── cli.py             # spatialrt info | compile | inspect | smoke-test
├── examples/              # runnable scripts
├── benchmarks/            # throughput and 3D-ESDF benchmarks
├── tests/
├── docs/
└── docker/
```

At runtime `spatialrt.ops.compiler` looks for a prebuilt library in `spatialrt/_bin/` first, then for a cached build in `$SPATIALRT_CACHE_DIR`, and otherwise compiles `csrc/splitspace_kernels.cu` with `nvcc` for the GPU in use. Wheels carry a copy of the kernel source in `spatialrt/_csrc/`, made at build time from `csrc/`.

## Static mesh camera

Use `StaticMeshSensor` when you have the original static triangle mesh and need
first-surface depth at silhouettes or disocclusions. The camera uses the mesh for
visibility and the capsule for color. It can recover a thin foreground surface
that a probe missed. Its color can still blur if no probe sees that surface.

Pack the visual mesh once. Provide vertices in right-handed local meters, in
the same coordinate system as the capsule, and zero-based triangle indices.
Use the same world scale and transforms as the baker.

```python
import numpy as np
import torch
from spatialrt import SplitSpaceCameraCfg, StaticMeshSensor, pack_static_mesh

with np.load("scene_geometry.npz") as scene:
    pack_static_mesh("meshlets.npz", scene["vertices"], scene["faces"], device="cuda:0")

cfg = SplitSpaceCameraCfg(
    capsule_path="capsule.npz", width=640, height=360, fov_deg=90,
    offset_pos=(0., 0., 0.), convention="opengl", max_depth_m=40.,
)
sensor = StaticMeshSensor(cfg, num_envs=8, device="cuda:0", mesh_path="meshlets.npz")
pos = torch.zeros((8, 3), device="cuda:0")
quat = torch.tensor([[1., 0., 0., 0.]], device="cuda:0")
rgbd = sensor.render_from_isaac_states(pos, quat)
```

- The packer also runs on CPU by default. Packing needs temporary sort and
  gather buffers. Load the saved NPZ directly on subsequent launches.
- Supply unit wxyz quaternions. The Isaac entry point applies optional
  `env_origins` and the camera mount. One position or rotation broadcasts
  across the batch. For local OpenGL optical poses, use
  `sensor.render_camera_poses(poses)` with contiguous FP32 rows
  `[x, y, z, qw, qx, qy, qz]`.
- The FP16 output has shape `[N, H, W, 4]`, with RGB in [0, 1] and axial
  depth in meters. Hits at or beyond the radial `max_depth_m` limit and
  misses return zero depth and sample background color at the limit.
  Use one CUDA stream per instance. Clone frames before reusing the buffer.
- Use a capsule with 1–4096 square RGB-D cubemaps. For captures with a known
  dark first column, `repair_left_edge=True` copies the adjacent RGB column
  in memory. The default preserves the captured image.
- This CUDA path handles opaque, two-sided static geometry. Use the standard
  SplitSpace sensor for dynamic links, inter-agent visibility, contact shadows,
  G-buffers or visual domain randomization. Dynamic exposure settings do not
  modify the baked colors.

The packer places the largest 65,536 triangles first and sorts the rest by
Morton code in groups of 128. The prepass rasterizes the large faces. A group
can be skipped when it is outside the frustum or its nearest possible depth
is behind every covered 8×8 tile's farthest depth. Remaining faces use
pixel-center ray tests, with scanline clipping for large projections.
Three nearby probes supply color, weighted by distance and consistency with
the radial depth of the projected hit. Mesh and probe data are shared by the
batch. Output buffers, visible-group indices and raster queues scale with
camera count.
