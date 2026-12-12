# Architecture

SpatialRT splits every frame into the part of the world that never moves and the part that does.

1. **The static world** (buildings, rooms, terrain, lighting) is baked once into a **Scene Capsule**: a set of 360-degree RGB-D probes plus an exact 3D-ESDF. One read-only copy sits in GPU memory and every environment on the GPU reads it, so static scene memory stays O(1) in the number of environments. See [Scene Capsules](scene_capsules.md).
2. **What moves** (robot links, grasped objects, other agents) is posed each step from the simulator's link states, shaded, and depth-tested against the capsule inside the same kernels.

There is no scene graph, no draw call and no graphics API: the whole frame is computed by the CUDA operator **SplitSpace**.

## The SplitSpace operator

Source: [`csrc/splitspace_kernels.cu`](../csrc/splitspace_kernels.cu) (ABI in [`csrc/splitspace_kernels.h`](../csrc/splitspace_kernels.h)). Each step runs four kernels:

| Kernel | Grid × block | What it does |
| :--- | :--- | :--- |
| `k_build_cameras` | `(⌈N_cams/128⌉) × 128` | Builds the pinhole camera bases and maps multi-agent streams to their world (`world_idx = cam_idx / K`). |
| `k_project_and_shade_verts` | `(⌈V/128⌉, N_cams) × 128` | Moves the link vertices by their batched SE(3) poses `[N_worlds, L, 7]` and shades them (hemisphere, key and fill light, ACES tone mapping). |
| `k_bin_triangles` | `(⌈T/128⌉, N_cams) × 128` | Culls triangles outside the frustum or facing away and bins the rest into 16 × 16 screen tiles with `atomicAdd`. |
| `k_raster_lightfield_tiles` | `(num_tile_groups, N_cams) × (16, 16)` | Picks the three best visible probes once per camera tile group, intersects the view rays with their depth in up to five fixed-point steps with exact stationary-point early exit, and z-buffers dynamic triangles (`SharedTri[32]` only in the dynamic specialization). Tile grouping adapts to camera count and resolution to preserve occupancy. |

`k_raster_tiles` is the G-buffer variant of the last kernel, used by `GBufferSplitSpaceSensor`. Light-field RGB sampling uses a shared CUDA RGBA8 texture with hardware bilinear filtering when the capsule layout is supported; depth remains manually filtered with the discontinuity gate, and unsupported layouts use the original global-memory RGB sampler.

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
