# Architecture

SpatialRT splits every frame into the part of the world that never moves and the part that does.

1. **The static world** (buildings, rooms, terrain, lighting) is baked once into a **Scene Capsule**: a set of 360-degree RGB-D probes plus an exact 3D-ESDF. One read-only copy sits in GPU memory and every environment on the GPU reads it, so static scene memory stays O(1) in the number of environments. See [Scene Capsules](scene_capsules.md).
2. **What moves** (robot links, grasped objects, other agents) is posed each step from the simulator's link states, shaded, and depth-tested against the capsule inside the same kernels.

There is no scene graph, no draw call and no graphics API: the whole frame is computed by the CUDA operator **SplitSpace**.

## The SplitSpace operator

Source: [`src/spatialrt/_csrc/splitspace_kernels.cu`](../src/spatialrt/_csrc/splitspace_kernels.cu) (ABI in [`src/spatialrt/_csrc/splitspace_kernels.h`](../src/spatialrt/_csrc/splitspace_kernels.h)). Each step runs four kernels:

| Kernel | Grid × block | What it does |
| :--- | :--- | :--- |
| `k_build_cameras` | `(⌈N_cams/128⌉) × 128` | Builds the pinhole camera bases and maps multi-agent streams to their world (`world_idx = cam_idx / K`). |
| `k_project_and_shade_verts` | `(⌈V/128⌉, N_cams) × 128` | Moves the link vertices by their batched SE(3) poses `[N_worlds, L, 7]` and shades them (hemisphere, key and fill light, ACES tone mapping). |
| `k_bin_triangles` | `(⌈T/128⌉, N_cams) × 128` | Culls triangles outside the frustum or facing away and bins the rest into 16 × 16 screen tiles with `atomicAdd`. |
| `k_raster_lightfield_tiles` | `(num_tiles, N_cams) × (16, 16)` | Picks the three best visible probes per tile, intersects the view rays with their depth in five fixed-point steps, and z-buffers the dynamic triangles of the tile (`SharedTri[32]` in shared memory). |

`k_raster_tiles` is the G-buffer variant of the last kernel, used by `GBufferSplitSpaceSensor`.

## Code layout

```text
SpatialRT/
├── src/spatialrt/
│   ├── _csrc/             # packaged CUDA and Metal sources; the only native source copy
│   ├── sensors/
│   │   ├── config.py      # camera configuration and shared data
│   │   ├── geometry.py    # DynamicMeshRegistry
│   │   ├── transforms.py  # quaternion operations
│   │   ├── lightfield.py  # standalone CUDA sensor
│   │   ├── gbuffer.py     # CUDA G-buffer compositor
│   │   └── metal.py       # native Metal implementations
│   ├── ops/               # native compiler/loader and ESDFCollider
│   ├── baker/             # capsule bakers: meshes on any CUDA GPU
│   ├── world/             # SceneCapsule loader and checks, WorldMutator
│   └── cli.py             # spatialrt info | compile | inspect | smoke-test
├── scripts/
│   ├── examples/          # runnable examples; mujoco_demo.py is a demo-only MuJoCo bridge
│   └── benchmarks/        # throughput and 3D-ESDF benchmarks
├── tests/
└── docs/
```

At runtime `spatialrt.ops.compiler` looks for a prebuilt library in `spatialrt/_bin/` first, then for a cached build in `$SPATIALRT_CACHE_DIR`, and otherwise compiles the packaged `spatialrt/_csrc/splitspace_kernels.cu` with `nvcc` for the GPU in use. Editable installs and wheels use the same native source path, so packaging no longer copies sources between directories.
