<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>Photorealistic embodied interaction at a million FPS, without a graphics pipeline</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">Website</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">Paper</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">Documentation</a> &nbsp;&nbsp; 🚀&nbsp;<a href="docs/quickstart.md">Quickstart</a> &nbsp;&nbsp; 🧩&nbsp;<a href="docs/adapters.md">Simulator Adapters</a> &nbsp;&nbsp; 🧪&nbsp;<a href="scripts/examples/README.md">Examples</a> &nbsp;&nbsp; 🌏&nbsp;<a href="README_zh.md">简体中文</a>
</p>

## 🔥 Latest news

- [2026/12] 🤗 **Paper page on Hugging Face:** [huggingface.co/papers/2612.14607](https://huggingface.co/papers/2612.14607).
- [2026/12] 📄 **Paper on arXiv:** [*SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation*](https://arxiv.org/abs/2612.14607).
- [2026/12] 🌐 **Project website:** [https://www.spatialrt.com/](https://www.spatialrt.com/), with the docs and a technical blog.
- [2026/12] 🎉 **SpatialRT is open source, first release v0.1.0:** the pure-CUDA SplitSpace operator, Scene Capsule bakers, 3D-ESDF tools.
- [2026/12] ⚡ Static scenes now render up to 65,535 environments in a single kernel launch, without slicing the batch.

## 💡 Overview

SpatialRT turns the physics state of thousands of parallel worlds into photorealistic RGB-D for embodied reinforcement learning, on one GPU, without Vulkan, OpenGL or RT cores.

Physics engines already step thousands of worlds on one GPU; the cameras are what hold training back. Graphics pipelines copy the scene for every environment, and they do not start at all on datacenter GPUs without RT cores (A100, A800, H100, H800). SpatialRT has no graphics pipeline. Its operator, **SplitSpace**, bakes the static world once into a Scene Capsule that every environment shares, and draws the robots, objects and other agents on top of it in the same CUDA kernels.

## ✨ Highlights

- ⚙️ **No graphics pipeline.** Pure CUDA C++. Runs on datacenter GPUs without RT cores as well as on RTX cards (NVIDIA, `sm_80` and newer).
- 🌍 **One scene, every world.** A read-only Scene Capsule, baked in 2 to 6 seconds, is shared by all environments on the GPU.
- 📈 **Scale.** Up to 65,535 concurrent worlds on one GPU (40,960 articulated 256×256 robot worlds on one A800; 1.01M FPS peak on one RTX 4090); 893K FPS on 48 A800 GPUs at 97.4% weak scaling.
- 🔌 **Tensor in, RGB-D out.** Feed camera and link poses from any physics engine as tensors. FP16 RGB-D stays in GPU memory.
- 🤖 **Many agents.** K agents per world see one another; N worlds render in one batch.
- 🧭 **Spatial tools.** Exact-EDT 3D-ESDF clearance and swept-ray collision; `WorldMutator` adds obstacles, closes doors and moves furniture, then rolls back deterministically.

## 🧩 Supported simulators

| Simulator | Entry point |
| :--- | :--- |
| 🦿 MuJoCo / MJX (demo) | [`scripts/examples/mujoco_demo.py`](scripts/examples/mujoco_demo.py) |
| 🧱 Any physics engine that gives link poses as a tensor | `SplitSpaceSensor` |

Options and launch flags for each are in [Simulator Adapters](docs/adapters.md).

## 📦 Install

```bash
uv pip install spatialrt
spatialrt info                        # GPUs and nvcc
spatialrt smoke-test --num-envs 1024  # bake a demo scene, render 1,024 worlds, print FPS
```

For development, clone the repository and run `uv sync`; commands can then use `uv run spatialrt ...`.

The kernels compile for your GPU on first use. For clusters without `nvcc`, see the CMake instructions in [Installation](docs/installation.md).

## 🔌 One line in an existing MuJoCo task

`attach_spatialrt_to_mujoco` (a demo-only bridge in [`scripts/examples/mujoco_demo.py`](scripts/examples/mujoco_demo.py)) reads the dynamic geoms from `mjModel` and renders batched RGB-D from `mjData.xpos / mjData.xquat`, with no OpenGL or EGL context:

```python
import mujoco
from scripts.examples.mujoco_demo import attach_spatialrt_to_mujoco
from spatialrt import build_demo_arena_capsule

mj_model = mujoco.MjModel.from_xml_path("franka_tabletop.xml")
mj_datas = [mujoco.MjData(mj_model) for _ in range(256)]
for d in mj_datas:
    mujoco.mj_forward(mj_model, d)

capsule_path = build_demo_arena_capsule("/tmp/mujoco_arena.npz")
bridge = attach_spatialrt_to_mujoco(mj_model, capsule_path=capsule_path, num_envs=256, width=128, height=128)

rgbd_batch = bridge.render_mjdata_batch(mj_datas)  # [256, 128, 128, 4] FP16 RGB-D on CUDA
```

## 📚 Documentation

- 🛠️ [Installation](docs/installation.md)
- 🚀 [Quickstart](docs/quickstart.md)
- 🧩 [Simulator Adapters](docs/adapters.md)
- 🧊 [Scene Capsules](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [Architecture](docs/architecture.md)
- 🧪 [Examples](scripts/examples/README.md)

## 🤝 Contributing

🙌 New scene bakers, benchmarks and fixes are all welcome, and so are ports of SplitSpace to other GPUs (AMD, Intel, Apple silicon, China-made accelerators). Please open a pull request with a description of the change and its verification.

🐛 Questions and bug reports go to [GitHub Issues](https://github.com/xkqin/SpatialRT/issues).

## 📝 Citation

If SpatialRT helps your research, please cite:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[Apache License 2.0](LICENSE)
