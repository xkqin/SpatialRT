<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>无需图形管线、百万帧级的逼真具身交互引擎</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">网站</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">论文</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">文档</a> &nbsp;&nbsp; 🚀&nbsp;<a href="docs/quickstart.md">快速上手</a> &nbsp;&nbsp; 🧩&nbsp;<a href="docs/adapters.md">仿真器适配</a> &nbsp;&nbsp; 🧪&nbsp;<a href="scripts/examples/README.md">示例</a> &nbsp;&nbsp; 🌍&nbsp;<a href="README.md">English</a>
</p>

## 🔥 最新动态

- [2026/12] 🤗 **Hugging Face 论文页：** [huggingface.co/papers/2612.14607](https://huggingface.co/papers/2612.14607)。
- [2026/12] 📄 **论文已上线 arXiv：** [*SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation*](https://arxiv.org/abs/2612.14607)。
- [2026/12] 🌐 **项目网站：** [https://www.spatialrt.com/](https://www.spatialrt.com/)，含文档和技术博客。
- [2026/12] 🎉 **SpatialRT 开源，首个版本 v0.1.0：** 纯 CUDA 的 SplitSpace 算子、场景胶囊烘焙器和 3D-ESDF 工具。
- [2026/12] ⚡ 静态场景现在一次 kernel 启动就能渲染最多 65,535 个环境，不用把批次切开。

## 💡 概述

SpatialRT 把成千上万个并行世界的物理状态直接变成逼真的 RGB-D 画面，供具身强化学习使用：一张 GPU 就够，不需要 Vulkan、OpenGL，也不需要 RT Core。

物理引擎早已能在一张 GPU 上同时推进成千上万个世界，拖慢训练的是相机。图形管线要给每个环境复制一份场景，而且在没有 RT Core 的数据中心卡（A100、A800、H100、H800）上根本起不来。SpatialRT 不用图形管线：它的算子 **SplitSpace** 把静态世界一次烘焙成所有环境共享的场景胶囊，再在同一组 CUDA kernel 里把机器人、物体和其他智能体画上去。

## ✨ 亮点

- ⚙️ **没有图形管线。** 纯 CUDA C++，没有 RT Core 的数据中心卡和 RTX 卡都能跑（NVIDIA，`sm_80` 及以上）。
- 🌍 **一个场景，所有世界共用。** 只读的场景胶囊烘焙只要 2 到 6 秒，整张卡上所有环境共享。
- 📈 **规模。** 单卡最高 65,535 个并发世界（单张 A800 支持 40,960 个 256×256 关节机器人并发世界；单张 RTX 4090 峰值超 100 万 FPS）；48 张 A800 合计 89.3 万 FPS，弱扩展效率 97.4%。
- 🔌 **张量进，RGB-D 出。** 任何物理引擎的相机位姿和连杆位姿都以张量喂入，FP16 RGB-D 一直留在显存里。
- 🤖 **多智能体。** 每个世界 K 个智能体互相可见，N 个世界一批算完。
- 🧭 **空间工具。** Exact-EDT 3D-ESDF 净空查询与扫掠射线碰撞；`WorldMutator` 能加障碍、关门、挪家具，再确定性地回滚。

## 🧩 支持的仿真器

| 仿真器 | 入口 |
| :--- | :--- |
| 🦿 MuJoCo / MJX（演示） | [`scripts/examples/mujoco_demo.py`](scripts/examples/mujoco_demo.py) |
| 🧱 其他任何能以张量给出连杆位姿的物理引擎 | `SplitSpaceSensor` |

各自的参数和启动选项见[仿真器适配](docs/adapters.md)。

## 📦 安装

```bash
uv pip install spatialrt
spatialrt info                        # 查看 GPU 和 nvcc
spatialrt smoke-test --num-envs 1024  # 烘焙示例场景，渲染 1,024 个世界并测速
```

开发时先克隆仓库并运行 `uv sync`，之后可通过 `uv run spatialrt ...` 执行命令。

CUDA kernel 在第一次调用时按你的 GPU 自动编译。集群节点没有 `nvcc` 时的 CMake 构建方法见[安装](docs/installation.md)。

## 🔌 一行接入现有 MuJoCo 任务

`attach_spatialrt_to_mujoco`（演示专用桥接，位于 [`scripts/examples/mujoco_demo.py`](scripts/examples/mujoco_demo.py)）直接从 `mjModel` 读取动态几何体，用 `mjData.xpos / mjData.xquat` 批量渲染 RGB-D，不需要 OpenGL 或 EGL 上下文：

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

## 📚 文档

- 🛠️ [安装](docs/installation.md)
- 🚀 [快速上手](docs/quickstart.md)
- 🧩 [仿真器适配](docs/adapters.md)
- 🧊 [场景胶囊](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [架构](docs/architecture.md)
- 🧪 [示例](scripts/examples/README.md)

## 🤝 参与贡献

🙌 欢迎新的场景烘焙器、测速脚本和修复，也欢迎把 SplitSpace 移植到其他 GPU（AMD、Intel、Apple 芯片、国产加速卡）。提交 Pull Request 时请说明改动内容和验证方式。

🐛 问题和 bug 请提 [GitHub Issues](https://github.com/xkqin/SpatialRT/issues)。

## 📝 引用

如果 SpatialRT 对你的研究有帮助，欢迎引用：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可证

[Apache License 2.0](LICENSE)
