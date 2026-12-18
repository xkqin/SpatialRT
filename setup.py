# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpatialRT setup script.

Supports two installation modes:
  1. Default instant install (`pip install -e .`):
     `csrc/` holds the only copy of the kernel source. Editable installs read it in place;
     wheels get a copy in `spatialrt/_csrc/` at build time (`BuildPyWithKernels` below).
     `spatialrt.ops.compiler` compiles a GPU-exact binary (`sm_80`,
     `sm_86`, `sm_89`, `sm_90`, ...) on first launch in ~1.5s and caches it in
     `$SPATIALRT_CACHE_DIR` (zero PyTorch C++ ABI version mismatch across clusters!).
  2. Ahead-of-time PyTorch C++/CUDAExtension build (`SPATIALRT_BUILD_CUDA_EXT=1 pip install -e . --no-build-isolation`):
     Compiles `spatialrt._C` (`csrc/torch_bindings.cpp` + `csrc/splitspace_kernels.cu`)
     ahead of time for air-gapped compute nodes without `nvcc` at runtime.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

ROOT_DIR = Path(__file__).resolve().parent
KERNEL_SOURCES = (
    "splitspace_kernels.cu",
    "splitspace_kernels.h",
    "static_mesh.cuh",
    "splitspace_kernels.metal",
    "splitspace_metal.h",
    "splitspace_metal.mm",
)


class BuildPyWithKernels(build_py):
    """Copies CUDA and Metal sources into the built package (`spatialrt/_csrc/`)."""

    def run(self) -> None:
        super().run()
        dst = Path(self.build_lib) / "spatialrt" / "_csrc"
        dst.mkdir(parents=True, exist_ok=True)
        for name in KERNEL_SOURCES:
            shutil.copy2(ROOT_DIR / "csrc" / name, dst / name)


def get_version() -> str:
    ver_file = ROOT_DIR / "spatialrt" / "version.py"
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', ver_file.read_text(encoding="utf-8"), re.M)
    if not match:
        raise RuntimeError("Unable to find __version__ in spatialrt/version.py")
    return match.group(1)


def get_ext_modules():
    if os.environ.get("SPATIALRT_BUILD_CUDA_EXT", "0") != "1":
        return [], {}

    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0;8.6;8.9;9.0")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

    nvcc_flags = ["-O3", "--use_fast_math"]
    cxx_flags = ["-O3", "-std=c++17"] if os.name != "nt" else ["/O2", "/std:c++17"]

    ext = CUDAExtension(
        name="spatialrt._C",
        sources=[
            "csrc/torch_bindings.cpp",
            "csrc/splitspace_kernels.cu",
        ],
        include_dirs=[str(ROOT_DIR / "csrc")],
        define_macros=[("SPATIALRT_EXPORTS", "1")],
        extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
    )
    return [ext], {"build_ext": BuildExtension}


ext_modules, cmdclass = get_ext_modules()
cmdclass["build_py"] = BuildPyWithKernels

setup(
    name="spatialrt",
    version=get_version(),
    packages=find_packages(include=["spatialrt", "spatialrt.*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
