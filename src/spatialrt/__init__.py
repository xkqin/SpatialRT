# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation.

Top-level Python package exports. Uses PEP-562 lazy module resolution for GPU/torch submodules
so `import spatialrt` and `spatialrt.__version__` work cleanly even on CPU-only login nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from .baker.mesh_baker import (
        bake_capsule_from_mesh_gpu,
        build_demo_arena_capsule,
        load_obj_or_stl_mesh,
        load_urdf_dynamic_links,
    )
    from .ops.compiler import ensure_spatialrt_cuda_lib, ensure_spatialrt_metal_lib, get_runtime_diagnostics
    from .ops.esdf import ESDFCollider
    from .sensors import (
        DynamicMeshRegistry,
        GBufferSplitSpaceSensor,
        MetalGBufferSplitSpaceSensor,
        MetalSplitSpaceSensor,
        SplitSpaceCameraCfg,
        SplitSpaceSensor,
    )
    from .world.capsule import SceneCapsule
    from .world.mutator import WorldMutator

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core CUDA operators & ESDF
    "ensure_spatialrt_cuda_lib": (".ops.compiler", "ensure_spatialrt_cuda_lib"),
    "ensure_spatialrt_metal_lib": (".ops.compiler", "ensure_spatialrt_metal_lib"),
    "get_runtime_diagnostics": (".ops.compiler", "get_runtime_diagnostics"),
    "ESDFCollider": (".ops.esdf", "ESDFCollider"),
    "DynamicMeshRegistry": (".sensors", "DynamicMeshRegistry"),
    "SplitSpaceCameraCfg": (".sensors", "SplitSpaceCameraCfg"),
    "SplitSpaceSensor": (".sensors", "SplitSpaceSensor"),
    "GBufferSplitSpaceSensor": (".sensors", "GBufferSplitSpaceSensor"),
    "MetalSplitSpaceSensor": (".sensors", "MetalSplitSpaceSensor"),
    "MetalGBufferSplitSpaceSensor": (".sensors", "MetalGBufferSplitSpaceSensor"),
    # Scene Capsules & WorldMutator
    "SceneCapsule": (".world.capsule", "SceneCapsule"),
    "WorldMutator": (".world.mutator", "WorldMutator"),
    # Non-RTX GPU Bakers
    "load_obj_or_stl_mesh": (".baker.mesh_baker", "load_obj_or_stl_mesh"),
    "load_urdf_dynamic_links": (".baker.mesh_baker", "load_urdf_dynamic_links"),
    "bake_capsule_from_mesh_gpu": (".baker.mesh_baker", "bake_capsule_from_mesh_gpu"),
    "build_demo_arena_capsule": (".baker.mesh_baker", "build_demo_arena_capsule"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __package__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
