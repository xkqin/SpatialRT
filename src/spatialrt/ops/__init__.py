# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native compiler and spatial operations; sensor APIs live in :mod:`spatialrt.sensors`."""

from __future__ import annotations

from typing import Any

_LAZY_OPS: dict[str, tuple[str, str]] = {
    "ensure_spatialrt_cuda_lib": (".compiler", "ensure_spatialrt_cuda_lib"),
    "ensure_spatialrt_metal_lib": (".compiler", "ensure_spatialrt_metal_lib"),
    "find_nvcc": (".compiler", "find_nvcc"),
    "get_runtime_diagnostics": (".compiler", "get_runtime_diagnostics"),
    "ESDFCollider": (".esdf", "ESDFCollider"),
}

__all__ = list(_LAZY_OPS)


def __getattr__(name: str) -> Any:
    if name in _LAZY_OPS:
        import importlib

        mod_name, attr_name = _LAZY_OPS[name]
        mod = importlib.import_module(mod_name, __package__)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
