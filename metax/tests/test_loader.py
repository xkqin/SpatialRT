# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the real MACA library with simulated device discovery and no GPU."""
import ctypes
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spatialrt.ops import compiler


class TestMetaXLoader(unittest.TestCase):
    def test_prebuilt_library(self):
        package = Path(__file__).resolve().parents[1] / "build/spatialrt"
        self.assertEqual(compiler.PKG_DIR, package)
        expected = package / "_bin/libspatialrt_cuda.so"
        cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=lambda dev: (8, 0))
        torch = SimpleNamespace(device=str, cuda=cuda)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=torch), \
                patch.object(tempfile, "gettempdir", return_value=tmp), \
                patch.object(compiler, "find_nvcc", side_effect=AssertionError("Unexpected JIT")):
            path = compiler.ensure_spatialrt_cuda_lib()
            self.assertEqual(path.read_bytes(), expected.read_bytes())
            lib = ctypes.CDLL(str(path))
            self.assertTrue(lib.spatialrt_cuda_create_rgb_texture)
            self.assertTrue(lib.spatialrt_cuda_create_probe_tex_array)
