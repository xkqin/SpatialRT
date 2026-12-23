# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast Mode-B batch isolation regression. See metax.benchmarks.validate_modeb for B1024."""

import unittest

import torch

from spatialrt import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor


@unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA-compatible GPU")
class TestModeBBatch(unittest.TestCase):
    def test_pose_isolation_and_split(self):
        mesh = DynamicMeshRegistry()
        mesh.add_box_link((0.4, 0.4, 0.4), roughness=-1)
        scene = {
            "probes_pos": torch.zeros((1, 3), device="cuda"),
            "probes_rgb": torch.full((1, 6, 32, 32, 3), 64, dtype=torch.uint8, device="cuda"),
            "probes_rad": torch.full((1, 6, 32, 32), 400.0, device="cuda"),
        }
        sensor = SplitSpaceSensor(
            SplitSpaceCameraCfg(capsule_path="", width=80, height=60),
            8, dynamic_meshes=mesh, shared_scene_tensors=scene,
        )
        cams = torch.zeros((8, 6), device="cuda")
        poses = torch.zeros((8, 1, 7), device="cuda")
        poses[:, 0, 0] = 100 + torch.arange(8, device="cuda") * 10
        poses[:, 0, 6] = 1
        # render_raw_cuda returns a view of reusable storage.
        full = sensor.render_raw_cuda(cams, poses).clone()
        self.assertTrue(torch.isfinite(full).all())
        self.assertTrue((full[1:, 30, 40, 3] > full[:-1, 30, 40, 3]).all())
        for i in range(0, 8, 2):
            part = sensor.render_raw_cuda(cams[i : i + 2], poses[i : i + 2])
            self.assertTrue(torch.equal(full[i : i + 2], part))
        poses[3, 0, 1] = 100
        moved = sensor.render_raw_cuda(cams, poses)
        self.assertFalse(torch.equal(full[3], moved[3]))
        self.assertTrue(torch.equal(full[:3], moved[:3]))
        self.assertTrue(torch.equal(full[4:], moved[4:]))
