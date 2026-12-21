# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analytic geometry tests. No external capsule, simulator or models required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from spatialrt import SplitSpaceCameraCfg, StaticMeshSensor, pack_static_mesh


class StaticMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mesh = Path(tmp.name) / "mesh.npz"
        self.cap = Path(tmp.name) / "probe.npz"
        self.cfg = SplitSpaceCameraCfg(
            self.cap, width=97, height=65, fov_deg=90, offset_pos=(0, 0, 0), convention="opengl"
        )
        self.v = np.array([[-6, -6, -2], [6, -6, -2], [6, 6, -2], [-6, 6, -2]], dtype=np.float32)
        self.f = np.array([[0, 1, 2], [3, 2, 0]])
        np.savez(
            self.cap,
            probes_pos_m=np.zeros((1, 3)),
            probes_rad_m=np.full((1, 6, 7, 7), 3.0),
            probes_rgb_u8=np.full((1, 6, 7, 7, 3), [255, 128, 0], dtype=np.uint8),
        )

    def test_pack_preserves_geometry_and_bounds(self):
        faces = np.tile(self.f, (65, 1))
        pack_static_mesh(self.mesh, self.v, faces)
        with np.load(self.mesh) as z:
            triangles = z["v"][z["f"]]
            self.assertEqual(z["boxes"].shape, (2, 6))
            np.testing.assert_array_equal(
                np.sort(triangles.reshape(-1, 9), axis=0), np.sort(self.v[faces].reshape(-1, 9), axis=0)
            )
            for group, box in enumerate(z["boxes"]):
                self.assertTrue(
                    (np.abs(triangles[group * 128 : (group + 1) * 128] - box[:3]) <= box[3:]).all()
                )

    def test_invalid_inputs(self):
        for f in ([[0, 1, 4]], [[-1, 0, 1]], [[0.5, 1, 2]], []):
            with self.assertRaises(ValueError):
                pack_static_mesh(self.mesh, self.v, f)
        with self.assertRaises(ValueError):
            StaticMeshSensor(self.cfg, 1, "cpu", mesh_path=self.mesh)
        self.cfg.max_depth_m = 0
        with self.assertRaises(ValueError):
            StaticMeshSensor(self.cfg, 1, mesh_path=self.mesh)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_plane_and_broadcast_origin(self):
        pack_static_mesh(self.mesh, self.v, self.f)
        self.cfg.offset_pos = (0.0, 0.0, -0.25)
        sensor = StaticMeshSensor(self.cfg, 2, mesh_path=self.mesh)
        pos = torch.tensor([[3.0, 0, 0], [3, 0, 0.5]], device="cuda")
        q = torch.tensor([[1.0, 0, 0, 0]], device="cuda")
        origin = torch.tensor([3.0, 0, 0], device="cuda")
        result = sensor.render_from_isaac_states(pos, q, origin)
        self.assertEqual(result.shape, (2, 65, 97, 4))
        self.assertEqual(result.dtype, torch.float16)
        expected = result.new_tensor([[1, 128 / 255, 0, 1.75], [1, 128 / 255, 0, 2.25]])
        torch.testing.assert_close(result, expected[:, None, None, :].expand_as(result))
        for o in (origin[None], origin.expand(2, 3)):
            torch.testing.assert_close(
                sensor.render_from_isaac_states(pos, q, o), expected[:, None, None, :].expand_as(result)
            )
        with self.assertRaises(ValueError):
            sensor.render_camera_poses(torch.zeros(3, 7, device="cuda"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_ros_and_miss(self):
        self.cfg.convention = "ros"
        pack_static_mesh(self.mesh, np.column_stack((-self.v[:, 2], -self.v[:, 0], self.v[:, 1])), self.f)
        sensor = StaticMeshSensor(self.cfg, 2, mesh_path=self.mesh)
        q = torch.tensor([[1.0, 0, 0, 0], [0.0, 0, 0, 1]], device="cuda")
        result = sensor.render_from_isaac_states(torch.zeros(1, 3, device="cuda"), q)
        self.assertTrue((result[0, :, :, 3] == 2).all())
        self.assertTrue((result[1, :, :, 3] == 0).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_foreground_survives_second_pass(self):
        # Large offscreen triangles fill the prepass. Last partial meshlet
        # holds a wall and a smaller triangle in front of it.
        v = np.vstack([self.v, self.v[:3] * 10 + [100, 0, 0], [[-1, -1, -1], [1, -1, -1], [0, 1, -1]]])
        f = np.vstack([np.tile([4, 5, 6], (65536, 1)), self.f, [7, 8, 9]])
        pack_static_mesh(self.mesh, v, f, device="cuda")
        sensor = StaticMeshSensor(self.cfg, 1, mesh_path=self.mesh)
        result = sensor.render_camera_poses(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]], device="cuda"))
        self.assertEqual(result[0, 32, 48, 3].item(), 1)
        self.assertEqual(result[0, 0, 0, 3].item(), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_scanline_clipping_matches_ray_intersections(self):
        # One vertex behind the eye forces a full-frame bounding rectangle.
        # The tilted foreground triangle must only cover part of the wall.
        tri = np.array([[-0.51, -0.73, -1.35], [0.83, -0.36, -1.1], [0.13, 0.82, 0.26]])
        pack_static_mesh(self.mesh, np.vstack((self.v, tri)), np.vstack((self.f, [4, 5, 6])))
        sensor = StaticMeshSensor(self.cfg, 1, mesh_path=self.mesh)
        actual = sensor.render_camera_poses(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]], device="cuda"))
        y, x = np.indices((65, 97))
        rays = np.stack(((x - 48) / 48.5, (32 - y) / 48.5, -np.ones_like(x)), axis=-1)
        # Solve origin + t * ray = sum(barycentric_i * vertex_i).
        weights = rays @ np.linalg.inv(tri)
        t = 1 / weights.sum(-1)
        expected = np.where((weights >= 0).all(-1), np.minimum(t, 2), 2)
        self.assertGreater((expected < 2).sum(), 100)
        self.assertGreater((expected == 2).sum(), 100)
        np.testing.assert_allclose(actual[0, ..., 3].float().cpu().numpy(), expected, atol=1e-3)
