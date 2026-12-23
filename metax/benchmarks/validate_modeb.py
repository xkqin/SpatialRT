# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA Mode-B hardware checks. Run with python -m metax.benchmarks.validate_modeb."""

import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from spatialrt import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor


def make_proxy():
    """Match the centimeter-space box chain in SpatialRT PR #7, bench_rocm_hip_modeb.py."""
    registry = DynamicMeshRegistry()
    corners = np.array(list(itertools.product((-8, 8), repeat=3)), dtype=np.float32)
    faces = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ])
    poses = np.zeros((1024, 12, 7), np.float32)
    for i in range(12):
        # Registry expects right-handed meters and reverses triangle winding.
        registry.add_link_mesh(
            (corners + [18 * i, 0, 0]) * [0.01, -0.01, 0.01],
            faces[:, [0, 2, 1]], color_rgb=(0.85, 0.25, 0.12), roughness=-1,
            vertex_normals_m=np.tile([1, 0, 0], (8, 1)), color_space="srgb",
        )
        half = 0.04 * math.sin(0.35 * i)
        poses[:, i, 0] = i * 0.5
        poses[:, i, 5:] = math.sin(half), math.cos(half)
    cams = np.zeros((1024, 6), np.float32)
    cams[:, [0, 2, 4]] = -40, 10, 8
    cams[:, 1] = (np.arange(1024) % 31).astype(np.float32) * 0.05
    shape = (16, 6, 192, 192)
    rgb = (np.arange(math.prod(shape) * 3, dtype=np.int32) % 191 + 32).astype(np.uint8)
    scene = {
        "probes_pos": torch.zeros((16, 3), device="cuda"),
        "probes_rgb": torch.from_numpy(rgb.reshape(*shape, 3)).cuda(),
        "probes_rad": torch.full(shape, 220.0, device="cuda"),
    }
    return registry, scene, torch.from_numpy(cams).cuda(), torch.from_numpy(poses).cuda()


def preview(frame, directory):
    data = frame.float().cpu().numpy()
    depth = data[..., 3]
    if depth.min() <= 0 or np.ptp(depth) == 0:
        raise AssertionError("Expected positive depth with visible foreground")
    for name, pixels in (("rgb", data[..., :3]), ("depth", depth / depth.max())):
        image = Image.fromarray(np.rint(pixels.clip(0, 1) * 255).astype(np.uint8))
        image.save(directory / f"{name}.png")
        image.resize((4 * image.width, 4 * image.height), Image.Resampling.NEAREST).save(
            directory / f"{name}_x4.png"
        )
    return {
        key: dict(min=float(x.min()), mean=float(x.mean()), max=float(x.max()))
        for key, x in zip(("r", "g", "b", "depth_m"), data.transpose(2, 0, 1))
    }


def measure(render, count, reference=None):
    for _ in range(5):
        render()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    times, allocated = [], []
    for step in range(count):
        start.record()
        output = render()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        allocated.append(torch.cuda.memory_allocated())
        # The reference is a finite clone. Compare outside the timed region.
        if reference is not None and not torch.equal(output, reference):
            raise AssertionError(f"RGB-D changed at stability step {step + 1}")
    peak = torch.cuda.max_memory_allocated()
    if max(allocated) > before:
        raise AssertionError(f"Live tensor memory grew from {before} to {max(allocated)} bytes")
    if not torch.isfinite(output).all():
        raise AssertionError("Non-finite RGB-D output")
    return dict(samples_ms=times, allocated_bytes=before, peak_bytes=peak,
                max_growth_bytes=max(allocated) - before)


def check_case(proxy, width, height, batch, directory):
    registry, scene, cams, poses = proxy
    cfg = SplitSpaceCameraCfg(capsule_path="", width=width, height=height)
    sensor = SplitSpaceSensor(cfg, batch, dynamic_meshes=registry, shared_scene_tensors=scene)
    if (sensor.V, sensor.T, sensor.P, sensor.S) != (96, 144, 16, 192):
        raise AssertionError("Unexpected proxy dimensions")
    cams, poses = cams[:batch], poses[:batch]

    def render():
        return sensor.render_raw_cuda(cams, poses)

    result = measure(render, 20)
    if directory is None:
        return result
    full = render().clone()
    if not torch.isfinite(full).all():
        raise AssertionError("Non-finite reference output")
    result["stability"] = measure(render, 100, full)
    if full.shape != (batch, height, width, 4) or full.dtype != torch.float16:
        raise AssertionError("Expected FP16 NHWC RGB-D")
    if torch.equal(full[0], full[30]):
        raise AssertionError("Camera motion did not change the output")
    if batch == 1024:
        for i in range(0, batch, 256):
            part = sensor.render_raw_cuda(cams[i : i + 256], poses[i : i + 256])
            if not torch.equal(full[i : i + 256], part):
                raise AssertionError(f"Batch mismatch at offset {i}")
        result["split_equal"] = True
        directory.mkdir(parents=True, exist_ok=True)
        result["preview_stats"] = preview(full[0], directory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/c500/modeb"))
    parser.add_argument("--runs", type=int, default=3, help="Independent processes for pooled timing")
    parser.add_argument("--timing-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    # Each child exits before the next run so GPU workloads never overlap.
    repeats = []
    if not args.timing_only:
        for i in range(1, args.runs):
            path = args.out / f"timing_{i}"
            subprocess.run([
                sys.executable, "-m", "metax.benchmarks.validate_modeb",
                "--timing-only", "--out", str(path),
            ], check=True)
            repeats.append(json.loads((path / "results.json").read_text())["cases"])
    proxy = make_proxy()
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases={})
    for w, h, batch in [(128, 128, 256), (128, 128, 1024), (160, 120, 1024)]:
        key = f"{w}x{h}_b{batch}"
        case = check_case(proxy, w, h, batch, None if args.timing_only else args.out / key)
        report["cases"][key] = case
        for repeat in repeats:
            case["samples_ms"].extend(repeat[key]["samples_ms"])
        p5, median, p95 = np.percentile(case["samples_ms"], [5, 50, 95])
        case.update(p5_ms=p5, median_ms=median, p95_ms=p95, fps=batch * 1000 / median)
        print(key, median, case["fps"], flush=True)
    report["runs"] = len(repeats) + 1
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
