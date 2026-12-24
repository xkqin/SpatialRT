# SpatialRT on MetaX MACA

Use Linux with the MACA SDK (including cu-bridge) and Python 3.10+.
GPU tests and benchmarks also require a MACA-enabled PyTorch environment with
SpatialRT dependencies, NumPy and Pillow.

Run from the repository root. Set MACA_PATH if the SDK is outside /opt/maca.

```bash
bash metax/build.sh
bash metax/run.sh -m unittest discover -s ../tests -p test_loader.py -v
bash metax/run.sh -m unittest discover -s ../tests -v
bash metax/run.sh -m metax.benchmarks.validate_modeb --out "$PWD/outputs/metax/modeb"
```

The build compiles the shared CUDA source directly with
`-DSPATIALRT_USE_MACA=1 -Imetax/csrc` (paths relative to the repository root).
Only this build uses pointer-valued texture handles and 32-lane voting groups
on 64-lane warps. With the flag omitted, the original CUDA casts and warp
votes remain in place. Probe search and depth selection are unchanged.

The launcher runs Python from metax/build. Use absolute paths for external
scripts and data. The standard SpatialRT loader finds the shared library in
the private package's _bin directory. No installation or global loader change
is required. Rebuild after changing the Python package, kernel, compatibility header or SDK.
The loader test simulates device discovery. Run the GPU tests separately to
verify rendering on the target device.
