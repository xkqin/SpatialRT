#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the runtime environment and build artifact identity for a variant."""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import (
    DEFAULT_SO,
    REPO_ROOT,
    VERIFIER_DIR,
    AscendSession,
    sha256_file,
    variant_metadata,
    write_json,
)


def read_first_existing(paths):
    for p in paths:
        try:
            pp = Path(p)
            if pp.exists():
                return str(pp), pp.read_text(encoding="utf-8", errors="replace")[:2000]
        except Exception:
            pass
    return None, None


def run_npu_smi():
    """Run npu-smi after sourcing CANN env (non-interactive shells do not load .bashrc)."""
    cmd = (
        "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; "
        "npu-smi info 2>&1"
    )
    try:
        out = subprocess.check_output(["bash", "-lc", cmd], text=True, stderr=subprocess.STDOUT)
        return out[:8000]
    except Exception as exc:
        return f"<npu-smi error: {exc}>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=VERIFIER_DIR / "results" / "env_check.json")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    meta = variant_metadata()
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "variant": meta["variant"],
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "repo_root": str(REPO_ROOT),
        "soc_version_env": os.environ.get("SOC_VERSION"),
        "ascend_toolkit_home": os.environ.get("ASCEND_TOOLKIT_HOME"),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "ascend_env": {k: v for k, v in os.environ.items() if "ASCEND" in k.upper() or "NPU" in k.upper() or "SOC" in k.upper()},
        "cann_version_file": read_first_existing([
            "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
            "/usr/local/Ascend/cann/version.cfg",
            "/usr/local/Ascend/cann-9.3.0/version.cfg",
            "/usr/local/Ascend/cann-9.2.1/version.cfg",
        ])[1],
        "so_path": str(args.so),
        "so_sha256": sha256_file(args.so) if args.so.exists() else None,
        "so_size_bytes": args.so.stat().st_size if args.so.exists() else None,
        "artifact_identity": meta,
        "npu_smi_head": run_npu_smi(),
    }

    try:
        import torch
        import torch_npu  # noqa: F401
        env["torch"] = torch.__version__
        env["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        try:
            env["torch_npu_device_count"] = int(torch.npu.device_count())
            env["torch_npu_available"] = bool(torch.npu.is_available())
        except Exception as exc:
            env["torch_npu_probe_error"] = repr(exc)
    except Exception as exc:
        env["torch_error"] = repr(exc)

    try:
        sess = AscendSession(so_path=args.so, device_id=args.device_id)
        env["soc_name"] = sess.rt.soc_name
        env["kernel_version"] = int(sess.rt.lib.spatialrt_ascend_kernel_version())
        free_b, total_b = sess.rt.mem_info()
        env["hbm_free_bytes"] = int(free_b)
        env["hbm_total_bytes"] = int(total_b)
    except Exception as exc:
        env["ascend_runtime_error"] = repr(exc)

    write_json(args.out, env)
    print(f"Wrote {args.out}")
    for k in ("variant", "soc_name", "kernel_version", "torch", "torch_npu", "so_sha256", "hbm_free_bytes", "hbm_total_bytes"):
        if k in env:
            print(f"  {k}: {env[k]}")


if __name__ == "__main__":
    main()
