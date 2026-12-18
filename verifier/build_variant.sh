#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Isolated clean build of one SpatialRT Ascend variant:
#   baseline : verifier/baseline/csrc_baseline/ + spatialrt_ascend_baseline.py
#   current  : ascend_npu/csrc/ + ascend_npu/spatialrt_ascend.py
# Outputs to verifier/build_<variant>/{libspatialrt_ascend910b.so, lib/*.so,
#   spatialrt_ascend.py, build_receipt.json}. Must run on the Ascend host/POD.
#
# Usage: bash verifier/build_variant.sh [baseline|current]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"
VARIANT="${1:-current}"
SOC_VERSION="${SOC_VERSION:-Ascend910B2}"

case "${VARIANT}" in
  baseline)
    SRC_CSRC="${REPO_ROOT}/verifier/baseline/csrc_baseline"
    SRC_PY="${REPO_ROOT}/verifier/baseline/spatialrt_ascend_baseline.py"
    ;;
  current)
    SRC_CSRC="${REPO_ROOT}/ascend_npu/csrc"
    SRC_PY="${REPO_ROOT}/ascend_npu/spatialrt_ascend.py"
    ;;
  *)
    echo "usage: $0 [baseline|current]" >&2
    exit 2
    ;;
esac

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -d /usr/local/python3.12.13/bin ]]; then
  export PATH="/usr/local/python3.12.13/bin:${PATH}"
fi

DEST="${HERE}/build_${VARIANT}"
WORK="${TMPDIR:-/tmp}/spatialrt_${VARIANT}_build_$$"
LOG="${DEST}/build.log"
mkdir -p "${DEST}"
rm -rf "${WORK}"
trap 'rm -rf "${WORK}"' EXIT

echo "[build_variant] variant=${VARIANT} soc=${SOC_VERSION} work=${WORK}" | tee "${LOG}"
mkdir -p "${WORK}/csrc"
cp "${REPO_ROOT}/ascend_npu/CMakeLists.txt" "${WORK}/CMakeLists.txt"
cp -a "${SRC_CSRC}/." "${WORK}/csrc/"

cd "${WORK}"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC_VERSION}" >>"${LOG}" 2>&1
cmake --build build -j1 >>"${LOG}" 2>&1

rm -rf "${DEST}/lib"
mkdir -p "${DEST}/lib"
cp -f "${WORK}/build/libspatialrt_ascend910b.so" "${DEST}/libspatialrt_ascend910b.so"
cp -f "${WORK}/build/lib/"*.so "${DEST}/lib/"
cp -f "${SRC_PY}" "${DEST}/spatialrt_ascend.py"

# Record receipt (identity + build flags + source/artifact hashes).
python3 - "${VARIANT}" "${DEST}" "${WORK}" "${SRC_CSRC}" "${SRC_PY}" "${SOC_VERSION}" "${LOG}" <<'PY'
import hashlib, json, os, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

variant, dest, work, src_csrc, src_py, soc, log = sys.argv[1:]
dest = Path(dest); work = Path(work)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as exc:
        return f"<error: {exc}>"

src_hashes = {}
for d in (Path(src_csrc),):
    for p in sorted(d.rglob("*")):
        if p.is_file():
            src_hashes[str(p.relative_to(d))] = sha(p)

flags_make = work / "build" / "CMakeFiles" / "spatialrt_ascend910b.dir" / "flags.make"
flags = flags_make.read_text(errors="replace") if flags_make.exists() else ""
receipt = {
    "variant": variant,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "soc_version": soc,
    "cmake_build_type": "Release",
    "flags_contains_O3": "-O3" in flags,
    "flags_contains_DNDEBUG": "DNDEBUG" in flags or "-DNDEBUG" in flags,
    "cxx_flags": flags.strip()[:2000],
    "source_csrc": str(Path(src_csrc).resolve()),
    "source_csrc_sha256": src_hashes,
    "source_py": str(Path(src_py).resolve()),
    "source_py_sha256": sha(src_py),
    "artifacts": {
        "host_so_sha256": sha(dest / "libspatialrt_ascend910b.so"),
        "lf_so_sha256": sha(dest / "lib" / "libspatialrt_ascend910b_lf.so"),
        "gb_so_sha256": sha(dest / "lib" / "libspatialrt_ascend910b_gb.so"),
        "py_sha256": sha(dest / "spatialrt_ascend.py"),
    },
    "git_head": run(["git", "-c", "safe.directory=*", "rev-parse", "HEAD"]) if (Path.cwd()).exists() else None,
    "cann": {
        "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH"),
        "version_cfg": (Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg").read_text(errors="replace")[:1000]
                        if Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg").exists() else None),
    },
    "build_log_tail": "\n".join(Path(log).read_text(errors="replace").splitlines()[-40:]),
}
# git_head should be resolved against repo root (WORK is not a git repo)
try:
    receipt["git_head"] = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=str(dest.parent.parent),
        text=True, stderr=subprocess.DEVNULL).strip()
except Exception:
    pass
(dest / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt["artifacts"], indent=2))
PY

echo "[build_variant] done -> ${DEST}"
ls -lh "${DEST}/libspatialrt_ascend910b.so" "${DEST}/lib/"*.so
