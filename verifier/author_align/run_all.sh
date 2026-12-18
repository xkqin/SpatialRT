#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# P4: author-aligned 4 regimes x 3 seeds x 900 steps + 5 eval suites + AIC||AIV overlap.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
VARIANT="${SPATIALRT_VARIANT:-current}"
VB="${REPO_ROOT}/verifier/build_${VARIANT}"
if [[ -f "${VB}/libspatialrt_ascend910b.so" ]]; then
  export LD_LIBRARY_PATH="${VB}:${VB}/lib:${LD_LIBRARY_PATH:-}"
  export SPATIALRT_ASCEND_SO="${SPATIALRT_ASCEND_SO:-${VB}/libspatialrt_ascend910b.so}"
else
  export LD_LIBRARY_PATH="${REPO_ROOT}/ascend_npu/build:${REPO_ROOT}/ascend_npu/build/lib:${LD_LIBRARY_PATH:-}"
  export SPATIALRT_ASCEND_SO="${SPATIALRT_ASCEND_SO:-${REPO_ROOT}/ascend_npu/build/libspatialrt_ascend910b.so}"
fi
CAP="${CAPSULE:-${REPO_ROOT}/verifier/assets/spatialrt_vdr_ablation_arena_fr160.npz}"
OUT="${1:-${REPO_ROOT}/verifier/results/author_align_p4_full_900.json}"
CKPT_DIR="${CKPT_DIR:-$(dirname "${OUT}")/ckpts_${VARIANT}}"

python3 "${HERE}/exp_pixel_e2e_ascend.py" \
  --device npu:0 --num-envs 256 --train-steps 900 --seeds 0 1 2 \
  --regimes no_dr photo_2d_only geom_mat_3d_only full_spatialrt_dr \
  --suites in_domain ood_appearance ood_camera_geom ood_sensor_rgbd ood_full_sim2real \
  --capsule "${CAP}" --ckpt-dir "${CKPT_DIR}" --out-json "${OUT}"

python3 "${HERE}/bench_overlap.py" --out "$(dirname "${OUT}")/author_align_overlap.json"
