#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the full SpatialRT Ascend verifier suite for one variant (on the POD).
# Usage: bash verifier/run_all.sh [baseline|current] [out_dir]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"
VARIANT="${1:-current}"
OUT="${2:-${HERE}/results/${VARIANT}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -d /usr/local/python3.12.13/bin ]]; then
  export PATH="/usr/local/python3.12.13/bin:${PATH}"
fi

export SPATIALRT_VARIANT="${VARIANT}"
VBUILD="${HERE}/build_${VARIANT}"
export LD_LIBRARY_PATH="${VBUILD}:${VBUILD}/lib:${LD_LIBRARY_PATH:-}"
export SPATIALRT_ASCEND_SO="${VBUILD}/libspatialrt_ascend910b.so"
PY="${PYTHON:-python3}"

FAILED=0
run_step() {
  local name="$1"; shift
  echo "=== [${VARIANT}] ${name} ==="
  if [[ "$1" == *.sh ]]; then
    bash "$@" 2>&1 | tee "${OUT}/${name}.log"
  else
    "${PY}" "$@" 2>&1 | tee "${OUT}/${name}.log"
  fi
  if [[ $? -eq 0 ]]; then
    echo "[ok] ${name}"
  else
    echo "[FAIL] ${name}"
    FAILED=1
  fi
}

echo "=== SpatialRT Ascend verifier variant=${VARIANT} -> ${OUT} ==="
run_step env_check       "${HERE}/run_env_check.py"       --out "${OUT}/env_check.json"
run_step smoke           "${HERE}/run_smoke.py"           --out "${OUT}/smoke.json"
run_step parity          "${HERE}/run_parity.py"          --out "${OUT}/parity.json"
run_step func_matrix     "${HERE}/run_func_matrix.py"     --out "${OUT}/func_matrix.json"
run_step generalization  "${HERE}/run_generalization.py"  --out "${OUT}/generalization.json"
run_step extended        "${HERE}/run_extended.py"        --out "${OUT}/extended.json"
run_step preview         "${HERE}/run_preview.py"         --out-dir "${OUT}/preview"
if [[ "${RUN_STABILITY:-1}" == "1" ]]; then
  STAB_EXTRA=()
  [[ "${NO_LARGE:-0}" == "1" ]] && STAB_EXTRA+=(--no-large)
  run_step stability "${HERE}/run_stability.py" --out "${OUT}/stability.json" "${STAB_EXTRA[@]}"
fi
PERF_EXTRA=()
[[ "${FULL_PERF:-0}" == "1" ]] && PERF_EXTRA+=(--full)
run_step perf            "${HERE}/run_perf.py"            --out "${OUT}/perf.json" "${PERF_EXTRA[@]}"
if [[ "${RUN_POOLED:-1}" == "1" ]]; then
  run_step pooled_bench "${HERE}/run_pooled_bench.py" --out "${OUT}/bench_b1024_pooled.json"
fi
if [[ "${SKIP_RL:-0}" != "1" ]]; then
  run_step rl_r0         "${HERE}/run_rl_r0.py"         --out "${OUT}/rl_r0_concurrency.json"
fi
if [[ -n "${ABLATION_CKPT:-}" ]]; then
  run_step ablation "${HERE}/author_align/run_ablation.py" --ckpt "${ABLATION_CKPT}" \
    --out "${OUT}/ablation_blind_shuffled.json" --so "${SPATIALRT_ASCEND_SO}"
fi
if [[ "${RUN_AUTHOR_ALIGN:-0}" == "1" ]]; then
  run_step author_align bash "${HERE}/author_align/run_all.sh" "${OUT}/author_align.json"
fi

echo "=== Verifier variant=${VARIANT} done (failed=${FAILED}). Results in ${OUT} ==="
exit "${FAILED}"
