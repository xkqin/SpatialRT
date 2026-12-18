#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end before/after qualification pipeline for SpatialRT Ascend optimizations.
# Every run snapshots the candidate source, builds baseline + current from source,
# executes the complete author-aligned verification suite on both variants, runs
# before/after comparison gates, and writes a single PASS/FAIL/INCOMPLETE receipt.
#
# Usage:
#   bash verifier/pipeline.sh --tag opt7
#   bash verifier/pipeline.sh --tag opt7 --profile dev     # plumbing test only -> INCOMPLETE
#   bash verifier/pipeline.sh --tag opt7 --skip-build --resume
#
# Complete profile (default) runs all stages:
#   L0: build baseline/current, env_check, root unittest
#   L1: smoke, parity, func_matrix, functional_matrix, generalization, extended,
#       preview, stability (100 iters incl B8192), author_align ablation, ckpt parity
#   L2: perf canonical + light, pooled_60 (3 processes x 2 formats)
#   L3: RL R0 (3 runs median), author_align P4 (4 regimes x 3 seeds x 900 steps) + overlap
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"
cd "${REPO_ROOT}"

TAG=""
OUT_ROOT="${HERE}/results"
PROFILE="complete"
DEVICE_ID=0
SKIP_BUILD=0
RESUME=0
MAX_REGRESS_PCT=3.0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --device-id) DEVICE_ID="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --resume) RESUME=1; shift ;;
    --max-regress-pct) MAX_REGRESS_PCT="$2"; shift 2 ;;
    -h|--help) sed -n '1,40p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ "${PROFILE}" != "complete" && "${PROFILE}" != "dev" ]]; then
  echo "--profile must be complete|dev" >&2; exit 2
fi
if [[ -z "${TAG}" ]]; then TAG="$(date +%Y%m%d_%H%M%S)"; fi
RUN_DIR="${OUT_ROOT}/${TAG}"
mkdir -p "${RUN_DIR}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -d /usr/local/python3.12.13/bin ]]; then
  export PATH="/usr/local/python3.12.13/bin:${PATH}"
fi
PY="${PYTHON:-python3}"
BASE_LD="${LD_LIBRARY_PATH:-}"

echo "=== SpatialRT qualification pipeline tag=${TAG} profile=${PROFILE} -> ${RUN_DIR} ==="

MANIFEST="${RUN_DIR}/pipeline_manifest.jsonl"
: > "${MANIFEST}"

record_stage() {
  # name variant status cmd rc log artifact elapsed_s
  "${PY}" - "$@" >> "${MANIFEST}" <<'PY'
import json, sys
name, variant, status, cmd, rc, log, artifact, elapsed = sys.argv[1:9]
print(json.dumps({
    "stage": name, "variant": variant, "status": status,
    "cmd": cmd, "rc": int(rc), "log": log, "artifact": artifact,
    "elapsed_s": round(float(elapsed), 2),
}, ensure_ascii=False))
PY
}

# ---------------------------------------------------------------------------
# Preflight: source snapshot + build
# ---------------------------------------------------------------------------
echo "[pipeline] snapshot source + git identity"
SNAP="${RUN_DIR}/source_snapshot"
rm -rf "${SNAP}"
mkdir -p "${SNAP}/baseline/csrc" "${SNAP}/current/csrc"
cp -a "${HERE}/baseline/csrc_baseline/." "${SNAP}/baseline/csrc/"
cp -a "${HERE}/baseline/spatialrt_ascend_baseline.py" "${SNAP}/baseline/spatialrt_ascend.py"
cp -a "${REPO_ROOT}/ascend_npu/csrc/." "${SNAP}/current/csrc/"
cp -a "${REPO_ROOT}/ascend_npu/spatialrt_ascend.py" "${SNAP}/current/spatialrt_ascend.py"
( cd "${SNAP}" && find . -type f -print0 | sort -z | xargs -0 sha256sum > "${RUN_DIR}/source_snapshot.sha256" )
{
  echo "tag=${TAG}"
  echo "profile=${PROFILE}"
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  git -c safe.directory='*' rev-parse HEAD 2>/dev/null | sed 's/^/git_head=/'
  git -c safe.directory='*' status --porcelain 2>/dev/null | sed 's/^/git_status=/'
  git -c safe.directory='*' diff --stat HEAD 2>/dev/null | sed 's/^/git_diff=/'
} > "${RUN_DIR}/env.txt"

if [[ -e "${REPO_ROOT}/ascend_npu/build" ]]; then
  echo "[pipeline][WARN] ${REPO_ROOT}/ascend_npu/build exists (root unittest scans sources); moving it aside into ${RUN_DIR}/"
  mv "${REPO_ROOT}/ascend_npu/build" "${RUN_DIR}/leftover_ascend_npu_build"
fi

if [[ "${SKIP_BUILD}" != "1" ]]; then
  echo "[pipeline] build baseline + current"
  t0=$(date +%s)
  bash "${HERE}/build_variant.sh" baseline > "${RUN_DIR}/build_baseline.log" 2>&1
  rc_b=$?
  bash "${HERE}/build_variant.sh" current > "${RUN_DIR}/build_current.log" 2>&1
  rc_c=$?
  t1=$(date +%s)
  cp -f "${HERE}/build_baseline/build_receipt.json" "${RUN_DIR}/build_baseline_receipt.json" 2>/dev/null || true
  cp -f "${HERE}/build_current/build_receipt.json" "${RUN_DIR}/build_current_receipt.json" 2>/dev/null || true
  record_stage build baseline "$([[ ${rc_b} -eq 0 ]] && echo ok || echo fail)" \
    "bash verifier/build_variant.sh baseline" "${rc_b}" "${RUN_DIR}/build_baseline.log" \
    "${HERE}/build_baseline/build_receipt.json" "$((t1-t0))"
  record_stage build current "$([[ ${rc_c} -eq 0 ]] && echo ok || echo fail)" \
    "bash verifier/build_variant.sh current" "${rc_c}" "${RUN_DIR}/build_current.log" \
    "${HERE}/build_current/build_receipt.json" "0"
  if [[ ${rc_b} -ne 0 || ${rc_c} -ne 0 ]]; then
    echo "[pipeline][FAIL] build failed; see ${RUN_DIR}/build_*.log" >&2
    exit 1
  fi
else
  echo "[pipeline] --skip-build: reuse existing verifier/build_{baseline,current}"
fi

# Verify builds exist and candidate source did not change during snapshot/build.
for v in baseline current; do
  if [[ ! -f "${HERE}/build_${v}/libspatialrt_ascend910b.so" ]]; then
    echo "[pipeline][FAIL] missing verifier/build_${v}/libspatialrt_ascend910b.so" >&2
    exit 2
  fi
  cp -f "${HERE}/build_${v}/build_receipt.json" "${RUN_DIR}/build_${v}_receipt.json" 2>/dev/null || true
done
( cd "${REPO_ROOT}/ascend_npu" && sha256sum csrc/* spatialrt_ascend.py > "${RUN_DIR}/current_source_live.sha256" )
( cd "${SNAP}/current" && sha256sum csrc/* spatialrt_ascend.py > "${RUN_DIR}/current_source_snapshot.sha256" )
if ! diff -q "${RUN_DIR}/current_source_live.sha256" "${RUN_DIR}/current_source_snapshot.sha256" >/dev/null; then
  echo "[pipeline][FAIL] source tree changed during snapshot/build; aborting" >&2
  exit 2
fi
( cd "${SNAP}" && find . -type f -print0 | sort -z | xargs -0 sha256sum > "${RUN_DIR}/source_snapshot_after.sha256" )
if ! diff -q "${RUN_DIR}/source_snapshot.sha256" "${RUN_DIR}/source_snapshot_after.sha256" >/dev/null; then
  echo "[pipeline][FAIL] snapshot changed; aborting" >&2
  exit 2
fi

# ---------------------------------------------------------------------------
# Root CPU unittest (once, copied to both variant dirs for the compare gate)
# ---------------------------------------------------------------------------
echo "[pipeline] root unittest (CPU contracts)"
t0=$(date +%s)
"${PY}" -m unittest discover -s tests -v > "${RUN_DIR}/unittest.log" 2>&1
rc_ut=$?
t1=$(date +%s)
record_stage unittest both "$([[ ${rc_ut} -eq 0 ]] && echo ok || echo fail)" \
  "python3 -m unittest discover -s tests -v" "${rc_ut}" "${RUN_DIR}/unittest.log" "" "$((t1-t0))"
if [[ ${rc_ut} -ne 0 ]]; then
  echo "[pipeline][FAIL] root unittest failed; see ${RUN_DIR}/unittest.log" >&2
fi

# ---------------------------------------------------------------------------
# Per-variant suite
# ---------------------------------------------------------------------------
declare -A VARIANT_FAILED

run_stage() {
  # variant name artifact_rel  cmd...
  local variant="$1" name="$2" artifact="$3"; shift 3
  local vout="${RUN_DIR}/${variant}"
  mkdir -p "${vout}"
  local log="${vout}/${name}.log"
  local abs_artifact="${vout}/${artifact}"
  if [[ "${RESUME}" == "1" && -s "${abs_artifact}" ]]; then
    echo "[pipeline][${variant}] ${name}: resume skip (existing ${abs_artifact})"
    record_stage "${name}" "${variant}" resume "$*" 0 "${log}" "${abs_artifact}" 0
    return 0
  fi
  echo "[pipeline][${variant}] ${name}: $*"
  local t0 t1 rc
  t0=$(date +%s)
  "$@" > "${log}" 2>&1
  rc=$?
  t1=$(date +%s)
  local status="ok"
  if [[ ${rc} -ne 0 ]]; then status="fail"; fi
  record_stage "${name}" "${variant}" "${status}" "$*" "${rc}" "${log}" "${abs_artifact}" "$((t1-t0))"
  if [[ ${rc} -ne 0 ]]; then
    echo "[pipeline][${variant}][WARN] ${name} exited rc=${rc} (see ${log})"
    # baseline has known defects in fail-closed / odd-width stages; continue and let compare decide.
    if [[ "${variant}" == "current" ]]; then VARIANT_FAILED[${variant}]=1; fi
  fi
  return 0
}

set_variant_env() {
  local variant="$1"
  local vb="${HERE}/build_${variant}"
  export SPATIALRT_VARIANT="${variant}"
  export LD_LIBRARY_PATH="${vb}:${vb}/lib:${BASE_LD}"
  export SPATIALRT_ASCEND_SO="${vb}/libspatialrt_ascend910b.so"
}

for variant in baseline current; do
  VOUT="${RUN_DIR}/${variant}"
  mkdir -p "${VOUT}"
  set_variant_env "${variant}"
  cp -f "${RUN_DIR}/unittest.log" "${VOUT}/unittest.log"
  SO="${SPATIALRT_ASCEND_SO}"

  run_stage "${variant}" env_check env_check.json \
    "${PY}" "${HERE}/run_env_check.py" --out "${VOUT}/env_check.json" --so "${SO}" --device-id "${DEVICE_ID}"

  if [[ "${PROFILE}" == "complete" ]]; then
    run_stage "${variant}" smoke smoke.json \
      "${PY}" "${HERE}/run_smoke.py" --out "${VOUT}/smoke.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" parity parity.json \
      "${PY}" "${HERE}/run_parity.py" --out "${VOUT}/parity.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" func_matrix func_matrix.json \
      "${PY}" "${HERE}/run_func_matrix.py" --out "${VOUT}/func_matrix.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" functional_matrix functional_matrix.json \
      "${PY}" "${HERE}/run_functional_matrix.py" --out "${VOUT}/functional_matrix.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" generalization generalization.json \
      "${PY}" "${HERE}/run_generalization.py" --out "${VOUT}/generalization.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" extended extended.json \
      "${PY}" "${HERE}/run_extended.py" --out "${VOUT}/extended.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" preview preview/preview_stats.json \
      "${PY}" "${HERE}/run_preview.py" --out-dir "${VOUT}/preview" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" stability stability.json \
      "${PY}" "${HERE}/run_stability.py" --out "${VOUT}/stability.json" --so "${SO}" --device-id "${DEVICE_ID}"
  else
    run_stage "${variant}" smoke smoke.json \
      "${PY}" "${HERE}/run_smoke.py" --out "${VOUT}/smoke.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" parity parity.json \
      "${PY}" "${HERE}/run_parity.py" --out "${VOUT}/parity.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" func_matrix func_matrix.json \
      "${PY}" "${HERE}/run_func_matrix.py" --out "${VOUT}/func_matrix.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" functional_matrix functional_matrix.json \
      "${PY}" "${HERE}/run_functional_matrix.py" --out "${VOUT}/functional_matrix.json" --so "${SO}" --device-id "${DEVICE_ID}" --skip-large
    run_stage "${variant}" generalization generalization.json \
      "${PY}" "${HERE}/run_generalization.py" --out "${VOUT}/generalization.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" extended extended.json \
      "${PY}" "${HERE}/run_extended.py" --out "${VOUT}/extended.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" preview preview/preview_stats.json \
      "${PY}" "${HERE}/run_preview.py" --out-dir "${VOUT}/preview" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" stability stability.json \
      "${PY}" "${HERE}/run_stability.py" --out "${VOUT}/stability.json" --so "${SO}" --device-id "${DEVICE_ID}" --iters 5 --large-iters 2 --no-large
  fi

  if [[ "${PROFILE}" == "complete" ]]; then
    run_stage "${variant}" perf perf.json \
      "${PY}" "${HERE}/run_perf.py" --out "${VOUT}/perf.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" perf_light perf_light.json \
      "${PY}" "${HERE}/run_perf.py" --out "${VOUT}/perf_light.json" --fixture light --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" pooled_bench bench_b1024_pooled.json \
      "${PY}" "${HERE}/run_pooled_bench.py" --out "${VOUT}/bench_b1024_pooled.json" --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" rl_r0 rl_r0_concurrency.json \
      "${PY}" "${HERE}/run_rl_r0.py" --out "${VOUT}/rl_r0_concurrency.json" --runs 3
  else
    run_stage "${variant}" perf perf.json \
      "${PY}" "${HERE}/run_perf.py" --out "${VOUT}/perf.json" --reps 1 --target-s 0.05 --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" perf_light perf_light.json \
      "${PY}" "${HERE}/run_perf.py" --out "${VOUT}/perf_light.json" --fixture light --reps 1 --target-s 0.05 --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" pooled_bench bench_b1024_pooled.json \
      "${PY}" "${HERE}/run_pooled_bench.py" --out "${VOUT}/bench_b1024_pooled.json" --batch 16 --so "${SO}" --device-id "${DEVICE_ID}"
    run_stage "${variant}" rl_r0 rl_r0_concurrency.json \
      "${PY}" "${HERE}/run_rl_r0.py" --out "${VOUT}/rl_r0_concurrency.json" --runs 1 --num-envs 512 --cube-iters 8 --render-iters 4
  fi

  # --- Author-aligned Pixel-E2E DAgger + overlap ---
  if [[ "${PROFILE}" == "complete" ]]; then
    run_stage "${variant}" author_align author_align.json \
      bash "${HERE}/author_align/run_all.sh" "${VOUT}/author_align.json"
  else
    run_stage "${variant}" author_align author_align.json \
      "${PY}" "${HERE}/author_align/exp_pixel_e2e_ascend.py" --device npu:${DEVICE_ID} --device-id "${DEVICE_ID}" \
      --num-envs 16 --train-steps 1 --seeds 0 --regimes no_dr --suites in_domain \
      --ckpt-dir "${VOUT}/ckpts_${variant}" --out-json "${VOUT}/author_align.json" --so "${SO}"
    run_stage "${variant}" author_align_overlap author_align_overlap.json \
      "${PY}" "${HERE}/author_align/bench_overlap.py" --device npu:${DEVICE_ID} --device-id "${DEVICE_ID}" \
      --num-envs 16 --steps 2 --out "${VOUT}/author_align_overlap.json" --so "${SO}"
  fi
  # complete author_align/run_all.sh already writes author_align_overlap.json next to OUT.

  # --- Visual causal ablation on this variant's trained checkpoint ---
  CKPT_DIR="${VOUT}/ckpts_${variant}"
  CKPT="${CKPT_DIR}/policy_full_spatialrt_dr_seed0.pt"
  if [[ ! -f "${CKPT}" ]]; then
    # dev profile (or fallback): first available seed0 checkpoint
    CKPT="$(find "${CKPT_DIR}" -maxdepth 1 -name 'policy_*_seed0.pt' 2>/dev/null | sort | head -n1 || true)"
  fi
  if [[ -n "${CKPT}" && -f "${CKPT}" ]]; then
    if [[ "${PROFILE}" == "complete" ]]; then
      run_stage "${variant}" ablation ablation_blind_shuffled.json \
        "${PY}" "${HERE}/author_align/run_ablation.py" --ckpt "${CKPT}" --so "${SO}" --device-id "${DEVICE_ID}" \
        --num-episodes 256 --out "${VOUT}/ablation_blind_shuffled.json"
    else
      run_stage "${variant}" ablation ablation_blind_shuffled.json \
        "${PY}" "${HERE}/author_align/run_ablation.py" --ckpt "${CKPT}" --so "${SO}" --device-id "${DEVICE_ID}" \
        --num-episodes 8 --out "${VOUT}/ablation_blind_shuffled.json"
    fi
  else
    echo "[pipeline][${variant}][WARN] no seed0 checkpoint produced; ablation will be missing"
    record_stage ablation "${variant}" fail "missing checkpoint" 1 "" "" 0
  fi
done

# ---------------------------------------------------------------------------
# Frozen checkpoint paired parity: baseline-trained checkpoint on both renderers
# ---------------------------------------------------------------------------
FIXED_CKPT="$(find "${RUN_DIR}/baseline/ckpts_baseline" -maxdepth 1 -name 'policy_full_spatialrt_dr_seed0.pt' 2>/dev/null | head -n1 || true)"
if [[ -z "${FIXED_CKPT}" ]]; then
  FIXED_CKPT="$(find "${RUN_DIR}/baseline" -maxdepth 2 -name 'policy_*_seed0.pt' 2>/dev/null | sort | head -n1 || true)"
fi
for variant in baseline current; do
  VOUT="${RUN_DIR}/${variant}"
  set_variant_env "${variant}"
  SO="${SPATIALRT_ASCEND_SO}"
  if [[ -n "${FIXED_CKPT}" && -f "${FIXED_CKPT}" ]]; then
    if [[ "${PROFILE}" == "complete" ]]; then
      run_stage "${variant}" checkpoint_parity checkpoint_parity.json \
        "${PY}" "${HERE}/author_align/run_ckpt_eval.py" --ckpt "${FIXED_CKPT}" --so "${SO}" \
        --device-id "${DEVICE_ID}" --num-episodes 256 --out "${VOUT}/checkpoint_parity.json"
    else
      run_stage "${variant}" checkpoint_parity checkpoint_parity.json \
        "${PY}" "${HERE}/author_align/run_ckpt_eval.py" --ckpt "${FIXED_CKPT}" --so "${SO}" \
        --device-id "${DEVICE_ID}" --num-episodes 8 --out "${VOUT}/checkpoint_parity.json"
    fi
  else
    echo "[pipeline][WARN] no fixed baseline checkpoint available for checkpoint parity"
    record_stage checkpoint_parity "${variant}" fail "missing fixed ckpt" 1 "" "" 0
  fi
done

# ---------------------------------------------------------------------------
# Before/after comparison + final status
# ---------------------------------------------------------------------------
echo "[pipeline] before/after comparison"
t0=$(date +%s)
set +e
"${PY}" "${HERE}/compare_reports.py" \
  --before "${RUN_DIR}/baseline" --after "${RUN_DIR}/current" \
  --profile "${PROFILE}" --max-regress-pct "${MAX_REGRESS_PCT}" \
  --out-json "${RUN_DIR}/qualification_summary.json" \
  --out-md "${RUN_DIR}/qualification_summary.md" \
  > "${RUN_DIR}/compare.log" 2>&1
rc_cmp=$?
t1=$(date +%s)
record_stage compare both "$([[ ${rc_cmp} -eq 0 ]] && echo ok || echo fail)" \
  "python3 verifier/compare_reports.py --before baseline --after current --profile ${PROFILE}" \
  "${rc_cmp}" "${RUN_DIR}/compare.log" "${RUN_DIR}/qualification_summary.json" "$((t1-t0))"

# Merge manifest + summary metadata into a final machine-readable manifest.
"${PY}" - "${RUN_DIR}" "${rc_cmp}" "${MANIFEST}" <<'PY'
import json, sys
from pathlib import Path
run_dir = Path(sys.argv[1]); rc_cmp = int(sys.argv[2]); manifest_path = Path(sys.argv[3])
stages = []
for line in manifest_path.read_text().splitlines() if manifest_path.exists() else []:
    if line.strip():
        try: stages.append(json.loads(line))
        except Exception: pass
summary_path = run_dir / "qualification_summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
status = summary.get("status") if summary else "FAIL"
manifest = {
    "tag": run_dir.name,
    "run_dir": str(run_dir),
    "status": status,
    "compare_rc": rc_cmp,
    "qualification_summary": summary,
    "stages": stages,
}
(run_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(f"[pipeline] FINAL STATUS: {status}")
PY
cat "${RUN_DIR}/compare.log" | tail -20
lines="$(wc -l < "${RUN_DIR}/qualification_summary.md" 2>/dev/null || echo 0)"
echo "[pipeline] summary: ${RUN_DIR}/qualification_summary.md (${lines} lines), manifest: ${RUN_DIR}/pipeline_manifest.json"
if [[ ${rc_cmp} -ne 0 ]]; then
  echo "[pipeline] qualification did NOT pass (see ${RUN_DIR}/qualification_summary.md)" >&2
  exit 1
fi
echo "[pipeline] qualification PASSED"
