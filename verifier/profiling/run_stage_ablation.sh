#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Runtime stage-attribution measurements using profiling-only ablation kernels.
set -uo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.13/bin:${PATH}
cd /deeplink/songyzhang/spatialrt
OUT=${1:-$PWD/verifier/results/profiling_round2/stage_ablation.jsonl}
: > "$OUT"
WORKER=$PWD/verifier/profiling/run_profile_case.py
run_one() {
  local tag="$1"; local so="$2"; shift 2
  local name="${tag}_$(echo "$*" | tr ' -' '__' | tr -d '/')"
  local line
  line=$(timeout 90 python3 "$WORKER" --so "$so" --warmup 3 --iters 6 --name "$name" "$@" 2>/dev/null | grep PROFILE_RESULT | sed 's/^PROFILE_RESULT //')
  if [[ -z "$line" ]]; then echo "{\"tag\":\"$tag\",\"error\":\"no result\",\"args\":\"$*\"}" >> "$OUT"; else
    echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); d['variant']='$tag'; print(json.dumps(d))" >> "$OUT"
  fi
  echo "$tag $* => $line" | cut -c1-200
}
BASE_SO=$PWD/verifier/build_current/libspatialrt_ascend910b.so
for tag in base no_trace no_final_rgb no_preseed no_sort; do
  if [[ "$tag" == "base" ]]; then SO=$BASE_SO; else SO=$PWD/verifier/profiling/build_${tag}/libspatialrt_ascend910b.so; fi
  run_one "$tag" "$SO" --mode b --fixture canonical --res 128 --n-cams 1024
  run_one "$tag" "$SO" --mode b --fixture canonical --res 128 --n-cams 1024 --dynamic --shadow
  run_one "$tag" "$SO" --mode b --fixture light --res 128 --n-cams 1024
  run_one "$tag" "$SO" --mode b --fixture light --res 128 --n-cams 1024 --dynamic --shadow
done
run_one base "$BASE_SO" --mode b --fixture p1 --res 128 --n-cams 1024
run_one base "$BASE_SO" --mode b --fixture p1 --res 128 --n-cams 1024 --dynamic --shadow
run_one base "$BASE_SO" --mode b --fixture canonical --res 128 --n-cams 1024 --dynamic
run_one base "$BASE_SO" --mode b --fixture light --res 128 --n-cams 1024 --dynamic
echo "Wrote $OUT"
