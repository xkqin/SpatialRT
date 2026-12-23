#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh "${MACA_PATH:-/opt/maca}"
if [[ ! -f build/spatialrt/_bin/libspatialrt_cuda.so ]]; then
    echo 'Run bash metax/build.sh first.' >&2
    exit 1
fi
# Run outside the checkout root so Python selects the isolated package first.
export PYTHONPATH="$PWD/build:$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}"
cd build
exec "${PYTHON:-python3}" "$@"
