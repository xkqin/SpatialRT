#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
mkdir -p build
stage=$(mktemp -d build/stage.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
pkg="$stage/spatialrt"
mkdir -p "$pkg"/{_bin,_csrc}
cp ../csrc/splitspace_kernels.{cu,h} "$pkg/_csrc/"
"$CUCC_PATH/bin/cucc" -std=c++17 -O3 -DNDEBUG --use_fast_math -Xcompiler -fPIC \
    -DSPATIALRT_USE_MACA=1 -I"$PWD/csrc" -shared ../csrc/splitspace_kernels.cu -o "$pkg/_bin/libspatialrt_cuda.so"
# Use the upstream prebuilt loader without changing the checkout or installed package.
(cd .. && find spatialrt -name '*.py' -type f -exec cp --parents -t "metax/$stage" {} +)
if [[ -d build/spatialrt ]]; then
    mv build/spatialrt "$stage/previous"
fi
mv "$pkg" build/spatialrt
