#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
export MACA_PATH="${1:-${MACA_PATH:-/opt/maca}}"
export CUCC_CMAKE_ENTRY=2
export CUDA_PATH="$MACA_PATH/tools/cu-bridge"
export CUCC_PATH="$CUDA_PATH"
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
export PATH="$MACA_PATH/bin:$MACA_CLANG_PATH:$CUDA_PATH/bin:$CUCC_PATH/tools:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_DEFAULT_NCHW="${PYTORCH_DEFAULT_NCHW:-1}"
