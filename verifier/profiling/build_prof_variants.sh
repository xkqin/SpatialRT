#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Build profiling-only ablations of the current Ascend kernel (NOT for production).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
[[ -d /usr/local/python3.12.13/bin ]] && export PATH="/usr/local/python3.12.13/bin:${PATH}"

# simpler: do copy+patch+build per tag in parallel using embedded python
build_variant() {
  local tag="$1"
  local work="/tmp/prof_${tag}_$$"
  local dest="${HERE}/build_${tag}"
  mkdir -p "$dest"
  rm -rf "$work"; mkdir -p "$work/csrc"
  cp "${REPO_ROOT}/ascend_npu/CMakeLists.txt" "$work/"
  cp -a "${REPO_ROOT}/ascend_npu/csrc/." "$work/csrc/"
  python3 - "$work/csrc" "$tag" <<'PY'
import sys
from pathlib import Path
csrc = Path(sys.argv[1]); tag = sys.argv[2]
vl = csrc / "splitspace_ascend910b_vec_v2.h"
ks = csrc / "k_ascend_render_lightfield.cpp"
sl = vl.read_text(); sk = ks.read_text()
changed = False
if tag == "no_trace":
    old = ") {\n    const float er_x = eye.x - P_k.x;"
    assert old in sl, "no_trace anchor missing"
    sl = sl.replace(old, ") {\n    return; // PROFILING_ABLATION: skip trace\n    const float er_x = eye.x - P_k.x;", 1); changed = True
elif tag == "no_final_rgb":
    old = "    // 4) Bilinear RGB directly using ALREADY-COMPUTED"
    assert old in sl, "no_final_rgb anchor missing"
    sl = sl.replace(old, "    return; // PROFILING_ABLATION: skip final RGB\n" + old, 1); changed = True
elif tag == "no_preseed":
    old = "const bool has_d1_preseed = (!uhd_direct_cube) && (k_use >= 2);"
    assert old in sk, "no_preseed anchor missing"
    sk = sk.replace(old, "const bool has_d1_preseed = false; // PROFILING_ABLATION", 1); changed = True
elif tag == "no_sort":
    block = """            for (int32_t i = 1; i < num_bt; ++i) {
                uint32_t kv = sort_keys[i];
                int32_t j = i - 1;
                while (j >= 0 && sort_keys[j] > kv) {
                    sort_keys[j + 1] = sort_keys[j];
                    --j;
                }
                sort_keys[j + 1] = kv;
            }"""
    assert block in sk, "no_sort anchor missing"
    sk = sk.replace(block, "            /* PROFILING_ABLATION_NO_SORT */"); changed = True
elif tag == "no_raster":
    old = "    if (tile_tri_cnt <= 0) return;"
    assert old in sl, "no_raster anchor missing"
    sl = sl.replace(old, "    if (tile_tri_cnt <= 0) return;\n    return; // PROFILING_ABLATION: skip rasterize", 1); changed = True
elif tag == "no_prefilter":
    old_lf = """                            prefilter_cam_triangles_v2(
                                T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,
                                ub_vis_tid_u16, ub_vis_bbox, vis_cnt
                            );"""
    assert old_lf in sk, "no_prefilter lightfield anchor missing"
    sk = sk.replace(old_lf, "                            vis_cnt = 0; // PROFILING_ABLATION: skip prefilter")
    gb = (csrc / "k_ascend_render_gbuffer.cpp")
    sg = gb.read_text()
    old_gb = """                prefilter_cam_triangles_ymask_gb(
                    T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,
                    ub_vis_tid, ub_vis_xspan, ub_vis_ymask, vis_cnt
                );"""
    assert old_gb in sg, "no_prefilter gbuffer anchor missing"
    sg = sg.replace(old_gb, "                vis_cnt = 0; // PROFILING_ABLATION: skip prefilter")
    gb.write_text(sg); changed = True
elif tag == "no_shortlist":
    old = "                            prefilter_cam_triangles_v2(\n                                T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,\n                                ub_vis_tid_u16, ub_vis_bbox, vis_cnt\n                            );"
    assert old in sk, "no_shortlist lf anchor"
    sk = sk.replace(old, old + "\n                            vis_cnt = 0; // PROFILING_ABLATION: skip per-tile shortlist/raster")
    gb = (csrc / "k_ascend_render_gbuffer.cpp"); sg = gb.read_text()
    old_gb = "                prefilter_cam_triangles_ymask_gb(\n                    T, W, H, tiles_x, tiles_y, tris, ub_pv_f, cam_pv_gm_f, use_ub_pv,\n                    ub_vis_tid, ub_vis_xspan, ub_vis_ymask, vis_cnt\n                );"
    assert old_gb in sg, "no_shortlist gb anchor"
    sg = sg.replace(old_gb, old_gb + "\n                vis_cnt = 0; // PROFILING_ABLATION: skip shortlist/raster")
    gb.write_text(sg); changed = True
elif tag in ("iters3", "iters4"):
    nit = 3 if tag == "iters3" else 4
    old1 = """                    trace_and_accum_probe_256(
                        cube_cache, probes_rgb, probes_rad_cm, pid, pk, pw, S, 5, eye, cone,"""
    assert old1 in sk, "iters anchor1"
    sk = sk.replace(old1, old1.replace(", 5, eye,", f", {nit}, eye,"), 1)
    assert "int32_t n_iters = 5;" in sk
    sk = sk.replace("int32_t n_iters = 5;", f"int32_t n_iters = {nit};")
    changed = True
elif tag == "row_jobs":
    old_lf = "const bool whole_cam_jobs = (N_cams >= bnum) && (tiles_per_cam <= MAX_BATCH_TILES) && (tiles_x <= 255) && (tiles_y <= 255);"
    assert old_lf in sk, "row_jobs lf anchor"
    sk = sk.replace(old_lf, "const bool whole_cam_jobs = false; // PROFILING_ABLATION: force row jobs", 1)
    gb = (csrc / "k_ascend_render_gbuffer.cpp"); sg = gb.read_text()
    old_gb = "const bool whole_cam_jobs = (N_cams >= bnum);"
    assert old_gb in sg, "row_jobs gb anchor"
    sg = sg.replace(old_gb, "const bool whole_cam_jobs = false; // PROFILING_ABLATION: force row jobs", 1)
    gb.write_text(sg); changed = True
elif tag == "base":
    pass
else:
    raise SystemExit(f"unknown tag {tag}")
if changed:
    vl.write_text(sl); ks.write_text(sk)
PY
  ( cd "$work" && cmake -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B2 > build.log 2>&1 && cmake --build build -j1 >> build.log 2>&1 )
  rc=$?
  if [ $rc -ne 0 ]; then echo "[build $tag] FAILED"; tail -20 "$work/build.log"; return 1; fi
  rm -rf "$dest/lib"; mkdir -p "$dest/lib"
  cp -f "$work/build/libspatialrt_ascend910b.so" "$dest/libspatialrt_ascend910b.so"
  cp -f "$work/build/lib/"*.so "$dest/lib/"
  cp -f "${REPO_ROOT}/ascend_npu/spatialrt_ascend.py" "$dest/spatialrt_ascend.py"
  echo "[build $tag] OK -> $dest"
  rm -rf "$work"
}

export -f build_variant
export HERE REPO_ROOT
mkdir -p "${HERE}/prof_build_logs"
for tag in ${TAGS:-no_raster no_prefilter}; do
  build_variant "$tag" > "${HERE}/prof_build_logs/${tag}.log" 2>&1 &
done
wait
for tag in ${TAGS:-no_raster no_prefilter}; do
  tail -1 "${HERE}/prof_build_logs/${tag}.log"
done
