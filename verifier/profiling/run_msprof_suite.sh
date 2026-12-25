source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
cd /deeplink/songyzhang/spatialrt
ROOT=${PROF_ROOT:-/deeplink/songyzhang/spatialrt/verifier/results/profiling_round2}
rm -rf $ROOT; mkdir -p $ROOT
SO=$PWD/verifier/build_current/libspatialrt_ascend910b.so
run_case() {
  name=$1; shift
  d=$ROOT/$name; mkdir -p $d
  echo "=== PROFILING $name ==="
  rm -rf $d/msprof_out
  timeout 120 msprof --output=$d/msprof_out --ai-core=on --aic-mode=task-based --task-time=l0 --ascendcl=on --application="python3 verifier/profiling/run_profile_case.py --name $name --so $SO $*" > $d/msprof.log 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "MSPROF_RC=$rc see $d/msprof.log"; fi
  grep "PROFILE_RESULT" $d/msprof.log | sed 's/^PROFILE_RESULT //' > $d/result.json || true
  echo "  done $(cat $d/result.json 2>/dev/null | head -c 200)"
}
run_case b_canon_static_128_n1024 --mode b --fixture canonical --res 128 --n-cams 1024
run_case b_canon_dyn_128_n1024_shadow --mode b --fixture canonical --res 128 --n-cams 1024 --dynamic --shadow
run_case b_canon_dyn_128_n1024_noshadow --mode b --fixture canonical --res 128 --n-cams 1024 --dynamic
run_case b_canon_static_80_n1024 --mode b --fixture canonical --res 80 --n-cams 1024
run_case b_canon_dyn_128_n4096 --mode b --fixture canonical --res 128 --n-cams 4096 --dynamic --shadow --iters 5
run_case b_canon_dyn_128_n64 --mode b --fixture canonical --res 128 --n-cams 64 --dynamic --shadow
run_case b_canon_dyn_128_n1 --mode b --fixture canonical --res 128 --n-cams 1 --dynamic --shadow
run_case b_canon_dyn_128_oak --mode b --fixture canonical --res 128 --n-cams 1024 --dynamic --shadow --oak
run_case b_light_dyn_128_n1024 --mode b --fixture light --res 128 --n-cams 1024 --dynamic --shadow
run_case b_proxy_s192_dyn_128_n256 --mode b --fixture proxy --res 128 --n-cams 256 --dynamic --shadow --iters 5
run_case b_s256_dyn_128_n64 --mode b --fixture s256 --res 128 --n-cams 64 --dynamic --shadow --iters 5
run_case b_s160_dyn_64_n256 --mode b --fixture s160 --res 64 --n-cams 256 --dynamic --shadow --iters 5
run_case a_canon_static_128_n1024 --mode a --fixture canonical --res 128 --n-cams 1024
run_case a_canon_dyn_128_n1024 --mode a --fixture canonical --res 128 --n-cams 1024 --dynamic --shadow
python3 verifier/profiling/parse_msprof.py $ROOT --out $ROOT/prof_summary.json > $ROOT/prof_summary.csv
echo "=== SUMMARY ==="
cat $ROOT/prof_summary.csv
