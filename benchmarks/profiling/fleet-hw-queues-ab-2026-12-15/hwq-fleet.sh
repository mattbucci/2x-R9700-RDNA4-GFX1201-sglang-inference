#!/usr/bin/env bash
# Issue 62: does GPU_MAX_HW_QUEUES=8 (the fleet default in scripts/common.sh) put decode graphs of the other presets
# in the random slow state it gives Qwen4, and does 4 (the HIP runtime default, the qwen4 preset's value) avoid it?
# Per preset, boots in both orders (8 4 4 8), three passes of concurrent_decode over the request counts on each boot.
# The 8-slot presets capture decode graphs up to 8 for the test (more graphs per boot to land in either state);
# qwen38 serves one request, so it gets eight boots of its single graph.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue62-hwq}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
ab(){
  local preset=$1 levels=$2 order=$3 flags=$4 i=0 q tag rc p; shift 4
  for q in $order; do
    i=$((i+1)); tag=$preset-q$q-b$i
    fleet_up $preset $tag GPU_MAX_HW_QUEUES=$q "$@"; rc=$?
    [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE62 HWQ FLEET STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    for p in 1 2 3; do (cd $R && $PY scripts/bench/concurrent_decode.py 23334 $levels $flags --label $tag-$p --out $FO/$tag-$p.json > $FO/$tag-$p.log 2>&1); done
    for p in 1 2 3; do flog "$tag pass $p: $(grep -h 'n=' $FO/$tag-$p.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}')"; done
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
  done
}
G8="--cuda-graph-max-bs-decode 8"
ab inkling2      1,2,3,4,6,8 "8 4 4 8" "--reasoning-effort none" _ENV_MAX_RUNNING=8 EXTRA_ARGS="$G8"
ab flint         1,2,3,4,6,8 "8 4 4 8" "" EXTRA_ARGS="$G8"
ab laguna        1,2,3,4,6,8 "8 4 4 8" "" EXTRA_ARGS="$G8"
ab nemotron-omni 1,2,3,4,6,8 "8 4 4 8" "" EXTRA_ARGS="$G8"
ab qwen38        1           "8 4 4 8 4 8 8 4" ""
fleet_down
/usr/bin/python3 -I $F/hwq_summary.py $FO $FO/summary.json 2>&1 | cut -c1-400
echo "ISSUE62 HWQ FLEET DONE"
