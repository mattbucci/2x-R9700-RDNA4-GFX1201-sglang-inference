#!/usr/bin/env bash
# Issue 62, follow-up: 8 against 4 hardware queues on the production Inkling 2 configuration (32 slots, decode graphs
# to 32, LoopCD, stripped thinking cache, sliding-window pool ratio 0.25), eight boots in both orders, three passes of
# concurrent_decode at 1, 8, 16 and 32 requests on each. The fleet job measured inkling2 at 8 slots with two boots
# per arm, where one 8-queue boot read 2.5 % low at every request count.
# Second run on a quiet host: during boots 1 to 4 of the first run launcher dry runs, git and gh ran on the host
# CPU, those boots read 2 % under boots 5 to 8 on both arms, and the one slow cell (8 queues, boot 4, pass 3, 8
# requests, 36 ms a step against 29) fell inside that window.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue62-hwq-prod-r2}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
ab(){
  local preset=$1 levels=$2 order=$3 flags=$4 i=0 q tag rc p; shift 4
  for q in $order; do
    i=$((i+1)); tag=$preset-q$q-b$i
    fleet_up $preset $tag GPU_MAX_HW_QUEUES=$q "$@"; rc=$?
    [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE62 HWQ PROD STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    for p in 1 2 3; do (cd $R && $PY scripts/bench/concurrent_decode.py 23334 $levels $flags --label $tag-$p --out $FO/$tag-$p.json > $FO/$tag-$p.log 2>&1); done
    for p in 1 2 3; do flog "$tag pass $p: $(grep -h 'n=' $FO/$tag-$p.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}')"; done
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
  done
}
ab inkling2 1,8,16,32 "8 4 4 8 4 8 8 4" "--reasoning-effort none" INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 _ENV_MEM=0.82 EXTRA_ARGS="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"
fleet_down
/usr/bin/python3 -I $F/hwq_summary.py $FO $FO/summary.json 2>&1 | cut -c1-400
echo "ISSUE62 HWQ PROD DONE"
