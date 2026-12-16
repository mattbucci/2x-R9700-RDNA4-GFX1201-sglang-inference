#!/usr/bin/env bash
# Issue 53, gemma4-12b follow-up. The needle job read 24 tok/s at 4 requests under graphs against 79 eager: the server
# log shows a 24 s Triton compile during that pass, and the eager boot ran second with the kernel on disk. Boots graph,
# eager, graph, three concurrency passes each, to read the steady state and count serving-time compiles per boot.
# The first boot also localises the needle miss both arms showed at 136K input tokens (found at 34K): natural haystack
# at depth 0.5 between 68K and 133K actual tokens, then the plain filler at the 131,072 target.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue53-gemma12b}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
needle(){  # <tag> <lengths> [probe args]
  local tag=$1 len=$2 rc; shift 2
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag --lengths $len --depths 0.5 --flush "$@" > $FO/$tag.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag.json ] && mv $R/benchmarks/quality/$tag.json $FO/$tag.json
  flog "$tag rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag.json 2>&1 | cut -c1-420)"
}
conc(){  # <tag>: three passes at 1, 2, 4, 8 requests
  local i
  for i in 1 2 3; do
    (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4,8 --label $1-$i --out $FO/$1-conc$i.json > $FO/$1-conc$i.log 2>&1)
    flog "$1 pass $i rc=$?: $(grep -h 'n=' $FO/$1-conc$i.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}')"
  done
  flog "$1 state: serving-time compiles $(grep -a -c 'to compile after serving started' $FO/$1.server.log); $(grep -a -m1 -oE 'Capture target decode CUDA graph end.*' $FO/$1.server.log | cut -c1-120); faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$1.server.log), tracebacks $(grep -a -c Traceback $FO/$1.server.log)"
}
boot(){  # <tag> <ENV=VAL>; 0 up, stops the job on a GPU fault
  fleet_up gemma4-12b $1 $2; local rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $1: stopping the job"; echo "ISSUE53 GEMMA12B STOPPED"; exit 2; }
  return $rc
}
if boot g1 FORCE_CUDA_GRAPH=1; then
  conc g1
  needle g1-needle-natural 65536,98304,118000,124000,128000 --haystack benchmarks/quality/haystack-platypus.txt
  needle g1-needle-filler 131072
  flog "g1 after needles: serving-time compiles $(grep -a -c 'to compile after serving started' $FO/g1.server.log)"
fi
boot e2 DISABLE_CUDA_GRAPH=1 && conc e2
boot g3 FORCE_CUDA_GRAPH=1 && conc g3
fleet_down
echo "ISSUE53 GEMMA12B DONE"
