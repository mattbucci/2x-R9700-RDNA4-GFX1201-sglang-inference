#!/usr/bin/env bash
# Issue 33 follow-up 5. The level-3 gate (path states) read 4 concurrent requests at 225.0 and 229.5 tok/s on its two
# level-3 boots against 234.7 and 235.0 at level 2, from one pass of 256 tokens per request (about 4 s). One and two
# requests were equal. This settles it: boots 2 3 3 2, three passes per boot at 1, 2 and 4 requests with 1,024 tokens
# per request (so decode crosses several state-tracking boundaries), thinking rows and answer rows.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-inkling2-level3-conc}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
i=0
for l in 2 3 3 2; do
  i=$((i+1)); tag=inkling2-l$l-b$i; x="--enable-cache-report"; [ $l = 3 ] && x="$x --hybrid-cache-checkpoints-level 3"
  fleet_up inkling2 $tag EXTRA_ARGS="$x"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 LEVEL3 CONC STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--max-running-requests [0-9]+|--cuda-graph-max-bs-decode [0-9]+' | tr '\n' ' ')"
  for p in 1 2 3; do
    (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4 --tokens 1024 --label $tag-think-$p --out $FO/$tag-think-$p.json > $FO/$tag-think-$p.log 2>&1); flog "$tag thinking rows pass $p rc=$?: $(grep -h 'n=' $FO/$tag-think-$p.log | awk '{printf "%s%s ", $1 $2, $3}')"
    (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4 --tokens 1024 --reasoning-effort none --label $tag-answer-$p --out $FO/$tag-answer-$p.json > $FO/$tag-answer-$p.log 2>&1); flog "$tag answer rows pass $p rc=$?: $(grep -h 'n=' $FO/$tag-answer-$p.log | awk '{printf "%s%s ", $1 $2, $3}')"
  done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 LEVEL3 CONC DONE"
