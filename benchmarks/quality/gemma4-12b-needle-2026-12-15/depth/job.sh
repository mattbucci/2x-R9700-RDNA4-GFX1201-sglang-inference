#!/usr/bin/env bash
# Issue 73, last step: the retrieval depth the gemma4-12b preset holds as shipped. The controls showed the misses
# from 100K are the checkpoint (BF16 weights and a BF16 KV cache miss too). Natural haystack, greedy, cold cache,
# three depths at 49K, 66K and 82K target tokens, so the README can state a measured depth.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue73-gemma12b-depth}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
fleet_up gemma4-12b shipped; rc=$?
[ $rc = 2 ] && { flog "GPU fault: stopping the job"; echo "ISSUE73 NEEDLE DEPTH STOPPED"; exit 2; }
if [ $rc = 0 ]; then
  flog "shipped server: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/shipped.server.log) | graph-off flags $(tr '\0' '\n' < /proc/$(cat $FO/shipped.pid)/cmdline 2>/dev/null | grep -c -- '--disable-decode-cuda-graph')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag shipped-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 49152,65536,81920 --depths 0.1,0.5,0.9 --flush > $FO/shipped-needle.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/shipped-needle.json ] && mv $R/benchmarks/quality/shipped-needle.json $FO/shipped-needle.json
  flog "shipped needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/shipped-needle.json 2>&1 | cut -c1-520)"
  flog "shipped server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/shipped.server.log), tracebacks $(grep -a -c Traceback $FO/shipped.server.log)"
fi
fleet_down
echo "ISSUE73 NEEDLE DEPTH DONE"
