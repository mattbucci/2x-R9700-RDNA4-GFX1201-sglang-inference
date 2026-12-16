#!/usr/bin/env bash
# Issue 25, controls for the one needle cell that missed under the fp8 QK dot on laguna (134K @ 0.1; the bf16-upcast
# arm found 6 of 6). Is it one boundary cell or a loss at depth? Natural haystack, greedy, cache flushed per cell,
# 98K / 131K / 164K / 197K target tokens x depths 0.1 / 0.5 / 0.9 (12 cells), two boots per arm in the order
# 1 0 0 1, so a cell that differs between two boots of one arm is told apart from one that differs between arms.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue25-laguna-needle}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
[ -s $R/benchmarks/quality/haystack-platypus.txt ] || { flog "the natural haystack is missing in $R/benchmarks/quality"; echo "ISSUE25 LAGUNA NEEDLE STOPPED"; exit 4; }
fleet_pages
n=0
for q in ${JOB_ORDER:-1 0 0 1}; do
  n=$((n+1)); r=a; [ $n -gt 2 ] && r=b; tag=laguna-qk$q-$r
  fleet_up laguna $tag SGLANG_EXTEND_FP8_QK=$q; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE25 LAGUNA NEEDLE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag identity: server env $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid 2>/dev/null)/environ 2>/dev/null | grep -a '^SGLANG_EXTEND_FP8_QK=' | tr '\n' ' ')| $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log)"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths ${JOB_LENGTHS:-98304,131072,163840,196608} --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
  flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-700)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE25 LAGUNA NEEDLE DONE"
