#!/usr/bin/env bash
# Issue 49, patch 174 candidate, deep half of job 6636 (whose 245,760-token request overflowed Inkling's 262,144
# context: its tokenizer makes the filler ~10 % longer). Dev tree /data/sgl-v100-dev9, switch
# SGLANG_RDNA4_INKLING_I32_SLOTS, boots 0 1 1 0: deep greedy identity at ~216K tokens, decode_ab at 196,608 and
# 215,040 requested (~216K / ~236K tokens) with --decode-log-interval 4, cycle ms + accept length per depth.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue49-inkling-i32-slots-deep}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev9/python
[ "$(grep -c '_INKLING_I32_SLOTS = ' $DEV/sglang/srt/layers/attention/triton_backend.py)" = 1 ] || { echo "ISSUE49 I32 DEEP REFUSED: dev9 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
P=inkling2; i=0
for h in ${JOB_ARMS:-0 1 1 0}; do
  i=$((i+1)); tag=$P-i32s$h-b$i
  fleet_up $P $tag SGLANG_RDNA4_INKLING_I32_SLOTS=$h "EXTRA_ARGS=--decode-log-interval 4"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE49 I32 DEEP STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_RDNA4_INKLING_I32_SLOTS|PYTHONPATH)=' | tr '\n' ' ')"
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 196608 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 196608,215040 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag route: $(grep -a -o 'rel-bias split-KV kernel active.*' $FO/$tag.server.log | sort | uniq -c | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/ident-compare.log 2>&1)
flog "ident compare: $(tr '\n' '|' < $FO/ident-compare.log | cut -c1-500)"
first=$(ls $FO/$P-*-b1-decode.json $FO/$P-*-b2-decode.json 2>/dev/null | head -1)
[ "$DRY" = 1 ] || (cd $R && $PY scripts/bench/dspark_cycle_times.py --bins auto $(for n in 1 2 3 4; do f=$(ls $FO/$P-*-b$n.server.log 2>/dev/null); j=${f%.server.log}-decode.json; [ -n "$f" ] && [ -f $j ] && echo "--arm $(basename $f .server.log)=$f,$j"; done) --out $FO/cycles.json > $FO/cycles.log 2>&1)
flog "cycles: $(tr '\n' '|' < $FO/cycles.log 2>/dev/null | cut -c1-900)"
echo "ISSUE49 I32 DEEP DONE"
