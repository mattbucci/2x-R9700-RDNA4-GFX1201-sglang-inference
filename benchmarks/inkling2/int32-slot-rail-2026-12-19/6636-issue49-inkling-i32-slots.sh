#!/usr/bin/env bash
# Issue 49, patch 174 candidate: the Inkling 2 rel-bias kernel reads an int32 copy of the target verify's (and the
# draft block's) slot rail, filled next to the int64 one before each graph replay (a persistent buffer, so the
# captured graph reads fresh slots; the earlier per-call cast copied the whole graph table, the metadata cast went
# stale). Kernel (#49): one global layer's 8-token verify 1.90 -> 1.68 ms at 245K, bit-identical. Dev tree
# /data/sgl-v100-dev9 (live + the change), switch SGLANG_RDNA4_INKLING_I32_SLOTS (default 1). inkling2 preset
# (DSpark), boots 0 1 1 0, each: capabilities (first three), deep greedy identity at 32K / 131K one at a time and
# four cells of 2K-70K at once (one batch of different lengths), decode_ab at the canonical depths with
# --decode-log-interval 4, cycle ms + accept length per depth by dspark_cycle_times.py, the route line's slot dtype.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue49-inkling-i32-slots}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev9/python
[ "$(grep -c '_INKLING_I32_SLOTS = ' $DEV/sglang/srt/layers/attention/triton_backend.py)" = 1 ] || { echo "ISSUE49 I32 A/B REFUSED: dev9 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
P=inkling2; i=0
for h in ${JOB_ARMS:-0 1 1 0}; do
  i=$((i+1)); tag=$P-i32s$h-b$i
  fleet_up $P $tag SGLANG_RDNA4_INKLING_I32_SLOTS=$h "EXTRA_ARGS=--decode-log-interval 4"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE49 I32 A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_RDNA4_INKLING_I32_SLOTS|SGLANG_RDNA4_INKLING_REL_BIAS_VERIFY|SGLANG_RDNA4_DSPARK_ADAPTIVE|PYTHONPATH)=' | tr '\n' ' ')"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --concurrent --lengths 2048,9000,30000,70000 --max-tokens 256 \
     --out $FO/$tag-conc.json > $FO/$tag-conc.log 2>&1)
  flog "$tag concurrent rc=$?: $(cut -c1-100 $FO/$tag-conc.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,245760 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag route: $(grep -a -o 'rel-bias split-KV kernel active.*' $FO/$tag.server.log | sort | uniq -c | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
for k in ident conc; do
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-$k.json 2>/dev/null; done) > $FO/$k-compare.log 2>&1)
  flog "$k compare: $(tr '\n' '|' < $FO/$k-compare.log | cut -c1-700)"
done
[ "$DRY" = 1 ] || (cd $R && $PY scripts/bench/dspark_cycle_times.py --bins auto $(for n in 1 2 3 4; do f=$(ls $FO/$P-*-b$n.server.log 2>/dev/null); [ -n "$f" ] && echo "--arm $(basename $f .server.log)=$f,${f%.server.log}-decode.json"; done) --out $FO/cycles.json > $FO/cycles.log 2>&1)
flog "cycles: $(tr '\n' '|' < $FO/cycles.log 2>/dev/null | cut -c1-900)"
echo "ISSUE49 I32 A/B DONE"
