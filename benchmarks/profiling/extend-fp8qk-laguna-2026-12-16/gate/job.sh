#!/usr/bin/env bash
# Issue 25: the fp8 QK dot of extend attention (patch 108) on the laguna preset, the last maintained FP8-cache preset
# without the gate. Same gate as the presets that ship it: per arm capabilities, cold prefill at 8K / 59K / 198K,
# cache-hit turns of 1 and 64 new tokens at 52K and 104K, the natural-haystack needle grid 32K / 131K x 0.1 / 0.5 / 0.9
# (greedy, cache flushed per cell) and the reasoning-at-depth probe at 32K / 131K. Arms: SGLANG_EXTEND_FP8_QK=0 (the
# preset today) and 1, boots in the order 0 1 1 0; the quality probes run on the first boot of each arm.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue25-laguna-fp8qk}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
[ -s $R/benchmarks/quality/haystack-platypus.txt ] || { flog "the natural haystack is missing in $R/benchmarks/quality"; echo "ISSUE25 LAGUNA FP8QK STOPPED"; exit 4; }
fleet_pages
n=0
for q in ${JOB_ORDER:-0 1 1 0}; do
  n=$((n+1)); r=a; [ $n -gt 2 ] && r=b; tag=laguna-qk$q-$r
  fleet_up laguna $tag SGLANG_EXTEND_FP8_QK=$q; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE25 LAGUNA FP8QK STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag identity: server env $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid 2>/dev/null)/environ 2>/dev/null | grep -a '^SGLANG_EXTEND_FP8_QK=' | tr '\n' ' ')| $(grep -a -o -m1 'kv_cache_dtype=[A-Za-z0-9_.]*' $FO/$tag.server.log) | $(grep -a -i -m1 -o 'fp8 kv[^,]\{0,80\}\|kv cache dtype[^,]\{0,60\}' $FO/$tag.server.log | cut -c1-120)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 8192,65536,221184 --runs 2 --label "$tag" --out $FO/$tag-prefill.json > $FO/$tag-prefill.log 2>&1); flog "$tag prefill rc=$?: $(tail -n 4 $FO/$tag-prefill.log | cut -c1-110 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 58000,115000 --suffix-tokens 1,64 --runs 3 --multi-turn --prime-maxtok 16 --label "$tag" --out $FO/$tag-warm.json > $FO/$tag-warm.log 2>&1); flog "$tag warm rc=$?: $(tail -n 5 $FO/$tag-warm.log | cut -c1-110 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  if [ $r = a ]; then
    (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag laguna-qk$q-fp8qk --lengths 32768,131072 --depths 0.1,0.5,0.9 --haystack benchmarks/quality/haystack-platypus.txt --flush > $FO/$tag-needle.log 2>&1); flog "$tag needle rc=$?: $(grep -a -E 'found|MISS|score' $FO/$tag-needle.log | cut -c1-90 | tr '\n' '|')"
    (cd $R && $PY scripts/eval/probe_256k_quality.py --port 23334 --tag $tag --lengths 32768,131072 --out $FO/$tag-quality256k.json > $FO/$tag-quality256k.log 2>&1); flog "$tag reasoning probe rc=$?: $(tail -n 4 $FO/$tag-quality256k.log | cut -c1-140 | tr '\n' '|')"
  fi
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE25 LAGUNA FP8QK DONE"
