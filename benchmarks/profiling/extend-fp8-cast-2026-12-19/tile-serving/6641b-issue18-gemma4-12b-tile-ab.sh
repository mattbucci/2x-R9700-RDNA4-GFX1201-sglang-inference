#!/usr/bin/env bash
# Issue 18: Gemma 4 12B serving A/B for the extend tile on the head-dim-512 global layers. Kernel sweeps 6639z / 6640z:
# 16,16,4 runs the served 64,64,4 shape in 0.42-0.43x the time (max abs diff 3-6e-5; 16,32,4 0.49x), 16,64,4 in 0.82x
# bit-identical (BLOCK_N 64 keeps the reduction order). Global attention is ~280 s of the 310 s cold prefill at 176K.
# Dev tree /data/sgl-v100-dev11 (live + SGLANG_EXTEND_TILE_BY_DIM, head dim 512 only; the sliding layers keep 64,64,4),
# preset chunk 8192 (adopted from job 6640; job 6641 was stopped because its first boot predated that change), boots
# s t16 t64 t64 t16 s: capabilities on each arm's first boot, deep greedy identity 32K / 131K, a greedy needle grid
# 64K / 160K x depth 0.25 / 0.75, cold prefill 64K / 192K, turn cost of 2,048 / 8,192 new tokens behind 192K, decode
# at 128.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gemma4-12b-tile2}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev11/python
[ "$(grep -c '_EXTEND_TILE_BY_DIM\[Lq\]' $DEV/sglang/kernels/ops/attention/extend_attention.py)" = 1 ] || { echo "ISSUE18 GEMMA TILE REFUSED: dev11 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
P=${JOB_PRESET:-gemma4-12b}; i=0
for arm in ${JOB_ARMS:-s t16 t64 t64 t16 s}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in s) t=;; t16) t=512:16,16,4;; t32) t=512:16,32,4;; t64) t=512:16,64,4;; *) echo "bad arm $arm"; exit 1;; esac
  if [ -n "$t" ]; then fleet_up $P $tag SGLANG_EXTEND_TILE_BY_DIM=$t; else fleet_up $P $tag; fi; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 GEMMA TILE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_EXTEND_TILE_BY_DIM|PYTHONPATH)=' | tr '\n' ' ') active lines $(grep -a -c 'extend tile by head dim active' $FO/$tag.server.log)"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths 65536,163840 --depths 0.25,0.75 \
     --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(grep -a -iE 'score|pass' $FO/$tag-needle.log | tail -n 2 | cut -c1-120 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,196608 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s|median' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 196608 --suffix-tokens 2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?: $(grep -a -A2 'TTFT ms' $FO/$tag-extend.log | tail -n 2 | tr -s ' ' | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4 5 6; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 GEMMA TILE DONE"
