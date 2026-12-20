#!/usr/bin/env bash
# Issue 18: Qwen3.6-27B serving A/B for the extend tile on its head-dim-256 full-attention layers. Kernel sweep 6640z at
# the per-rank shape 12/2/256 under the fp8 QK dot: 32,32,4 runs in 0.79x (4,096 rows behind 88K) and 0.72x (1,024 behind
# 172K) of the served 64,64,4, max abs diff 3-6e-5; qwen36-moe 0.77 / 0.83x. Dev tree /data/sgl-v100-dev11 (live +
# SGLANG_EXTEND_TILE_BY_DIM), preset as shipped (chunk 2048), boots s t256 t256 s: capabilities on each arm's first boot,
# deep greedy identity 32K / 131K, a greedy needle grid (thinking off) 64K / 160K x depth 0.25 / 0.75, cold prefill
# 64K / 192K, turn cost of 256 / 2,048 / 8,192 new tokens behind 192K, decode at 128 and 192K.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-qwen36-27b-tile}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev11/python
[ "$(grep -c '_EXTEND_TILE_BY_DIM\[Lq\]' $DEV/sglang/kernels/ops/attention/extend_attention.py)" = 1 ] || { echo "ISSUE18 QWEN36 TILE REFUSED: dev11 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
P=${JOB_PRESET:-qwen36-27b}; i=0
for arm in ${JOB_ARMS:-s t256 t256 s}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in s) t=;; t256) t=256:32,32,4;; *) echo "bad arm $arm"; exit 1;; esac
  if [ -n "$t" ]; then fleet_up $P $tag SGLANG_EXTEND_TILE_BY_DIM=$t; else fleet_up $P $tag; fi; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 QWEN36 TILE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_EXTEND_TILE_BY_DIM|PYTHONPATH)=' | tr '\n' ' ') active lines $(grep -a -c 'extend tile by head dim active' $FO/$tag.server.log) $(grep -a -m1 -o "chunked_prefill_size': [0-9]*" $FO/$tag.server.log)"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths 65536,163840 --depths 0.25,0.75 \
     --think-off --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(grep -a -iE 'score' $FO/$tag-needle.log | tail -n 1 | cut -c1-80)"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,196608 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 196608 --suffix-tokens 256,2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?: $(grep -a -A3 'TTFT ms' $FO/$tag-extend.log | tail -n 3 | tr -s ' ' | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,196608 --runs 3 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 QWEN36 TILE DONE"
