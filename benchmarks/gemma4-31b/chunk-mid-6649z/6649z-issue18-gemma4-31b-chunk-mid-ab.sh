#!/usr/bin/env bash
# Issue 18: gemma4-31b (now the local FP8 build, issue #12) prefills in 1,024-token chunks. Job 6646: chunk 8192 runs
# out of memory at the first long request (MEM 0.92, KV pool 348,563 tokens: GPU 0 had 44 MiB free); chunk 1024 cold
# prefill 90.5 s at 58.7K tokens and 335.5 s at 124.8K. This tries the middle sizes at the preset's memory fraction.
# Boots c1024 c2048 c4096 c4096 c2048 c1024, preset as shipped plus --chunked-prefill: KV pool line; greedy identity at
# 32K requested; cold prefill at 64K / 136K requested; turn cost of 2,048 / 8,192 new tokens behind 128K requested;
# decode at 128; OOM and traceback counts.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gemma4-31b-chunk-mid}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
P=${JOB_PRESET:-gemma4-31b}; i=0
for c in ${JOB_ARMS:-1024 2048 4096 4096 2048 1024}; do
  i=$((i+1)); tag=$P-c$c-b$i
  FLEET_LAUNCH_ARGS="--chunked-prefill $c" fleet_up $P $tag; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 G31B CHUNK-MID A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag served: $(grep -a -m1 -o -E "chunked_prefill_size': [0-9]+" $FO/$tag.server.log) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) $(grep -a -m1 -o "'model_path': '[^']*'" $FO/$tag.server.log | sed 's#.*/##')"
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,139264 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 131072 --suffix-tokens 2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?: $(grep -a -A3 'TTFT ms' $FO/$tag-extend.log | tail -n 2 | tr -s ' ' | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4 5 6; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 G31B CHUNK-MID A/B DONE"
