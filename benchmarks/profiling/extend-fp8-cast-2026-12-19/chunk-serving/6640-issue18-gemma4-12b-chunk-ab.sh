#!/usr/bin/env bash
# Issue 18: gemma4-12b prefills in 1,024-token chunks (CHUNKED=1024 since the April bring-up, no recorded reason;
# most presets use 4,096-8,192). A 176K prompt is ~172 chunks, each re-reading the whole cached prefix on the 8
# global layers (head dim 512, one KV head); cold prefill reads ~570 tok/s at 176K against ~1,010 for qwen36-27b.
# Arms --chunked-prefill 1024 / 4096 / 8192, boots A B C C B A, live tree: capabilities on each arm's first boot,
# deep greedy identity at 32K / 131K (chunk boundaries move the extend kernel's prefix splits, so replies may
# drift), cold prefill at 64K / 192K, turn cost of 2,048 / 8,192 new tokens behind 192K, decode at 128.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gemma4-12b-chunk}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
P=${JOB_PRESET:-gemma4-12b}; i=0
for c in ${JOB_ARMS:-1024 4096 8192 8192 4096 1024}; do
  i=$((i+1)); tag=$P-c$c-b$i
  FLEET_LAUNCH_ARGS="--chunked-prefill $c" fleet_up $P $tag; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 CHUNK A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag served: $(grep -a -m1 -o -E "chunked_prefill_size': [0-9]+" $FO/$tag.server.log) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log)"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,196608 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s|median' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 196608 --suffix-tokens 2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4 5 6; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 CHUNK A/B DONE"
