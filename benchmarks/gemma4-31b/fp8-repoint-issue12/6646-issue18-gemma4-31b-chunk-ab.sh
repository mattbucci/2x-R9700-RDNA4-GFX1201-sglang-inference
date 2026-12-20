#!/usr/bin/env bash
# Issue 18: gemma4-31b prefills in 1,024-token chunks (CHUNKED=1024 since the bring-up, no recorded reason). On
# gemma4-12b (job 6640) 8192 cut cold prefill 5 % at 176K and 9 % at 59K with decode, pool and capabilities unchanged.
# Arms --chunked-prefill 1024 / 8192, boots A B B A, live tree, 131K context: capabilities on each arm's first boot,
# deep greedy identity at 32K / 98K requested, cold prefill at 64K / 136K requested (~59K / ~125K tokens), turn cost of
# 2,048 / 8,192 new tokens behind 128K requested (~117K tokens), decode at 128. Watch the KV pool line per arm. The
# preset's AWQ checkpoint is no longer on disk: this boots the compressed-tensors FP8 build (MODEL override, auto quant).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gemma4-31b-chunk}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
P=${JOB_PRESET:-gemma4-31b}; i=0
for c in ${JOB_ARMS:-1024 8192 8192 1024}; do
  i=$((i+1)); tag=$P-c$c-b$i
  FLEET_LAUNCH_ARGS="--chunked-prefill $c" fleet_up $P $tag MODEL=$HOME/AI/models/gemma-4-31b-it-FP8 G4_31B_QUANT=; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 G31B CHUNK A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag served: $(grep -a -m1 -o -E "chunked_prefill_size': [0-9]+" $FO/$tag.server.log) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log)"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,98304 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,139264 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s|median' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 131072 --suffix-tokens 2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 G31B CHUNK A/B DONE"
