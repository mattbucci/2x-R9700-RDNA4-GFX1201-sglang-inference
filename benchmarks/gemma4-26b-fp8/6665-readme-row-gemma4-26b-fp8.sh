#!/usr/bin/env bash
# README row of the gemma4 preset after its repoint to the local FP8 build at 262,144 context (bring-up job 6660: needles
# 9/9 to 229K, caps 5/5, decode 56.6 tok/s short and 50.0 at 198K; the 117K row was noisy, 24..51 tok/s over 3 runs).
# The preset as shipped: capabilities, then the canonical sweep settings (decode_ab, 5 runs, 80 tokens) into the build's
# results.json. 131072 runs twice (once before and once after the 221K row) to settle the noisy row.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/readme-row-gemma4-26b-fp8}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
TAG="$(cat $R/VERSION 2>/dev/null || echo v1.0.0+patches)"
P=gemma4; tag=rebench-$P
fleet_up $P $tag; rc=$?
[ $rc != 0 ] && { flog "no boot rc=$rc"; echo "README ROW STOPPED"; exit 2; }
L=$FO/$tag.server.log; pid=$(cat $FO/$tag.pid)
flog "$P served: $(grep -a -o -m1 "'model_path': '[^']*'" $L | sed 's#.*/##') $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L) $(grep -a -m1 -o -E "'quantization': '[^']*'" $L) $(grep -a -m1 -o -E "'context_length': [0-9]+" $L) $(grep -a -m1 -o -E "'chunked_prefill_size': [0-9]+" $L) $(grep -a -m1 -o -E "'disable_cuda_graph': [A-Za-z]+" $L)"
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
flog "$P caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,32768,131072,221184 --runs 5 --maxtok 80 \
   --label "Gemma 4 26B-A4B FP8 (local build, MoE + SWA, vision + video)" --tag "$TAG" --note "canonical sweep settings, preset as shipped" \
   --results-json $R/benchmarks/gemma4-26b-fp8/results.json --out $FO/$tag.json > $FO/$tag.log 2>&1); rc=$?
flog "$P decode rc=$rc: $(grep -a MEDIAN $FO/$tag.log | cut -c1-70 | tr '\n' '|')"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 131072 --runs 5 --maxtok 80 --label repeat-131072 \
   --out $FO/$tag-repeat131k.json > $FO/$tag-repeat131k.log 2>&1); rc=$?
flog "$P repeat 131072 rc=$rc: $(grep -a MEDIAN $FO/$tag-repeat131k.log | cut -c1-70 | tr '\n' '|')"
flog "$P server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
fleet_down
echo "README ROW DONE"
