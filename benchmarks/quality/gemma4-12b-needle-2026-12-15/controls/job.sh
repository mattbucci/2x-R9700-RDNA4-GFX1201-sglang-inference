#!/usr/bin/env bash
# Issue 73: gemma4-12b (AWQ, FP8 KV) finds the natural-haystack needle through 102K input tokens and misses it from
# 123K. Two controls on the same cells (depth 0.5, greedy, cold cache): the AWQ weights with a BF16 KV cache, and the
# BF16 checkpoint with the preset's FP8 KV cache. A cell that passes on one arm names the cause; misses on both leave
# the checkpoint itself. The first cell (102K) is the one both arms should find.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue73-gemma12b-needle}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}
trap fleet_free EXIT
fleet_pages
arm(){  # <tag> [ENV=VAL ...]
  local tag=$1 rc; shift
  fleet_up gemma4-12b $tag FORCE_CUDA_GRAPH=1 "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE73 NEEDLE CONTROLS STOPPED"; exit 2; }
  [ $rc != 0 ] && return 0
  flog "$tag server: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/cmdline 2>/dev/null | grep -A1 -E -- '--(kv-cache-dtype|quantization|model-path)' | grep -v '^--$' | sed 's#.*/##' | tr '\n' ' ')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 98304,118000,124000,128000 --depths 0.5 --flush > $FO/$tag-needle.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
  flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-420)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log)"
}
arm awq-bf16kv KV_DTYPE=auto
arm bf16-fp8kv MODEL=$M/gemma-4-12B-it-BF16 G4_12B_QUANT=
fleet_down
echo "ISSUE73 NEEDLE CONTROLS DONE"
