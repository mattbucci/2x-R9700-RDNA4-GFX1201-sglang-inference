#!/usr/bin/env bash
# Issue 33 follow-up 9. With the overlap schedule on, Laguna's repeated greedy request (1 new token on a cached
# prompt) writes a different text from the run before it (20 new tokens on a cached prefix); with it off all runs
# agree. Prefill token counts and first-token logprobs are the same in both arms. Which part carries it: three
# boots with overlap on, each with one lever off, four repeated runs at two depths, text hash per run.
#   nosplit  EXTEND_SPLITKV_MAX=0   cached-turn prefix walk on the serial extend kernel (no patch 107 / 110 path)
#   eager    DISABLE_CUDA_GRAPH=1   no decode or prefill graphs
#   bf16kv   KV_DTYPE=bf16          KV cache in bf16
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-laguna-overlap-levers}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
for arm in nosplit:EXTEND_SPLITKV_MAX=0 eager:DISABLE_CUDA_GRAPH=1 bf16kv:KV_DTYPE=bf16; do
  tag=laguna-on-${arm%%:*}; e=${arm#*:}
  fleet_up laguna $tag ENABLE_OVERLAP_SCHEDULE=1 $e; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 LAGUNA LEVERS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag flags [$(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--disable-overlap-schedule|--disable-decode-cuda-graph|--kv-cache-dtype [a-z0-9_]+|--cuda-graph-max-bs-decode [0-9]+' | tr '\n' ' ')] split-KV max tokens $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/environ | grep -a '^SGLANG_EXTEND_SPLITKV_MAX_TOKENS=' | cut -d= -f2)"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192 --runs 4 --maxtok 128 --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag repeat runs rc=$?: $(grep -a 'MEDIAN' $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  [ "$DRY" = 1 ] || flog "$tag text hash by run: $(/usr/bin/python3 -I -c 'import json,sys; print(" | ".join(str(p["input_len"]) + ": " + " ".join(x[:6] for x in p["runs_text_sha"]) for p in json.load(open(sys.argv[1]))["points"]))' $FO/$tag-decode.json 2>&1 | cut -c1-200)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 LAGUNA LEVERS DONE"
