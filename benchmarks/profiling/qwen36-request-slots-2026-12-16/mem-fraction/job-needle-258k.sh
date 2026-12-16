#!/usr/bin/env bash
# Issue 30 follow-up, the deep needle again: job 5910-...-full-depth asked for --lengths 242000, which the tokenizer
# counts as 264,042 input tokens, and the server refused it for length (the context is 262,144). The haystack's
# ratio is not linear, so the length is now taken from an offline count with the model's tokenizer:
# --lengths 238000 is 258,311 input tokens (2,048 output tokens on top stay inside the context).
# qwen36-27b FP8 at --mem-fraction 0.85: needle at two depths, flushed, then the capability suite on the same boot.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue30-qwen36-27b-needle-258k}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}; tag=qwen36-27b-m85-258k
trap fleet_free EXIT
fleet_pages
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$d $(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB  "; done; }
FLEET_LAUNCH_ARGS="--mem-fraction 0.85"
fleet_up qwen36-27b $tag MODEL=$M/Qwen3.6-27B-FP8; rc=$?
[ $rc = 0 ] || { flog "boot rc=$rc: stopping"; echo "ISSUE30 QWEN36-27B NEEDLE 258K STOPPED"; exit 2; }
flog "$tag pool $(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2) tokens | VRAM at boot: $(vram)"
(cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 238000 --depths 0.1,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
[ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-400)"
flog "$tag VRAM after the deep needle: $(vram)"
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps after the deep requests rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
flog "$tag VRAM at the end: $(vram)"
flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), out-of-memory lines $(grep -a -c -i -E 'out of memory|OutOfMemory' $FO/$tag.server.log), refused for length $(grep -a -c -E 'exceeds the maximum allowed length|is longer than the model' $FO/$tag.server.log)"
fleet_down
echo "ISSUE30 QWEN36-27B NEEDLE 258K DONE"
