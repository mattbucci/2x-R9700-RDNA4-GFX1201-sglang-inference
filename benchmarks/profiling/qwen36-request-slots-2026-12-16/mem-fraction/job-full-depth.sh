#!/usr/bin/env bash
# Issue 30 follow-up, full depth: qwen36-27b FP8 at --mem-fraction 0.85 boots a 279,787-token pool and held capabilities,
# a 198K cold prefill, decode at 176K and a needle at 210K with 2.9 GB of VRAM left per card (job 5908). Before the
# preset takes 0.85 for the FP8 build this job fills the declared context: a natural needle at about 258K input tokens
# (two depths, flushed), then the capability suite again on the same boot (the image and video requests run after the
# memory high-water mark), with VRAM and the server log's out-of-memory count.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue30-qwen36-27b-full-depth}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}; tag=qwen36-27b-m85-full
trap fleet_free EXIT
fleet_pages
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$d $(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB  "; done; }
FLEET_LAUNCH_ARGS="--mem-fraction 0.85"
fleet_up qwen36-27b $tag MODEL=$M/Qwen3.6-27B-FP8; rc=$?
[ $rc = 0 ] || { flog "boot rc=$rc: stopping"; echo "ISSUE30 QWEN36-27B FULL DEPTH STOPPED"; exit 2; }
flog "$tag pool $(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2) tokens | VRAM at boot: $(vram)"
(cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths ${JOB_LEN:-242000} --depths 0.1,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
[ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-400)"
flog "$tag VRAM after the deep needle: $(vram)"
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps after the deep requests rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,285000 --runs 2 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
flog "$tag VRAM at the end: $(vram)"
flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), out-of-memory lines $(grep -a -c -i -E 'out of memory|OutOfMemory' $FO/$tag.server.log), refused for length $(grep -a -c -E 'exceeds the maximum allowed length|is longer than the model' $FO/$tag.server.log)"
fleet_down
echo "ISSUE30 QWEN36-27B FULL DEPTH DONE"
