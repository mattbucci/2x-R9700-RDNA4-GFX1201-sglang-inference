#!/usr/bin/env bash
# Issue 46 follow-up: job 5970 found the production flag set (32 slots, decode graphs at 20 batch sizes, LoopCD,
# sliding-window pool ratio 0.25) at 0.28 GiB of free device memory after one 58K stream; the hang of this issue
# happened at 0.40 GiB. What gives headroom back, and what does it cost? Same flags and the same request sequence as
# job 5970's second boot, four boots:
#   control       the flags of /data/tools/inkling2-prod/start.sh
#   mem082        memory fraction 0.82 instead of 0.85 (a smaller token pool)
#   graphs10      decode graphs at 10 batch sizes (1 2 3 4 6 8 12 16 24 32) instead of 20
#   mem082-g10    both
# Each boot logs the pool, free memory after graph capture, the least free memory at a late kernel load, VRAM in use
# per card at the end, and throughput at concurrency levels inside and outside the 10-size list.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue46-prod-headroom}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
W=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=64
census(){  # <tag> <phase>: late loads so far (count, distinct kernels, least free memory)
  local n d m
  n=$(grep -a -c 'device-loaded after serving started' $FO/$1.server.log)
  d=$(grep -a -oE "Triton kernel '[^']+' device-loaded" $FO/$1.server.log | sort -u | wc -l)
  m=$(grep -a -oE 'device-loaded after serving started \(free device mem: [0-9.]+' $FO/$1.server.log | grep -oE '[0-9.]+$' | sort -n | head -n 1)
  flog "$1 after $2: $n late loads, $d distinct kernels, least free memory ${m:-n/a} GiB, slow compiles $(grep -a -c 'to compile after serving started' $FO/$1.server.log)"
}
arm(){  # <tag> <concurrency levels> [ENV=VAL ...]
  local tag=$1 levels=$2 rc; shift 2
  fleet_up inkling2 $tag $W "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE46 HEADROOM STOPPED"; exit 2; }
  [ $rc != 0 ] && return 0
  flog "$tag pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | flags [$(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mem-fraction-static [0-9.]+|--max-running-requests [0-9]+|--cuda-graph-max-bs-decode [0-9]+|--cuda-graph-bs-decode( [0-9]+)+' | tr '\n' ' ')] | free after each graph capture: $(grep -a -E 'TP0.*Capture .*CUDA graph end' $FO/$tag.server.log | grep -a -oE 'avail mem=[0-9.]+ GB' | tr '\n' ' ')"
  census $tag boot
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed' $FO/$tag-cap.log | tail -n 1 | cut -c1-80)"
  census $tag capabilities
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  census $tag "one stream to 58K"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 $levels --label $tag-think --out $FO/$tag-conc-think.json > $FO/$tag-conc-think.log 2>&1)
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 $levels --reasoning-effort none --label $tag-answer --out $FO/$tag-conc-answer.json > $FO/$tag-conc-answer.log 2>&1)
  flog "$tag concurrency (thinking rows): $(grep -h 'n=' $FO/$tag-conc-think.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}') | (answer rows): $(grep -h 'n=' $FO/$tag-conc-answer.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}')"
  census $tag "concurrency $levels"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 131072 --depths 0.5 --flush > $FO/$tag-needle.log 2>&1)
  [ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
  flog "$tag deep cold prefill: $(tail -n 2 $FO/$tag-needle.log | head -n 1 | cut -c1-160)"
  census $tag "a cold 131K prefill"
  grep -a -oE "Triton kernel '[^']+' device-loaded after serving started \(free device mem: [0-9.]+ GiB\)" $FO/$tag.server.log | sed -E "s/Triton kernel '([^']+)' device-loaded after serving started \(free device mem: ([0-9.]+) GiB\)/\1 \2/" > $FO/$tag-late-loads.txt
  flog "$tag late loads by kernel (count, least free GiB): $(awk '{c[$1]++; if(!($1 in m)||$2<m[$1])m[$1]=$2} END{for(k in c) printf "%s x%d %.2f; ", k, c[k], m[k]}' $FO/$tag-late-loads.txt | cut -c1-900)"
  flog "$tag vram in use MiB at the end: $(for c in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) / 1048576 )) "; done)| server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), out-of-memory lines $(grep -a -c -i -E 'out of memory|OutOfMemory' $FO/$tag.server.log)"
}
P=(INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32)
X="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"
G="--cuda-graph-bs-decode 1 2 3 4 6 8 12 16 24 32"
LV=1,2,4,5,8,10,16,20,28,32
arm control    $LV "${P[@]}" EXTRA_ARGS="$X"
arm mem082     $LV "${P[@]}" _ENV_MEM=0.82 EXTRA_ARGS="$X"
arm graphs10   $LV "${P[@]}" EXTRA_ARGS="$X $G"
arm mem082-g10 $LV "${P[@]}" _ENV_MEM=0.82 EXTRA_ARGS="$X $G"
fleet_down
echo "ISSUE46 HEADROOM DONE"
