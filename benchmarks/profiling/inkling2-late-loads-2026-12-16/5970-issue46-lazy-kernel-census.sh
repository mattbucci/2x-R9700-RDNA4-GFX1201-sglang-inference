#!/usr/bin/env bash
# Issue 46: which Triton kernels does an Inkling 2 server load onto the GPU only after serving has started, and how
# much free device memory does each load find? SGLang's load watch logs every such load when its warning threshold
# is raised (SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=64). Two boots: the preset as shipped, and the production
# flags (32 slots, LoopCD, stripped thinking cache, sliding-window pool ratio 0.25) on the test port.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue46-lazy-kernels}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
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
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE46 CENSUS STOPPED"; exit 2; }
  [ $rc != 0 ] && return 0
  flog "$tag memory per card: $(grep -a -oE 'Memory pool end\. +avail mem=[0-9.]+ GB' $FO/$tag.server.log | head -n 1); $(grep -a -oE 'Capture target decode CUDA graph end.*' $FO/$tag.server.log | head -n 1 | cut -c1-150)"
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
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
}
arm preset 1,2,3,4
arm prod   1,2,4,8,16,32 INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 EXTRA_ARGS="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"
fleet_down
echo "ISSUE46 CENSUS DONE"
