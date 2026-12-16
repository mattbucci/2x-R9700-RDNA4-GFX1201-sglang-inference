#!/usr/bin/env bash
# Issue 53, second half: the needle grid under decode graphs on the three presets (natural haystack, greedy, cold
# cache before every cell), and one concurrency pass per arm where the preset serves more than one request.
# The eager boot repeats the needle grid only when a graph cell misses (the control that tells a graph miss from a
# model miss). qwen36-27b and qwen3vl-32b run their FP8 checkpoints (the AWQ ones are no longer on disk).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue53-needle}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-~/AI/models}
trap fleet_free EXIT
fleet_pages
needle(){  # <tag> <lengths> <depths>
  local tag=$1 rc
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag --haystack benchmarks/quality/haystack-platypus.txt --lengths $2 --depths $3 --flush > $FO/$tag.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag.json ] && mv $R/benchmarks/quality/$tag.json $FO/$tag.json
  flog "$tag rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag.json 2>&1 | cut -c1-420)"
}
grid(){  # <tag> <grid>; returns 0 when every cell was found
  local tag=$1 g i=0 ok=0
  for g in $2; do i=$((i+1)); needle $tag-needle$i ${g%%:*} ${g##*:}; /usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle$i.json > /dev/null 2>&1 || ok=1; done
  return $ok
}
conc(){  # <tag> <levels>
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 $2 --label $1 --out $FO/$1-conc.json > $FO/$1-conc.log 2>&1)
  flog "$1 concurrency rc=$?: $(grep -h 'n=' $FO/$1-conc.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}')"
}
state(){ flog "$1 graph capture: $(grep -a -m1 -oE 'Capture target decode CUDA graph end.*' $FO/$1.server.log | cut -c1-140); decode batches cuda graph True $(grep -a -c 'cuda graph: True' $FO/$1.server.log), False $(grep -a -c 'cuda graph: False' $FO/$1.server.log); faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$1.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$1.server.log)"; }
run(){  # <preset> <grid: "lengths:depths ..."> <concurrency levels or -> [ENV=VAL ...]
  local preset=$1 g=$2 levels=$3 tag rc miss=1; shift 3
  tag=$preset-graph
  fleet_up $preset $tag FORCE_CUDA_GRAPH=1 "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE53 NEEDLE STOPPED"; exit 2; }
  if [ $rc = 0 ]; then
    grid $tag "$g" && miss=0
    [ $levels != - ] && conc $tag $levels
    state $tag
  fi
  flog "$preset graph arm: $([ $miss = 0 ] && echo 'every needle cell found' || echo 'a cell missed or the boot failed: the eager arm repeats the grid')"
  [ $levels = - ] && [ $miss = 0 ] && return 0
  tag=$preset-eager
  fleet_up $preset $tag DISABLE_CUDA_GRAPH=1 "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE53 NEEDLE STOPPED"; exit 2; }
  [ $rc != 0 ] && return 0
  [ $miss = 1 ] && grid $tag "$g"
  [ $levels != - ] && conc $tag $levels
  state $tag
}
run gemma4-12b  "8192,32768,131072:0.1,0.5,0.9 240000:0.5" 1,2,4,8
run qwen36-27b  "32768,131072,160000:0.1,0.5,0.9"          -       MODEL=$M/Qwen3.6-27B-FP8   # FP8 pool is 176,940 tokens
run qwen3vl-32b "8192,24000:0.1,0.5,0.9"                   1,2,4,8 MODEL=$M/Qwen3-VL-32B-FP8
fleet_down
echo "ISSUE53 NEEDLE DONE"
