#!/usr/bin/env bash
# Issue 30: pool record of the Qwen3.6 DeltaNet presets at 1 / 2 / 4 request slots. Both presets declare 8 running
# requests on 8 recurrent-state slots; under extra_buffer the server needs five state slots per request and caps the
# request slots to what the state cache holds. Arms per preset (FP8 checkpoints): ship = the preset as launched;
# n1 / n2 / n4 = that many request slots with five state slots per request slot plus two. Every boot records the cap
# line, the state-cache and KV-pool sizes, memory left after the pools, the capability probes and decode_ab for one
# request at three depths. qwen38 is covered by the issue 69 job, qwen4 by its tuning lanes.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue30-qwen36-pool}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}
trap fleet_free EXIT
fleet_pages
flags(){ case "$1" in
  ship) echo "0|" ;;
  n1) echo "1|--max-mamba-cache-size 7" ;;
  n2) echo "2|--max-mamba-cache-size 12" ;;
  n4) echo "4|--max-mamba-cache-size 22" ;;
  esac; }
run(){
  local preset=$1 model=$2 arm f slots extra tag args rc pool
  for arm in ${JOB_ARMS:-ship n1 n2 n4}; do
    f=$(flags $arm); slots=${f%%|*}; extra=${f#*|}; tag=$preset-$arm; args=(MODEL=$model); [ -n "$extra" ] && args+=(EXTRA_ARGS="$extra")
    FLEET_LAUNCH_ARGS=""; [ $slots != 0 ] && FLEET_LAUNCH_ARGS="--max-running $slots"
    fleet_up $preset $tag "${args[@]}"; rc=$?
    [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE30 QWEN36 POOL STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    pool=$(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2)
    flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--max-running-requests [0-9]+|--max-mamba-cache-size [0-9]+|--quantization [a-z_-]+' | tr '\n' ' ')"
    flog "$tag pool $pool tokens | $(grep -a -m1 -o 'max_running_requests is capped to [0-9]* by the mamba state cache ([^)]*)' $FO/$tag.server.log || echo 'no cap line')"
    flog "$tag $(grep -a -m1 -o 'Mamba Cache is allocated.*' $FO/$tag.server.log | cut -c1-220)"
    flog "$tag $(grep -a -m1 -o 'KV Cache is allocated.*' $FO/$tag.server.log | cut -c1-120) | $(grep -a -o 'Memory pool end. avail mem=[0-9.]* GB' $FO/$tag.server.log | sort -u | tr '\n' ' ')"
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
    (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-160 | tr '\n' '|')"
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
  done
}
run qwen36-27b $M/Qwen3.6-27B-FP8
run qwen36-moe $M/Qwen3.6-35B-A3B-FP8
fleet_down
echo "ISSUE30 QWEN36 POOL DONE"
