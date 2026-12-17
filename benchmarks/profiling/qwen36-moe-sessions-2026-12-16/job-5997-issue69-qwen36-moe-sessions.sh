#!/usr/bin/env bash
# Issue 69, qwen36-moe (FP8 build): the pool record (job 5900) leaves 1.42M tokens at three request slots, so slots are
# affordable here. This is the driver half: the six recorded agent sessions replayed three at a time from an empty
# cache, on the preset as shipped (one request at a time on 8 state slots) and at three request slots with 17 state
# slots, in the order n1 n3 n3 n1. The first boot of each arm also records capabilities and decode at three depths.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-qwen36-moe-sessions}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
RP=${JOB_RP:-/data/qwen4-work/replay}; T=${JOB_TRACES:-/data/fleet-work/traces}; M=${JOB_MODELS:-$HOME/AI/models}
trap fleet_free EXIT
fleet_pages
# The CPU dry run sends nothing to the port.
flush(){ [ "$DRY" = 1 ] && { flog "$1 flush: DRY"; return 0; }; flog "$1 flush: http $(curl -s -o /dev/null -w '%{http_code}' -m 60 -X POST http://127.0.0.1:23334/flush_cache)"; }
for arm in ${JOB_ARMS:-n1-a n3-a n3-b n1-b}; do
  tag=qwen36-moe-$arm; args=(MODEL=$M/Qwen3.6-35B-A3B-FP8); FLEET_LAUNCH_ARGS=""
  case $arm in n3*) FLEET_LAUNCH_ARGS="--max-running 3"; args+=(EXTRA_ARGS="--max-mamba-cache-size 17") ;; esac
  fleet_up qwen36-moe $tag "${args[@]}"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 QWEN36-MOE SESSIONS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pool=$(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2)
  flog "$tag pool $pool tokens | $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--max-running-requests [0-9]+|--max-mamba-cache-size [0-9]+|--cuda-graph-max-bs-decode [0-9]+' | tr '\n' ' ')| $(grep -a -m1 -o 'max_running_requests is capped to [0-9]* by the mamba state cache' $FO/$tag.server.log || echo 'no cap line')"
  case $arm in *-a)
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
    (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')" ;;
  esac
  flush $tag
  $PY -I $RP/sessions_replay.py 23334 $T/q38-smoke.json $FO/$tag-smoke.json --pool $pool --label $tag-smoke > $FO/$tag-smoke.log 2>&1; flog "$tag smoke rc=$?: $(tail -n 1 $FO/$tag-smoke.log | cut -c1-300)"
  flush $tag
  $PY -I $RP/sessions_replay.py 23334 $T/q38-off-3x2.json $FO/$tag-off.json --pool $pool --label $tag-off --timeout 3600 > $FO/$tag-off.log 2>&1; flog "$tag replay rc=$?: $(tail -n 1 $FO/$tag-off.log | cut -c1-420)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
/usr/bin/python3 -I $RP/replay_summary.py $FO off 2>&1 | cut -c1-260
echo "ISSUE69 QWEN36-MOE SESSIONS DONE"
