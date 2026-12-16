#!/usr/bin/env bash
# Issues 69 and 30: qwen38 (DSpark preset) with more than one request slot. The preset serves one request at a time
# on 8 recurrent-state slots. Arms: n1 as shipped; n2 / n3 / n4 request slots with five state slots per request slot
# plus two and decode graphs to that batch size; n3c = n3 with a checkpoint at every prefill chunk and request end
# (level 3) and cost-based state eviction. Every boot records the token pool, the capability probes and decode_ab for
# one request at four depths (issue 30). n1, n3 and n3c replay the same recorded agent sessions (three sessions at a
# time, six in all, thinking-off lane of Qwen4, token counts and waits as recorded) from an empty cache (issue 69).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-qwen38-sessions}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
RP=${JOB_RP:-/data/qwen4-work/replay}; T=${JOB_TRACES:-/data/fleet-work/traces}
trap fleet_free EXIT
fleet_pages
flags(){ case "$1" in
  n1*) echo "1|" ;;
  n2*) echo "2|--max-mamba-cache-size 12 --cuda-graph-max-bs-decode 2" ;;
  n3c*) echo "3|--max-mamba-cache-size 17 --cuda-graph-max-bs-decode 3 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3" ;;
  n3*) echo "3|--max-mamba-cache-size 17 --cuda-graph-max-bs-decode 3" ;;
  n4*) echo "4|--max-mamba-cache-size 22 --cuda-graph-max-bs-decode 4" ;;
  esac; }
for arm in ${JOB_ARMS:-n1-a n3-a n3c-a n2-a n4-a n3c-b n3-b}; do
  f=$(flags $arm); slots=${f%%|*}; extra=${f#*|}; tag=qwen38-$arm; args=(); [ -n "$extra" ] && args=(EXTRA_ARGS="$extra")
  FLEET_LAUNCH_ARGS=""; [ $slots != 1 ] && FLEET_LAUNCH_ARGS="--max-running $slots"
  fleet_up qwen38 $tag "${args[@]}"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 QWEN38 SESSIONS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pool=$(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2)
  flog "$tag pool $pool tokens | $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--max-running-requests [0-9]+|--max-mamba-cache-size [0-9]+|--cuda-graph-max-bs-decode [0-9]+|--radix-eviction-policy [a-z_]+|--hybrid-cache-checkpoints-level [0-9]+' | tr '\n' ' ')| $(grep -a -i -m2 -o 'mamba[^,]\{0,80\}pool[^,]\{0,60\}\|max_mamba_cache_size=[0-9]*' $FO/$tag.server.log | tr '\n' ' ' | cut -c1-200)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  case $arm in n1*|n3*)
    flog "$tag flush: http $(curl -s -o /dev/null -w '%{http_code}' -m 60 -X POST http://127.0.0.1:23334/flush_cache)"
    $PY -I $RP/sessions_replay.py 23334 $T/q38-smoke.json $FO/$tag-smoke.json --pool $pool --label $tag-smoke > $FO/$tag-smoke.log 2>&1; flog "$tag smoke rc=$?: $(tail -n 1 $FO/$tag-smoke.log | cut -c1-300)"
    flog "$tag flush: http $(curl -s -o /dev/null -w '%{http_code}' -m 60 -X POST http://127.0.0.1:23334/flush_cache)"
    $PY -I $RP/sessions_replay.py 23334 $T/q38-off-3x2.json $FO/$tag-off.json --pool $pool --label $tag-off --timeout 3600 > $FO/$tag-off.log 2>&1; flog "$tag replay rc=$?: $(tail -n 1 $FO/$tag-off.log | cut -c1-420)" ;;
  esac
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
/usr/bin/python3 -I $RP/replay_summary.py $FO off 2>&1 | cut -c1-260
echo "ISSUE69 QWEN38 SESSIONS DONE"
