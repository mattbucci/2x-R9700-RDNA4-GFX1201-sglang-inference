#!/bin/bash
# usage: prefill_nan_guard_gate.sh <dspark|plain>:<guard|control>...   one boot per arm, poisoned prefill number INJECT
cd "$(dirname "$0")/../.."
PY=$HOME/miniforge3/envs/sglang-triton36-v0523/bin/python
OUT=${OUT:-/data/logs/nanguard}; TREE=${TREE-}; PORT=23334; INJECT=${INJECT:-6}
PROBE=${PROBE:-scripts/eval/prefill_nan_guard_probe.py}
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
for spec in "$@"; do
  preset=${spec%%:*}; arm=${spec##*:}; tag=$preset-$arm; L=$OUT/$tag.log
  envs=(SGLANG_RDNA4_PREFILL_NAN_INJECT=$INJECT)
  [ "$arm" = control ] && envs+=(SGLANG_RDNA4_PREFILL_NAN_GUARD=0)
  [ "$preset" = plain ] && envs+=(INKLING_SPEC=0)
  bash scripts/free_gpu.sh >/dev/null 2>&1; sleep 30
  env "${envs[@]}" ${TREE:+PYTHONPATH=$TREE} PORT=$PORT _ENV_MAX_RUNNING=32 \
    EXTRA_ARGS="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25" \
    setsid bash scripts/launch.sh inkling2 > $L 2>&1 < /dev/null &
  t=0; ok=0
  until [ $ok -ge 3 ]; do
    if curl -s -m 10 -o /dev/null -w '%{http_code}' localhost:$PORT/health | grep -q 200; then ok=$((ok+1)); else ok=0; fi
    grep -qE 'Traceback|GPU Hang|HW Exception|TypeError|Memory access fault' $L && { echo "$tag: BOOT FAILED"; grep -oE '(Traceback|GPU Hang|HW Exception|TypeError|Memory access fault).{0,200}' $L | head -3; continue 2; }
    sleep 5; t=$((t+1)); [ $t -gt 180 ] && { echo "$tag: BOOT TIMEOUT"; continue 2; }
  done
  pid=$(ss -ltnpH "sport = :$PORT" | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  echo "$tag: up, env [$(tr '\0' '\n' < /proc/$pid/environ | grep -E 'PREFILL_NAN|INKLING_SPEC' | paste -sd' ')]"
  $PY $PROBE --port $PORT --expect $arm --out $OUT/$tag.json 2> $OUT/$tag.probe.err
  echo "  log: $(grep -oE 'Prefill of request.{0,120}' $L | head -2 | paste -sd'|') nanwarn=$(grep -c 'NaN detected' $L) traceback=$(grep -c Traceback $L) hang=$(grep -cE 'GPU Hang|HW Exception' $L)"
  [ -s $OUT/$tag.probe.err ] && tail -2 $OUT/$tag.probe.err
done
echo NANGUARD DONE
