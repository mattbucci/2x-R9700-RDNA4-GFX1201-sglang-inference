#!/bin/bash
# usage: inkling2_loopcd_gate.sh <dspark|plain> <arm>...   arms: off s0 on lazy ref one, and the repeat boots off2 s0b
# One boot per arm at the production shape, measured through scripts/eval/inkling2_loopcd_probe.py; raw receipts
# under OUT. PARTS picks what a boot collects: "collect" (fingerprints, every arm) and "streams" (continuation
# streams, arms on and off; run on before off, the stock server replays the guided server's streams).
# "think" (thinking-then-answer streams, arms lazy, on, then off) gates lazy mode.
# TREE= a python/ directory serves that tree instead of the installed one (it needs a rust/ sibling).
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniforge3/envs/sglang-triton36-v0523/bin/python}
OUT=${OUT:-/data/logs/loopcd}
TREE=${TREE-}
PARTS=${PARTS:-collect streams}
PROBE=${PROBE:-scripts/eval/inkling2_loopcd_probe.py}
PORT=23334
# The gates were written for thinking rows excluded; the launcher now guides them by default in logit mode.
export SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=${SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING:-0}
preset=$1; shift
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
mkdir -p $OUT
for arm in "$@"; do
  collect_args=()
  case $arm in
    off|off2) envs=() ;;
    s0|s0b)  envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0) ;;
    on)  envs=(SGLANG_RDNA4_INKLING_LOOPCD=1) ;;
    lazy) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_LAZY=1) ;;
    lazyref) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_LAZY=1 SGLANG_RDNA4_INKLING_LOOPCD_DEBUG=reference) ;;
    ref) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_DEBUG=reference) ;;
    one) envs=(SGLANG_RDNA4_INKLING_LOOPCD_DEBUG=one_pass) ;;
    # patch 153: fixed strength, the plausibility cutoff, a request's own strength (the server keeps 0.5), hidden mode
    fix) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25) ;;
    alpha) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_ALPHA=0.1) ;;
    req025) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1); collect_args=(--request-strength 0.25) ;;
    req0) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1); collect_args=(--request-strength 0) ;;
    hid) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden) ;;
    hid0) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0) ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  [ "$preset" = plain ] && envs+=(INKLING_SPEC=0)
  tag=$preset-$arm; L=$OUT/$tag.log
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
  echo "$tag up (pid $pid): env [$(tr '\0' '\n' < /proc/$pid/environ | grep -E 'INKLING_LOOPCD|INKLING_SPEC' | paste -sd' ')]"
  echo "  $(grep -oE 'Inkling 2 (LoopCD active|DEBUG).{0,110}' $L | head -2 | paste -sd'|')"
  echo "  $(grep -oE 'SWAKVPool mem usage.{0,90}' $L | head -2 | paste -sd'|') $(grep -oE 'full size: [0-9]+, swa size: [0-9]+' $L | head -1) $(grep -oE 'available_gpu_mem=[0-9.]+ GB' $L | tail -1)"
  : > $OUT/$tag.probe.err
  case " $PARTS " in *" collect "*)
    $PY $PROBE collect --port $PORT --label $tag "${collect_args[@]}" --out $OUT/$tag.json 2>> $OUT/$tag.probe.err | tail -1 ;;
  esac
  case " $PARTS " in *" streams "*)
    case $arm in
      on)  $PY $PROBE streams --port $PORT --label $tag --out $OUT/$tag-streams.json 2>> $OUT/$tag.probe.err | tail -1 ;;
      off) $PY $PROBE streams --port $PORT --label $tag --replay $OUT/$preset-on-streams.json \
             --out $OUT/$tag-streams.json 2>> $OUT/$tag.probe.err | tail -1 ;;
    esac ;;
  esac
  # think: a thinking block and the rows behind it, for lazy mode; run lazy (and on) before off
  case " $PARTS " in *" think "*)
    case $arm in
      on|lazy|ref|lazyref) $PY $PROBE streams --set think --new-tokens ${THINK_TOKENS:-320} --port $PORT --label $tag \
                 --out $OUT/$tag-think.json 2>> $OUT/$tag.probe.err | tail -1 ;;
      off) for src in lazy on; do
             [ -f $OUT/$preset-$src-think.json ] && $PY $PROBE streams --set think --new-tokens ${THINK_TOKENS:-320} \
               --port $PORT --label $tag --replay $OUT/$preset-$src-think.json \
               --out $OUT/$tag-think-of-$src.json 2>> $OUT/$tag.probe.err | tail -1
           done ;;
    esac ;;
  esac
  grep -qE 'Traceback|Error' $OUT/$tag.probe.err && { echo "  PROBE ERROR: $(grep -E 'Error' $OUT/$tag.probe.err | tail -1)"; }
  echo "  lazy: $(grep -oE 'Inkling 2 lazy LoopCD.{0,150}' $L | tail -3 | paste -sd'|')"
  echo "  log: unguided=$(grep -c 'served unguided' $L) hang=$(grep -cE 'GPU Hang|HW Exception' $L) traceback=$(grep -c Traceback $L)"
done
echo GATE DONE
