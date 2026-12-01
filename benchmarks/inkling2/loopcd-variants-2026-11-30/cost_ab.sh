#!/bin/bash
# usage: cost_ab.sh <dspark|plain> <round> <arm>...   arms: off on lazy
# FAST=1 keeps the canonical sweep, cold prefill, the concurrency sweep (CONC) and the round-1 behaviour checks.
# One boot per arm at the production shape; decode sweeps (thinking rows, answer rows), cold prefill, accept length
# and the concurrency sweep. Receipts: $OUT/<preset>-<arm>-r<round>-*.json
cd /home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference
PY=${PY:-$HOME/miniforge3/envs/sglang-triton36-v0523/bin/python}
OUT=${OUT:-/data/logs/loopcd/cost}
TREE=${TREE-}
PORT=23334
mkdir -p $OUT
preset=$1; round=$2; shift 2
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
for arm in "$@"; do
  case $arm in
    off) envs=() ;;
    on)  envs=(SGLANG_RDNA4_INKLING_LOOPCD=1) ;;
    lazy) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_LAZY=1) ;;
    hid) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden) ;;
    hidg) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=1) ;;
    fix) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25) ;;
    alpha) envs=(SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_ALPHA=0.1) ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  [ "$preset" = plain ] && envs+=(INKLING_SPEC=0)
  tag=$preset-$arm-r$round; L=$OUT/$tag.log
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
  echo "== $tag up (pid $pid) $(date +%H:%M): env [$(tr '\0' '\n' < /proc/$pid/environ | grep -E 'INKLING_LOOPCD|INKLING_SPEC' | paste -sd' ')] $(grep -oE 'Inkling 2 LoopCD active.{0,90}' $L | head -1) $(grep -oE 'available_gpu_mem=[0-9.]+ GB' $L | tail -1)"
  # 1. canonical sweep: EOS, default reasoning (thinking rows), 5 runs
  $PY scripts/bench/decode_ab.py --port $PORT --contexts 128,8192,65536,221184 --runs 5 --maxtok 80 --label $tag-canonical \
      --note "canonical 4-point sweep, production shape (32 slots), default reasoning" --out $OUT/$tag-canonical.json 2>&1 | grep -E "median|ctx|input" | cut -c1-200
  # 2. answer rows: reasoning effort none, 256 tokens, fixed length
  [ -n "${FAST:-}" ] || $PY scripts/bench/decode_ab.py --port $PORT --contexts 128,8192,65536 --runs 5 --maxtok 256 --ignore-eos --reasoning-effort none --label $tag-answer \
      --note "answer rows (reasoning effort none), 256 tokens ignore-eos, production shape" --out $OUT/$tag-answer.json 2>&1 | grep -E "median|ctx|input" | cut -c1-200
  # 3. cold prefill
  $PY scripts/bench/prefill_ttft.py --port $PORT --contexts 8192,65536 --runs 2 --label $tag-prefill --out $OUT/$tag-prefill.json 2>&1 | tail -3 | cut -c1-200
  # 4. accept length on answer rows and on default reasoning (DSpark only)
  if [ "$preset" = dspark ] && [ -z "${FAST:-}" ]; then
    $PY scripts/bench/spec_accept_probe.py --port $PORT --haystack benchmarks/quality/haystack-platypus.txt --doc-chars 24000,190000 \
        --reasoning-effort none --label $tag-accept-answer --out $OUT/$tag-accept-answer.json 2>&1 | grep POOLED
    $PY scripts/bench/spec_accept_probe.py --port $PORT --haystack benchmarks/quality/haystack-platypus.txt --doc-chars 24000,190000 \
        --label $tag-accept-thinking --out $OUT/$tag-accept-thinking.json 2>&1 | grep POOLED
  fi
  # 5. concurrency: thinking rows, then answer rows
  $PY -I scripts/bench/concurrent_decode.py $PORT ${CONC:-1,4,8,16,32} --label $tag-conc-thinking --out $OUT/$tag-conc-thinking.json
  [ -n "${FAST:-}" ] || $PY -I scripts/bench/concurrent_decode.py $PORT 1,4,8,16,32 --reasoning-effort none --label $tag-conc-answer --out $OUT/$tag-conc-answer.json
  # 6. behaviour on the first round: capabilities, natural needle
  if [ "$round" = 1 ]; then
    $PY scripts/eval/validate_capabilities.py --port $PORT > $OUT/$tag-capabilities.txt 2>&1; tail -1 $OUT/$tag-capabilities.txt | cut -c1-200
    $PY scripts/eval/needle_haystack_probe.py --port $PORT --tag inkling2-loopcd-$tag-needle --lengths 8192,32768,131072 --depths 0.1,0.5,0.9 \
        --haystack benchmarks/quality/haystack-platypus.txt --temperature default --flush --max-tokens 4096 > $OUT/$tag-needle.txt 2>&1
    tail -2 $OUT/$tag-needle.txt | cut -c1-200
  fi
  # 7. paired answer quality: ARC-Challenge and HumanEval, greedy, 32 at a time (HumanEval is scored after the run)
  if [ -z "${FAST:-}" ] && { [ "$preset" = dspark ] || [ "$round" = 1 ]; }; then
    $PY -I scripts/eval/loopcd_quality_probe.py collect --port $PORT --label $tag --data /data/logs/loopcd/data --out $OUT/$tag-quality.json
  fi
  echo "  lazy: $(grep -oE 'Inkling 2 lazy LoopCD: [0-9]+ steps.{0,60}' $L | tail -1)"
  echo "  log: unguided=$(grep -c 'served unguided' $L) hang=$(grep -cE 'GPU Hang|HW Exception' $L) traceback=$(grep -c Traceback $L) $(date +%H:%M)"
done
echo COST DONE
