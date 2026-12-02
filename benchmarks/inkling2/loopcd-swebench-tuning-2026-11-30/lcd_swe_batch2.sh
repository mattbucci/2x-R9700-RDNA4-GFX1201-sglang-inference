#!/bin/bash
# usage: lcd_swe_batch.sh <batch> [arm...]   LoopCD setting search on SWE-bench Lite (omp), 12 instances per batch,
# every arm on the same instances, stock re-run in the batch. Arms: stock s025 s050 s100 g050 (g = guided thinking).
set -uo pipefail
exec 9>&-
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference; cd $R
B=$1; shift
ALL=(stock h025 hg025 f025 a050); TREE=${TREE-}; n=${#ALL[@]}
if [ $# -gt 0 ]; then ARMS=("$@"); else ARMS=(); for ((i=0;i<n;i++)); do ARMS+=("${ALL[$(( (i + B - 1) % n ))]}"); done; fi
LOGD=/data/logs/lcd-swe/b$B; mkdir -p $LOGD
PY=$HOME/miniforge3/envs/sglang-triton36-v0518/bin/python
export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$PATH" SWEBENCH_WORKDIR=/data/swebench-work SWEBENCH_VENVDIR=/data/swebench-venvs
IDS=$(/usr/bin/python3 -I /data/loopcd-work/swe/pick_batch.py $R/evals/swebench/runs/inkling2-omp-v5/scores.jsonl $B)
echo "[b$B $(date +%H:%M)] arms: ${ARMS[*]}"; echo "[b$B] ids: $IDS"
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
SHARDS=3; DIRS=()
for arm in "${ARMS[@]}"; do
  case $arm in
    stock) envs=(INKLING_LOOPCD=0) ;;
    s025) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25) ;;
    s050) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.5) ;;
    s100) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=1.0) ;;
    g050) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.5 SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=1) ;;
    h025) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25) ;;
    hg025) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25 SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING=1) ;;
    h050) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.5) ;;
    f025) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.25) ;;
    a050) envs=(INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_STRENGTH=0.5 SGLANG_RDNA4_INKLING_LOOPCD_ALPHA=0.1) ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  OUT=$R/evals/swebench/runs/inkling2-omp-lcd-$arm-b$B; mkdir -p $OUT; DIRS+=($OUT); L=$LOGD/$arm-server.log
  if [ -s $OUT/predictions.jsonl ]; then echo "[b$B] $arm: predictions exist, skipping rollout"; continue; fi
  bash scripts/free_gpu.sh >/dev/null 2>&1; sleep 30
  env "${envs[@]}" ${TREE:+PYTHONPATH=$TREE} INKLING_LOOPCD_LAZY=0 PORT=23334 _ENV_MAX_RUNNING=32 \
    EXTRA_ARGS="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25" \
    setsid bash scripts/launch.sh inkling2 > $L 2>&1 < /dev/null &
  t=0; ok=0; up=1
  until [ $ok -ge 3 ]; do
    if curl -s -m 10 -o /dev/null -w '%{http_code}' localhost:23334/health | grep -q 200; then ok=$((ok+1)); else ok=0; fi
    grep -qE 'GPU Hang|HW Exception|Memory access fault|Received sigquit' $L && { echo "[b$B] $arm: BOOT FAILED"; up=0; break; }
    sleep 5; t=$((t+1)); [ $t -gt 180 ] && { echo "[b$B] $arm: BOOT TIMEOUT"; up=0; break; }
  done
  [ $up = 1 ] || continue
  pid=$(ss -ltnpH "sport = :23334" | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  echo "[b$B $(date +%H:%M)] $arm up: env [$(tr '\0' '\n' < /proc/$pid/environ | grep -E 'SGLANG_RDNA4_INKLING_LOOPCD' | paste -sd' ')] active [$(grep -oE 'LoopCD active.{0,130}' $L | head -1)]"
  pids=()
  for ((k=0;k<SHARDS;k++)); do
    $PY evals/swebench/run_rollouts.py --model sglang/inkling2 --served-name inkling2 --scaffold omp --out $OUT --skip-existing \
      --timeout 1800 --max-empty-streak 30 --docker --neutral-cues --shard $k/$SHARDS --instance-ids $IDS > $LOGD/$arm-rollout-$k.log 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
  cat $OUT/predictions.*_$SHARDS.jsonl > $OUT/predictions.jsonl.tmp 2>/dev/null && mv $OUT/predictions.jsonl.tmp $OUT/predictions.jsonl
  echo "[b$B $(date +%H:%M)] $arm rollouts rc=$rc preds=$(wc -l < $OUT/predictions.jsonl 2>/dev/null) nonempty=$(grep -c '"model_patch": "[^"]' $OUT/predictions.jsonl 2>/dev/null) faults=$(grep -cE 'GPU Hang|HW Exception|Memory access fault' $L)"
done
bash scripts/free_gpu.sh >/dev/null 2>&1; trap - EXIT
echo "[b$B $(date +%H:%M)] scoring ${#DIRS[@]} cells"
bash evals/swebench/score_cells.sh "${DIRS[@]}" > $LOGD/score.log 2>&1
for try in 1 2 3; do
  miss=(); for d in evals/swebench/runs/inkling2-omp-lcd-*-b[0-9]*; do [ -s $d/predictions.jsonl ] && [ ! -s $d/scores.jsonl ] && miss+=($PWD/$d); done
  [ ${#miss[@]} -eq 0 ] && break
  echo "[b$B $(date +%H:%M)] rescoring ${#miss[@]} cells without scores (try $try)"; sleep 300
  bash evals/swebench/score_cells.sh "${miss[@]}" > $LOGD/score-retry$try.log 2>&1
done
for d in "${DIRS[@]}"; do echo "[b$B] $(basename $d): resolved $(grep -c '"resolved": true' $d/scores.jsonl 2>/dev/null) of $(wc -l < $d/scores.jsonl 2>/dev/null)"; done
echo "[b$B $(date +%H:%M)] BATCH DONE"
