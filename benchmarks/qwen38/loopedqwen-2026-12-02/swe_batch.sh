#!/bin/bash
# usage: swe_batch.sh <batch> <arm>...   looped Qwen3.8 on SWE-bench Lite (omp), 12 instances per batch,
# every arm on the same instances with stock re-run in the batch. Arms: stock t2 t2cd t3 t3cd.
set -uo pipefail
exec 9>&-
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference; cd $R
B=$1; shift; ARMS=("$@")
C=SGLANG_RDNA4_QWEN38_LOOP_CKPT=/data/untrusted/looped-qwen38-adapter-v31/ckpt_200.safetensors
LOGD=/data/logs/loopq/swe-b$B; mkdir -p $LOGD
PY=$HOME/miniforge3/envs/sglang-triton36-v0518/bin/python
export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$PATH" SWEBENCH_WORKDIR=/data/swebench-work SWEBENCH_VENVDIR=/data/swebench-venvs
IDS=$(/usr/bin/python3 -I /data/loopcd-work/swe/pick_batch.py $R/evals/swebench/runs/qwen38-omp-v5/scores.jsonl $B)
echo "[b$B $(date +%H:%M)] arms: ${ARMS[*]}"; echo "[b$B] ids: $IDS"
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
SHARDS=3; DIRS=()
for arm in "${ARMS[@]}"; do
  case $arm in
    stock) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=1) ;;
    t2) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=2 $C) ;;
    t2cd) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=2 $C SGLANG_RDNA4_QWEN38_LOOP_CD=0.25 SGLANG_RDNA4_QWEN38_LOOP_CD_REF=first) ;;
    t3) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=3 $C) ;;
    t3cd) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=3 $C SGLANG_RDNA4_QWEN38_LOOP_CD=0.15) ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  OUT=$R/evals/swebench/runs/qwen38-omp-loop-$arm-b$B; mkdir -p $OUT; DIRS+=($OUT)
  if [ -s $OUT/predictions.jsonl ]; then echo "[b$B] $arm: predictions exist, skipping rollout"; continue; fi
  L=/data/logs/loopq/swe-b$B-$arm-server.log
  EXTRA_ARGS="--max-running-requests 3 --cuda-graph-max-bs-decode 3 --max-mamba-cache-size 48" bash /data/loopcd-work/loopq/boot.sh swe-b$B-$arm "${envs[@]}" || continue
  pids=()
  for ((k=0;k<SHARDS;k++)); do
    $PY evals/swebench/run_rollouts.py --model sglang/qwen38 --served-name qwen38 --scaffold omp --out $OUT --skip-existing \
      --timeout 3000 --max-empty-streak 30 --docker --neutral-cues --shard $k/$SHARDS --instance-ids $IDS > $LOGD/$arm-rollout-$k.log 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
  cat $OUT/predictions.*_$SHARDS.jsonl > $OUT/predictions.jsonl.tmp 2>/dev/null && mv $OUT/predictions.jsonl.tmp $OUT/predictions.jsonl
  echo "[b$B $(date +%H:%M)] $arm rollouts rc=$rc preds=$(wc -l < $OUT/predictions.jsonl 2>/dev/null) nonempty=$(grep -c '"model_patch": "[^"]' $OUT/predictions.jsonl 2>/dev/null) faults=$(grep -cE 'GPU Hang|HW Exception|Memory access fault' $L) tracebacks=$(grep -c Traceback $L)"
done
bash scripts/free_gpu.sh >/dev/null 2>&1; trap - EXIT
echo "[b$B $(date +%H:%M)] scoring ${#DIRS[@]} cells"
for try in 1 2 3; do
  miss=(); for d in "${DIRS[@]}"; do [ -s $d/predictions.jsonl ] && [ ! -s $d/scores.jsonl ] && miss+=($d); done
  [ ${#miss[@]} -eq 0 ] && break
  bash evals/swebench/score_cells.sh "${miss[@]}" > $LOGD/score-$try.log 2>&1; sleep 60
done
for d in "${DIRS[@]}"; do echo "[b$B] $(basename $d): resolved $(grep -c '"resolved": true' $d/scores.jsonl 2>/dev/null) of $(wc -l < $d/scores.jsonl 2>/dev/null)"; done
echo "[b$B $(date +%H:%M)] BATCH DONE"
