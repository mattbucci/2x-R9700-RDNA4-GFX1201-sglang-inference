#!/bin/bash
# usage: eval1.sh <round> <arm>...   HumanEval + ARC subset with default thinking, 8 at a time, per loop arm
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference; cd $R
C=SGLANG_RDNA4_QWEN38_LOOP_CKPT=/data/untrusted/looped-qwen38-adapter-v31/ckpt_200.safetensors
PY=$HOME/miniforge3/envs/sglang-triton36-v0523/bin/python
round=$1; shift
trap 'bash scripts/free_gpu.sh >/dev/null 2>&1' EXIT
for arm in "$@"; do
  case $arm in
    stock) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=1) ;;
    t2) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=2 $C) ;;
    t2cd) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=2 $C SGLANG_RDNA4_QWEN38_LOOP_CD=0.25 SGLANG_RDNA4_QWEN38_LOOP_CD_REF=first) ;;
    t3) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=3 $C) ;;
    t3cd) envs=(SGLANG_RDNA4_QWEN38_LOOP_PASSES=3 $C SGLANG_RDNA4_QWEN38_LOOP_CD=0.15) ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  label=$arm-r$round
  EXTRA_ARGS="--max-running-requests 8 --cuda-graph-max-bs-decode 8 --max-mamba-cache-size 48" bash /data/loopcd-work/loopq/boot.sh $label "${envs[@]}" || continue
  t0=$(date +%s)
  $PY -I scripts/eval/loopcd_quality_probe.py collect --port 23334 --label $label --data /data/logs/loopcd/data \
      --out /data/logs/loopq/$label-quality.json --efforts default --workers 8 --max-tokens 12000 --limit 164 2>&1 | cut -c1-240 | sed "s/^/[$label] /"
  echo "[$label] wall $(( $(date +%s) - t0 )) s, tracebacks $(grep -c Traceback /data/logs/loopq/$label-server.log), faults $(grep -cE 'GPU Hang|HW Exception|Memory access fault' /data/logs/loopq/$label-server.log) $(date +%H:%M)"
done
bash scripts/free_gpu.sh >/dev/null 2>&1; trap - EXIT
$PY -I scripts/eval/loopcd_quality_probe.py score $(for a in "$@"; do echo /data/logs/loopq/$a-r$round-quality.json; done) --data /data/logs/loopcd/data 2>&1 | cut -c1-240
echo "EVAL1 r$round DONE"
