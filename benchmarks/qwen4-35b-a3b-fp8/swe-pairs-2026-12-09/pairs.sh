#!/usr/bin/env bash
# Qwen4 LoopCD SWE-bench pairs: each arm boots from the dev2 tree and runs the same seeded 36 instances of the omp v5
# lane (order in /data/logs/qwen4/loopcd/pairs-sample.json) at SHARDS shards; every cell is scored after its teardown.
# usage: pairs.sh <batch> <arm>...        cells: evals/swebench/runs/qwen4-omp-lcd<batch>-<arm>
P=SGLANG_RDNA4_QWEN4_LOOP_
C=${P}CKPT=/data/models/Looped-Qwen4-35B-A3B/ckpt_best.safetensors
batch=$1; shift
S=${PAIRS_S:-/data/qwen4-work/scripts}; LG=${PAIRS_LOGS:-/data/logs/qwen4}
IDS=$(/usr/bin/python3 -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['order']))" ${PAIRS_SAMPLE:-/data/logs/qwen4/loopcd/pairs-sample.json})
[ -n "$IDS" ] || { echo "no instance ids"; exit 2; }
for arm in "$@"; do
  fast=20; req=1; bea=""; renv=""; gate=""
  case $arm in
    stock)    envs="" ;;
    stockoff) envs=""; renv="SWE_OMP_THINKING=off " ;;  # omp --thinking=off sends a top-level enable_thinking false, which this server ignores: a stock repeat
    stockoffd) envs=""; bea=--default-chat-template-kwargs={\"enable_thinking\":false}  # thinking off for every request (server default); the cell runs only if the boot answers without a thought
              gate="/usr/bin/python3 -I /data/qwen4-work/loopcd/thinking_off_check.py 23334 --expect off > $LG/swe-lcd$batch-$arm-boot/thinking-check.log 2>&1 && " ;;
    stockoffdmtp) envs="QWEN4_SPEC=mtp"; fast=33; bea=--default-chat-template-kwargs={\"enable_thinking\":false}  # the same with the MTP draft
              gate="/usr/bin/python3 -I /data/qwen4-work/loopcd/thinking_off_check.py 23334 --expect off > $LG/swe-lcd$batch-$arm-boot/thinking-check.log 2>&1 && " ;;
    stocklow) envs=""; bea=--default-chat-template-kwargs={\"reasoning_effort\":\"low\"} ;;
    stockmtp) envs="QWEN4_SPEC=mtp"; fast=33 ;;  # draft boots: the fast check reads the draft-verify cycle
    t2)       envs="$C ${P}PASSES=2"; fast=30 ;;
    t3)       envs="$C ${P}PASSES=3"; fast=40 ;;
    t2lg)     envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=0.5"; fast=40 ;;
    t2lg25)   envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=0.25"; fast=40 ;;
    t2lg100)  envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=1.0"; fast=40 ;;
    t2lgx)    envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=0.5 ${P}CD_GUIDE_THINKING=0"; fast=40 ;;
    t2hid)    envs="$C ${P}PASSES=2 ${P}CD=0.15"; fast=31 ;;
    t3hid)    envs="$C ${P}PASSES=3 ${P}CD=0.15"; fast=41 ;;
    t2mtp)    envs="$C ${P}PASSES=2 QWEN4_SPEC=mtp"; fast=45 ;;
    t2lgmtp)  envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=0.5 QWEN4_SPEC=mtp"; fast=54 ;;
    # the two draft cells again with re-split cache memory (PAIRS_CACHE_ARGS, server flags; PAIRS_MTP_STEPS draft
    # steps): the 179K pool of t2lgmtp did not hold four sessions (147 whole-prompt re-reads). The cell runs only
    # if the boot serves SHARDS requests at once on a pool of at least the stated size.
    stockmtpc) envs="QWEN4_SPEC=mtp QWEN4_MTP_STEPS=${PAIRS_MTP_STEPS:-3}"; fast=33; bea="${PAIRS_CACHE_ARGS:?set PAIRS_CACHE_ARGS}"
              gate="python3 -I /data/qwen4-work/cache/pool_gate.py $LG/swe-lcd$batch-$arm-boot/server.log ${SHARDS:-6} 400000 > $LG/swe-lcd$batch-$arm-boot/pool-gate.log 2>&1 && " ;;
    t2lgmtpc) envs="$C ${P}PASSES=2 ${P}CD_MODE=logits ${P}CD=0.5 QWEN4_SPEC=mtp QWEN4_MTP_STEPS=${PAIRS_MTP_STEPS:-3}"; fast=54; bea="${PAIRS_CACHE_ARGS:?set PAIRS_CACHE_ARGS}"
              gate="python3 -I /data/qwen4-work/cache/pool_gate.py $LG/swe-lcd$batch-$arm-boot/server.log ${SHARDS:-6} 200000 > $LG/swe-lcd$batch-$arm-boot/pool-gate.log 2>&1 && " ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  cell=lcd$batch-$arm
  # every boot records which reasoning effort a request without one renders (omp names none)
  pre="/usr/bin/python3 -I /data/qwen4-work/loopcd/effort_default_probe.py 23334 $LG/swe-$cell-boot/server.log > $LG/swe-$cell-boot/effort-default.log 2>&1"
  BOOT_EXTRA_ARGS="$bea" DEV_PYTHONPATH=/data/sgl-v100-dev2/python REQUIRE_FAST=$req FAST_MS=$fast SKIP_PROBES=1 \
    EXTRA_PROBES="$pre; ${gate}${renv}SHARDS=${SHARDS:-6} INSTANCE_IDS='$IDS' bash $S/swe_rollouts.sh $cell" \
    bash $S/boot_probe.sh swe-$cell-boot QWEN4_SPEC=0 $envs  # a later QWEN4_SPEC in $envs wins
  echo "[$cell] boot rc=$? | $(grep -a -o 'Qwen4 loop active.*' $LG/swe-$cell-boot/server.log | head -1 | cut -c1-240)"
  echo "[$cell] $(tail -n 1 $LG/swe-$cell-boot/effort-default.log 2>/dev/null | cut -c1-120)"
  [ -n "$gate" ] && echo "[$cell] $(tail -q -n 1 $LG/swe-$cell-boot/thinking-check.log $LG/swe-$cell-boot/pool-gate.log 2>/dev/null | cut -c1-160)"
  echo "[$cell] $(tail -n 3 $LG/swe-$cell/rollouts.log 2>/dev/null | cut -c1-200 | tr '\n' '|')"
  [ -s $LG/swe-$cell/rollouts.log ] || { echo "[$cell] no rollouts ran: not scored"; continue; }
  bash $S/swe_score.sh $cell
  echo "[$cell] $(tail -n 1 $LG/swe-$cell/rollouts.log | cut -c1-200)"
done
echo "LOOPCD PAIRS $batch DONE"
