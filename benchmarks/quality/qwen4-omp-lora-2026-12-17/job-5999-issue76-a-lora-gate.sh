#!/usr/bin/env bash
# Issue 76, gate before any SWE lane: the harness-hub omp LoRA (rank 32 on the q/k/v/o projections of the ten
# full-attention layers) merged into a linked copy of the Qwen4 FP8 checkpoint, whose attention projections are stored
# in bf16 and are byte-identical to the upstream base (merge_lora.py, merge-report.json). Two boots of the preset as
# shipped with the server's default effort at xhigh (the adapter's training effort; omp names none): the merged build,
# then the base. Each records capabilities, decode at three depths, reasoning length by effort on three prompts
# (greedy), and the 24 stalled + 8 control + 8 edit turns recorded from the hard-set baseline lane, replayed as exact
# token ids (rendered at the lane's default effort) three times each. JOB_S points at a stub directory for a CPU dry run.
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/tune}; LW=${JOB_LW:-/data/qwen4-work/lora}
LG=${JOB_LOGS:-/data/logs/qwen4}; O=$LG/lora-gate; P=${JOB_PROMPTS:-/data/logs/qwen4/tune/sweep1/prompts}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python; U=/usr/bin/python3
for arm in ${JOB_ARMS:-lora base}; do
  case $arm in lora) model=/data/models/Qwen4-35B-A3B-omp-lora-FP8 ;; base) model=/data/models/Qwen4-35B-A3B-FP8 ;; esac
  B=$LG/lora-gate-$arm
  probes="grep -a -q \"'model_path': '$model'\" $B/server.log && grep -a -q 'reasoning_effort.*xhigh' $B/server.log || { echo 'IDENTITY GATE FAILED'; exit 1; }
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --max-tokens-thinking 2048 --skip-video --save $O/$arm-cap.json > $O/$arm-cap.log 2>&1); echo \"caps rc=\$?: \$(grep -a -E 'passed' $O/$arm-cap.log | tail -n 1 | cut -c1-80)\"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label lora-gate-$arm --out $O/$arm-decode.json > $O/$arm-decode.log 2>&1); echo \"decode rc=\$?: \$(grep -a MEDIAN $O/$arm-decode.log | cut -c1-70 | tr '\n' '|')\"
$U -I $LW/effort_table.py 23334 $O/$arm-effort.json > $O/$arm-effort.log 2>&1; echo \"effort table rc=\$?\"; cut -c1-300 $O/$arm-effort.log
$U -I $W/replay_sweep.py 23334 $P $LW/arms-$arm.json $O/rows-$arm.jsonl --samples 3 --control-samples 2 --concurrency 8 --max-new 20000 > $O/sweep-$arm.log 2>&1; echo \"sweep rc=\$?: \$(tail -n 1 $O/sweep-$arm.log | cut -c1-160) | rows \$(wc -l < $O/rows-$arm.jsonl)\""
  BARE_PRESET=1 BOOT_EXTRA_ARGS="--default-chat-template-kwargs={\"reasoning_effort\":\"xhigh\"}" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_TRIES=3 FAST_MS=33 SKIP_PROBES=1 \
    EXTRA_PROBES="$probes" bash $S/boot_probe.sh lora-gate-$arm MODEL=$model
  echo "[$arm] boot rc=$? | $(grep -a 'fast check' $B/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | $(grep -a -o -m1 -E 'max_total_num_tokens=[0-9]+' $B/server.log 2>/dev/null) | faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $B/server.log 2>/dev/null)"
  tail -n 12 $B/extra.log 2>/dev/null | cut -c1-320 | sed "s/^/[$arm] /"
done
cat $O/rows-lora.jsonl $O/rows-base.jsonl > $O/rows.jsonl 2>/dev/null
[ -s $O/rows.jsonl ] && $U -I $W/sweep_summary.py $O/rows.jsonl --base base --json $O/summary.json 2>&1 | cut -c1-260
echo "ISSUE76 LORA GATE DONE"
