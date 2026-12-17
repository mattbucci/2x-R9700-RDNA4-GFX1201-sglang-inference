#!/usr/bin/env bash
# Issue 76: the 68 commonly failed instances (hard set), 4 sessions, MTP at 2 steps, the hard-lane cache flags, with the
# server's default effort at xhigh (the adapter's training effort; omp names none). Arm: lora
# (the harness-hub omp LoRA merged into the FP8 checkpoint). The pair is 5999-issue76-c-hard-base-xhigh.sh.
# An experiment cell. Re-queue to resume.
B=${JOB_LOGS:-/data/logs/qwen4}/swe-v5-mtp-hard-lora-xhigh-boot
# The merged build must have passed the gate job's capability run (5999-issue76-a-lora-gate.sh) before five hours go to it.
G=${JOB_LOGS:-/data/logs/qwen4}/lora-gate/lora-cap.log
grep -a -q -E ' ([0-9]+)/\1 passed' $G 2>/dev/null || { echo "[v5-mtp-hard-lora-xhigh] NOT STARTED: no full capability pass of the merged build in $G"; echo "TUNE HARD SET DONE v5-mtp-hard-lora-xhigh"; exit 0; }
JOB_CELL=v5-mtp-hard-lora-xhigh JOB_ENV="MODEL=/data/models/Qwen4-35B-A3B-omp-lora-FP8" JOB_EXTRA_ARGS='--default-chat-template-kwargs={"reasoning_effort":"xhigh"}' \
  JOB_GATE="grep -a -q \"'model_path': '/data/models/Qwen4-35B-A3B-omp-lora-FP8'\" $B/server.log && grep -a -q \"'default_chat_template_kwargs': {'reasoning_effort': 'xhigh'}\" $B/server.log" \
  bash ${JOB_HARD:-/data/qwen4-work/tune/hard-lane.sh}
