#!/usr/bin/env bash
# Issue 76: the other 232 SWE-bench Lite instances (rest set), 4 sessions, MTP at 2 steps, server default effort xhigh.
# Arm: merged omp adapter build. With the matching hard-set cell this completes a 300-instance cell. An experiment cell. Re-queue to resume.
B=${JOB_LOGS:-/data/logs/qwen4}/swe-v5-mtp-rest-lora-xhigh-boot
JOB_CELL=v5-mtp-rest-lora-xhigh JOB_IDS=/data/qwen4-work/tune/rest-set.json JOB_IDS_KEY=rest JOB_ENV="MODEL=/data/models/Qwen4-35B-A3B-omp-lora-FP8" JOB_EXTRA_ARGS='--default-chat-template-kwargs={"reasoning_effort":"xhigh"}' \
  JOB_GATE="grep -a -q \"'model_path': '/data/models/Qwen4-35B-A3B-omp-lora-FP8'\" $B/server.log && grep -a -q \"'default_chat_template_kwargs': {'reasoning_effort': 'xhigh'}\" $B/server.log" \
  bash ${JOB_HARD:-/data/qwen4-work/tune/hard-lane.sh}
