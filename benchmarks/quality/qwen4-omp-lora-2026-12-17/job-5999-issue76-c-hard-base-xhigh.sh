#!/usr/bin/env bash
# Issue 76: the 68 commonly failed instances (hard set), 4 sessions, MTP at 2 steps, the hard-lane cache flags, with the
# server's default effort at xhigh (the adapter's training effort; omp names none). Arm: base
# (the FP8 checkpoint as shipped, the control for the effort). The pair is 5999-issue76-b-hard-lora-xhigh.sh.
# An experiment cell. Re-queue to resume.
B=${JOB_LOGS:-/data/logs/qwen4}/swe-v5-mtp-hard-xhigh-boot
JOB_CELL=v5-mtp-hard-xhigh JOB_ENV="MODEL=/data/models/Qwen4-35B-A3B-FP8" JOB_EXTRA_ARGS='--default-chat-template-kwargs={"reasoning_effort":"xhigh"}' \
  JOB_GATE="grep -a -q \"'model_path': '/data/models/Qwen4-35B-A3B-FP8'\" $B/server.log && grep -a -q \"'default_chat_template_kwargs': {'reasoning_effort': 'xhigh'}\" $B/server.log" \
  bash ${JOB_HARD:-/data/qwen4-work/tune/hard-lane.sh}
