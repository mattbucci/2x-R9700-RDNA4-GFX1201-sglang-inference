#!/usr/bin/env bash
# Qwen4 settings tuning, step 3: the 68 commonly failed instances under settings/b8k.json, 4 sessions, against the
# fresh baseline cell v5-mtp-hard-base (39 of 68). An experiment cell. Re-queue to resume.
JOB_CELL=v5-mtp-hard-b8k JOB_SETTINGS=/data/qwen4-work/tune/settings/b8k.json bash /data/qwen4-work/tune/hard-lane.sh
