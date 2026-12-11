#!/usr/bin/env bash
# Third arm of the session-cache lane A/B, like for like: the shipped flags (32 state slots, level-3 checkpoints,
# cost-based eviction) on the same 36 instances at 6 shards, so the three arms share session neighbours. Runs the
# A/B job's c3 arm (cell cab-c3). Results only.
JOB_ARMS=c3 bash /data/qwen4-work/cache/jobs/9998-qwen4-zzz-cache-lane-ab.sh
echo "CACHE LANE C3 DONE"
