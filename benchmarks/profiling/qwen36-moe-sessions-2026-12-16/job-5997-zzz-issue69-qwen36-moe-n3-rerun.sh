#!/usr/bin/env bash
# Issue 69, qwen36-moe: the three-slot arm of the session replay again, twice (arms n3-c n3-d of job
# 5997-issue69-qwen36-moe-sessions.sh, same output directory, nothing of the first four arms is overwritten).
# Boot n3-b of that job lost its replay two minutes in: the second card stopped answering (no kernel message until the
# server's own 600 s all-reduce timeout, then MES REMOVE_QUEUE timeouts and two resets, the class of issue 64). Boot
# n3-a ran the same replay clean. Two more boots say whether three slots and 17 states hold and whether the stall
# comes back. A one-second sampler records each scheduler's KFD eviction time, device memory and host page migration,
# so a stall can be laid against the last eviction to the second (issue 64: this preset runs with the runtime's
# default pageable host memory).
O=${JOB_OUT:-/data/logs/fleet/issue69-qwen36-moe-sessions}; mkdir -p $O
if [ "${FLEET_DRY:-0}" != 1 ]; then
  setsid /usr/bin/python3 -I ${JOB_S:-/data/qwen4-work/scripts}/kfd_sampler.py $O/n3-rerun-kfd.tsv > /dev/null 2>&1 < /dev/null &
  SAMPLER=$!; trap 'kill $SAMPLER 2>/dev/null' EXIT
fi
JOB_ARMS="n3-c n3-d" bash ${JOB_JOBS:-/data/fleet-work/jobs}/5997-issue69-qwen36-moe-sessions.sh
