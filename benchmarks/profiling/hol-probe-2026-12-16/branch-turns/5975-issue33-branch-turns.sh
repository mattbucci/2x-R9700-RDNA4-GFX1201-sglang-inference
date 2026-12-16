#!/usr/bin/env bash
# Issue 33 follow-up: on inkling2 the head-of-line probe's long user re-read its whole 188K prefix (97 s) on every
# second turn. Each of those turns replaced the last user message of the same cached conversation and was cut off by
# the client. scripts/bench/branch_turn_probe.py separates the two: turns that append, branch or repeat, each
# completed or cut off, 6 turns on a 48K first message. Arms: inkling2 as shipped (checkpoint level 2: one
# recurrent-state checkpoint per path), two checkpoints per path, and level 3 (a checkpoint at every chunk and
# tracking boundary); qwen38 and qwen4 as shipped (the other recurrent-state presets in use); laguna as the control
# without recurrent state. Every boot reports cached tokens (--enable-cache-report).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-branch-turns}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEPTH=${JOB_DEPTH:-48000}
arm(){  # <preset> <tag> [ENV=VAL ...]
  local preset=$1 tag=$2 rc; shift 2
  fleet_up $preset $tag "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 BRANCH TURNS STOPPED"; exit 2; }
  [ $rc != 0 ] && return 1
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--mamba-max-states-per-path [0-9-]+|--max-mamba-cache-size [0-9]+|--mamba-radix-cache-strategy [a-z_]+|--enable-cache-report|--speculative-algorithm [A-Za-z0-9_]+' | tr '\n' ' ')"
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth $DEPTH --turns 6 --label $tag --out $FO/$tag.json > $FO/$tag.log 2>&1); flog "$tag probe rc=$?"
  while IFS= read -r line; do flog "$tag | $line"; done < <(cut -c1-330 $FO/$tag.log 2>/dev/null | tail -n 6)
  grep -a 'Prefill batch' $FO/$tag.server.log | grep -a -v ' TP1 ' | grep -a -o -E '^\[[0-9: -]+|#new-token: [0-9]+, #cached-token: [0-9]+' | paste - - > $FO/$tag.prefill.txt
  flog "$tag server log: prefill batches $(wc -l < $FO/$tag.prefill.txt), faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
}
arm inkling2 inkling2-shipped EXTRA_ARGS="--enable-cache-report"
arm inkling2 inkling2-cap2    EXTRA_ARGS="--enable-cache-report --mamba-max-states-per-path 2"
arm inkling2 inkling2-level3  EXTRA_ARGS="--enable-cache-report --hybrid-cache-checkpoints-level 3"
arm qwen38   qwen38-shipped   EXTRA_ARGS="--enable-cache-report"
arm laguna   laguna-shipped   EXTRA_ARGS="--enable-cache-report"
fleet_down
# Qwen4 boots through its own helper (huge pages for the n-gram table, readiness, teardown).
S4=${JOB_S:-/data/qwen4-work/scripts}
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python SKIP_PROBES=1 BOOT_EXTRA_ARGS="--enable-cache-report" \
  EXTRA_PROBES="cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth $DEPTH --turns 6 --label qwen4-shipped --out $FO/qwen4-shipped.json > $FO/qwen4-shipped.log 2>&1; echo \"probe rc=\$?\"; cut -c1-330 $FO/qwen4-shipped.log | tail -n 6" \
  bash $S4/boot_probe.sh branch-turns-qwen4
flog "qwen4-shipped boot helper rc=$?"
while IFS= read -r line; do flog "qwen4-shipped | $line"; done < <(cut -c1-330 $FO/qwen4-shipped.log 2>/dev/null | tail -n 6)
grep -a -E 'BOOT FAIL|UP:|extra rc' ${JOB_LOGS:-/data/logs/qwen4}/branch-turns-qwen4/driver.log 2>/dev/null | tail -n 3 | cut -c1-220
echo "ISSUE33 BRANCH TURNS DONE"
