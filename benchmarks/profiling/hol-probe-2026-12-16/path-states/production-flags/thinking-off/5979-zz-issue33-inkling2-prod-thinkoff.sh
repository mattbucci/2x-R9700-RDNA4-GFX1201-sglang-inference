#!/usr/bin/env bash
# Issue 33 follow-up 7. At the production flags level 2 showed no re-read on a branch after a long thinking turn.
# Two gaps: (1) the stripped thinking cache only strips turns that had reasoning tokens, so a branch after a long
# thinking-off answer may still lose the state there; (2) which flag removes the re-read was not isolated.
# Boots: production flags at level 2, production flags at level 3 (thinking-off and thinking arms on each), and the
# preset's 4 slots at level 2 with only --strip-thinking-cache added. Re-read counts, not timings: one boot each.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-inkling2-prod-thinkoff}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
probe(){  # <tag> <suffix> <arms> [extra probe args]
  local tag=$1 suf=$2 arms=$3; shift 3
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms $arms "$@" --label $tag-$suf --out $FO/$tag-$suf.json > $FO/$tag-$suf.log 2>&1); flog "$tag-$suf probe rc=$?"
  while IFS= read -r line; do flog "$tag-$suf | $line"; done < <(cut -c1-330 $FO/$tag-$suf.log 2>/dev/null | tail -n $(echo $arms | tr ',' '\n' | wc -l))
}
PF="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"
for l in 2 3; do
  tag=prod-l$l
  fleet_up inkling2 $tag INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 _ENV_MEM=0.82 EXTRA_ARGS="$PF --hybrid-cache-checkpoints-level $l"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 PROD THINKOFF STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--mem-fraction-static [0-9.]+|--max-running-requests [0-9]+|--strip-thinking-cache|--swa-full-tokens-ratio [0-9.]+' | tr '\n' ' ')"
  probe $tag thinkoff branch:1536,branch-abort:320,append:1536 --think-off
  probe $tag think branch:256,branch-abort:320
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
tag=preset-strip-l2
fleet_up inkling2 $tag EXTRA_ARGS="--enable-cache-report --strip-thinking-cache --hybrid-cache-checkpoints-level 2"; rc=$?
[ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 PROD THINKOFF STOPPED"; exit 2; }
if [ $rc = 0 ]; then
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--max-running-requests [0-9]+|--strip-thinking-cache' | tr '\n' ' ')"
  probe $tag think branch:1536,branch-abort:320
  probe $tag thinkoff branch:1536 --think-off
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
fi
fleet_down
echo "ISSUE33 PROD THINKOFF DONE"
