#!/usr/bin/env bash
# Qwen4 settings tuning, step 1: the instances Qwen4 commonly fails with thinking on (68 of SWE-bench Lite: thinking
# failed in both 300-instance lanes or failed at the wall in one, and thinking off or another local model resolves
# them; /data/qwen4-work/tune/hard-set.json) re-run at the settings of the v5-mtp lane, 4 concurrent sessions, with
# every request logged in full. Gives the baseline the tuned settings are compared with (a fresh run, since the set
# was selected on failures) and the exact prompts of the turns where thinking stalls. An experiment cell.
# Re-queue the same file to resume (--skip-existing keeps finished instances).
W=${JOB_W:-/data/qwen4-work/tune}; S=${JOB_S:-/data/qwen4-work/scripts}; C=${JOB_C:-/data/qwen4-work/cache}; cell=${JOB_CELL:-v5-mtp-hard-base}
LG=${JOB_LOGS:-/data/logs/qwen4}; B=$LG/swe-$cell-boot; SH=4; RL=$LG/tune/reqlog-$cell
M=${JOB_M:-<repo>}; OUT=$M/evals/swebench/runs/qwen4-omp-$cell
IDS=$(/usr/bin/python3 -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['hard']))" $W/hard-set.json)
NEED=$(echo $IDS | wc -w)
CA="--max-mamba-cache-size 22 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3 ${JOB_EXTRA_ARGS:-}"
CA="$CA --log-requests --log-requests-level 3 --log-requests-format json --log-requests-target $RL"
mkdir -p $RL $B
gate="grep -a -q 'type=Qwen4ExpForCausalLMMTP' $B/server.log"
gate="$gate && /usr/bin/python3 -I $C/pool_gate.py $B/server.log $SH ${JOB_NEED_POOL:-455000} > $B/pool-gate.log 2>&1"
gate="$gate && /usr/bin/python3 -I $W/reqlog_gate.py 23334 $RL $B/reqlog-sample.json > $B/reqlog-gate.log 2>&1"
[ -n "${JOB_GATE:-}" ] && gate="$gate && $JOB_GATE"
BOOT_EXTRA_ARGS="$CA" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
  EXTRA_PROBES="$gate && SHARDS=$SH INSTANCE_IDS='$IDS' bash $S/swe_rollouts.sh $cell" \
  bash $S/boot_probe.sh swe-$cell-boot QWEN4_SPEC=mtp QWEN4_MTP_STEPS=2
echo "[$cell] boot rc=$? | $NEED instances | $SH sessions | flags '$CA'"
echo "[$cell] draft model lines in the boot log: $(grep -a -c 'type=Qwen4ExpForCausalLMMTP' $B/server.log 2>/dev/null)"
echo "[$cell] $(tail -n 1 $B/pool-gate.log 2>/dev/null | cut -c1-160)"
echo "[$cell] $(tail -n 1 $B/reqlog-gate.log 2>/dev/null | cut -c1-200)"
echo "[$cell] request log: $(du -sh $RL 2>/dev/null | cut -f1) in $(ls $RL 2>/dev/null | wc -l) files"
echo "[$cell] $(tail -n 3 $LG/swe-$cell/rollouts.log 2>/dev/null | cut -c1-200 | tr '\n' '|')"
n=$(cat $OUT/predictions.*_$SH.jsonl 2>/dev/null | wc -l)
if [ "$n" = "$NEED" ]; then
  bash $S/swe_score.sh $cell
  echo "[$cell] $(tail -n 1 $LG/swe-$cell/rollouts.log | cut -c1-200)"
else
  echo "[$cell] INCOMPLETE: $n of $NEED predictions, not scored (re-queue this file to resume)"
fi
echo "TUNE HARD SET DONE $cell"
