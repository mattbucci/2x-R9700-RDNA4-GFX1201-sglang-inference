#!/usr/bin/env bash
# Qwen4 settings tuning, step 3: the hard set (68 instances, /data/qwen4-work/tune/hard-set.json) under a candidate
# setting, to compare with the fresh baseline cell v5-mtp-hard-base (same instances, 4 sessions, same cache flags,
# every request logged). Called by a queue wrapper that names the cell and the settings file:
#   JOB_CELL=v5-mtp-hard-<name> JOB_SETTINGS=/data/qwen4-work/tune/settings/<name>.json bash /data/qwen4-work/tune/hard-lane.sh
# settings: {"sampling": {...}, "think_budget": N}. Sampling values become --preferred-sampling-params (needs the
# chat-path patch, so those boots use JOB_DEV, the dev tree that carries it); a thinking budget becomes
# --enable-strict-thinking with SGLANG_MAX_THINK_TOKENS=N. Without JOB_SETTINGS the cell runs the baseline settings.
# JOB_IDS / JOB_IDS_KEY name another instance list (rest-set.json / rest: the other 232 instances, which with the 68
# make a 300-instance cell at 4 sessions). An experiment cell. Re-queue the wrapper to resume.
W=${JOB_W:-/data/qwen4-work/tune}; S=${JOB_S:-/data/qwen4-work/scripts}; C=${JOB_C:-/data/qwen4-work/cache}
cell=${JOB_CELL:?JOB_CELL}; ST=${JOB_SETTINGS:-}; IDF=${JOB_IDS:-$W/hard-set.json}; IDK=${JOB_IDS_KEY:-hard}
LG=${JOB_LOGS:-/data/logs/qwen4}; B=$LG/swe-$cell-boot; SH=4; RL=$LG/tune/reqlog-$cell
M=${JOB_M:-<repo>}; OUT=$M/evals/swebench/runs/qwen4-omp-$cell
IDS=$(/usr/bin/python3 -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" $IDF $IDK)
NEED=$(echo $IDS | wc -w)
SAMPLING=; BUDGET=
[ -n "$ST" ] && SAMPLING=$(/usr/bin/python3 -I -c "import json,sys; s=json.load(open(sys.argv[1])).get('sampling') or {}; print(json.dumps(s, separators=(',', ':')) if s else '')" $ST)
[ -n "$ST" ] && BUDGET=$(/usr/bin/python3 -I -c "import json,sys; b=json.load(open(sys.argv[1])).get('think_budget'); print('' if b is None else int(b))" $ST)
CA="--max-mamba-cache-size 22 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3"
DEV=/data/sgl-v100/python; ENVS=()
[ -n "$SAMPLING" ] && { CA="$CA --preferred-sampling-params $SAMPLING"; DEV=${JOB_DEV:-/data/sgl-v100-dev5/python}; }
[ -n "$BUDGET" ] && { CA="$CA --enable-strict-thinking"; ENVS+=(SGLANG_MAX_THINK_TOKENS=$BUDGET); }
CA="$CA ${JOB_EXTRA_ARGS:-} --log-requests --log-requests-level 3 --log-requests-format json --log-requests-target $RL"
mkdir -p $RL $B
gate="grep -a -q 'type=Qwen4ExpForCausalLMMTP' $B/server.log"
gate="$gate && /usr/bin/python3 -I $C/pool_gate.py $B/server.log $SH ${JOB_NEED_POOL:-455000} > $B/pool-gate.log 2>&1"
gate="$gate && /usr/bin/python3 -I $W/reqlog_gate.py 23334 $RL $B/reqlog-sample.json > $B/reqlog-gate.log 2>&1"
[ -n "$ST" ] && gate="$gate && /usr/bin/python3 -I $W/settings_gate.py 23334 $RL $ST ${JOB_PROMPTS:-$LG/tune/sweep1/prompts} > $B/settings-gate.log 2>&1"
BOOT_EXTRA_ARGS="$CA" DEV_PYTHONPATH=$DEV REQUIRE_FAST=1 FAST_MS=${JOB_FAST_MS:-33} SKIP_PROBES=1 \
  EXTRA_PROBES="$gate && SHARDS=$SH INSTANCE_IDS='$IDS' bash $S/swe_rollouts.sh $cell" \
  bash $S/boot_probe.sh swe-$cell-boot QWEN4_SPEC=mtp QWEN4_MTP_STEPS=2 "${ENVS[@]}"
echo "[$cell] boot rc=$? | $NEED instances | $SH sessions | tree $DEV | settings $([ -n "$ST" ] && tr -d '\n' < $ST | cut -c1-200)"
echo "[$cell] flags '$CA' env '${ENVS[*]}'"
echo "[$cell] draft model lines in the boot log: $(grep -a -c 'type=Qwen4ExpForCausalLMMTP' $B/server.log 2>/dev/null)"
echo "[$cell] $(tail -n 1 $B/pool-gate.log 2>/dev/null | cut -c1-160)"
echo "[$cell] $(tail -n 1 $B/reqlog-gate.log 2>/dev/null | cut -c1-200)"
tail -n 8 $B/settings-gate.log 2>/dev/null | cut -c1-300 | sed "s/^/[$cell] /"
grep -a "step p50\|BOOT FAIL\|pythonpath" $B/driver.log 2>/dev/null | tail -n 4 | cut -c1-200 | sed "s/^/[$cell] /"
echo "[$cell] request log: $(du -sh $RL 2>/dev/null | cut -f1) in $(ls $RL 2>/dev/null | wc -l) files"
echo "[$cell] $(tail -n 3 $LG/swe-$cell/rollouts.log 2>/dev/null | cut -c1-200 | tr '\n' '|')"
n=$(cat $OUT/predictions.*_$SH.jsonl 2>/dev/null | wc -l)
if [ "$n" = "$NEED" ]; then
  bash $S/swe_score.sh $cell
  echo "[$cell] $(tail -n 1 $LG/swe-$cell/rollouts.log | cut -c1-200)"
else
  echo "[$cell] INCOMPLETE: $n of $NEED predictions, not scored (re-queue the wrapper to resume)"
fi
echo "TUNE HARD SET DONE $cell"
