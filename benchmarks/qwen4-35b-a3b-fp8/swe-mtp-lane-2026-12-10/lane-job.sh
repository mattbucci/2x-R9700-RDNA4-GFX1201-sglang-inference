#!/usr/bin/env bash
# Qwen4 SWE-bench Lite omp lane with the MTP draft (QWEN4_SPEC=mtp; thinking as the scaffold sends it): all 300
# instances at 6 shards with the v5 harness settings, booted from the live tree. Against the published qwen4-omp-v5
# cell (no draft, SGLang's cache split) it changes the draft and the session-cache flags of the preset (32 state
# slots, level-3 checkpoints, cost-based state eviction). The rollouts run only if the boot log shows the MTP draft model loaded. Re-queue the
# same file to resume (--skip-existing keeps finished instances).
S=${JOB_S:-/data/qwen4-work/scripts}; cell=${JOB_CELL:-v5-mtp}; LG=${JOB_LOGS:-/data/logs/qwen4}; B=$LG/swe-$cell-boot
M=${JOB_M:-.}; OUT=$M/evals/swebench/runs/qwen4-omp-$cell
# Draft steps: the count the step A/B chose (9998-qwen4-mtp-a-steps.sh writes /data/logs/qwen4/mtpsteps/chosen), else 3.
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
# Cache flags: what the session-cache A/B chose (9998-qwen4-mtp-bz-cache.sh writes /data/logs/qwen4/cachepress/chosen-args), else none.
CA=$(head -n 1 ${JOB_CACHE_ARGS_FILE:-/data/logs/qwen4/cachepress/chosen-args} 2>/dev/null); case "$CA" in --*) ;; *) CA="" ;; esac
gate="grep -a -q 'type=Qwen4ExpForCausalLMMTP' $B/server.log"
BOOT_EXTRA_ARGS="$CA" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
  EXTRA_PROBES="$gate && SHARDS=6 bash $S/swe_rollouts.sh $cell" \
  bash $S/boot_probe.sh swe-$cell-boot QWEN4_SPEC=mtp QWEN4_MTP_STEPS=$ST
echo "[$cell] boot rc=$? | draft steps $ST | cache flags '$CA'"
echo "[$cell] draft model lines in the boot log: $(grep -a -c 'type=Qwen4ExpForCausalLMMTP' $B/server.log 2>/dev/null)"
echo "[$cell] $(tail -n 3 $LG/swe-$cell/rollouts.log 2>/dev/null | cut -c1-200 | tr '\n' '|')"
n=$(cat $OUT/predictions.*_6.jsonl 2>/dev/null | wc -l)
if [ "$n" = 300 ]; then
  bash $S/swe_score.sh $cell
  echo "[$cell] $(tail -n 1 $LG/swe-$cell/rollouts.log | cut -c1-200)"
else
  echo "[$cell] INCOMPLETE: $n of 300 predictions, not scored (re-queue this file to resume)"
fi
echo "MTP FULL DONE"
