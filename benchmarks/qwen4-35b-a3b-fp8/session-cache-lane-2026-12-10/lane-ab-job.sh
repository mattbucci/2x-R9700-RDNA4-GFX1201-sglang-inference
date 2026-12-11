#!/usr/bin/env bash
# Session-cache flags on real agent sessions: the 36 SWE-bench instances of the pair cells at 6 shards on the MTP
# draft (chosen steps, live tree, v5 harness settings), one cell per cache arm:
#   l2: the preset's state slots only (32 slots; SGLang's level-2 checkpoints and LRU eviction)
#   d:  SGLang's own split and policy (the preset before the re-split)
# The shipped flags (32 slots, level-3 checkpoints, cost-based eviction) ran the same instances in the full lane
# (cell v5-mtp: 255 cold turns on prompts of 12K+ tokens in 300 sessions, every session start cold). Each cell
# runs only if its boot serves 6 requests at once on a pool of at least the stated size. Results only.
S=${JOB_S:-/data/qwen4-work/scripts}; LG=${JOB_LOGS:-/data/logs/qwen4}; W=${JOB_W:-/data/qwen4-work/cache}
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
IDS=$(/usr/bin/python3 -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['order']))" ${JOB_SAMPLE:-/data/logs/qwen4/loopcd/pairs-sample.json})
[ -n "$IDS" ] || { echo "no instance ids"; exit 2; }
echo "draft steps $ST | $(echo $IDS | wc -w) instances"
for arm in ${JOB_ARMS:-l2 d}; do
  case $arm in
    l2) bea="--max-mamba-cache-size 32"; minpool=400000 ;;
    d)  bea=""; minpool=300000 ;;
    c3) bea="--max-mamba-cache-size 32 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3"; minpool=400000 ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  cell=cab-$arm; B=$LG/swe-$cell-boot
  gate="python3 -I $W/pool_gate.py $B/server.log 6 $minpool > $B/pool-gate.log 2>&1 && grep -a -q 'type=Qwen4ExpForCausalLMMTP' $B/server.log"
  BOOT_EXTRA_ARGS="$bea" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
    EXTRA_PROBES="$gate && SHARDS=6 INSTANCE_IDS='$IDS' bash $S/swe_rollouts.sh $cell" \
    bash $S/boot_probe.sh swe-$cell-boot QWEN4_SPEC=mtp QWEN4_MTP_STEPS=$ST
  echo "[$cell] boot rc=$? | flags '$bea' | $(tail -n 1 $B/pool-gate.log 2>/dev/null | cut -c1-160)"
  echo "[$cell] $(grep -a -o -E "'hybrid_cache_checkpoints_level': [0-9]|'radix_eviction_policy': '[a-z_]+'|'speculative_num_steps': [0-9]" $B/server.log 2>/dev/null | sort -u | tr '\n' ' ')"
  echo "[$cell] $(tail -n 3 $LG/swe-$cell/rollouts.log 2>/dev/null | cut -c1-200 | tr '\n' '|')"
  [ -s $LG/swe-$cell/rollouts.log ] || { echo "[$cell] no rollouts ran: not scored"; continue; }
  bash $S/swe_score.sh $cell
  echo "[$cell] $(tail -n 1 $LG/swe-$cell/rollouts.log | cut -c1-200)"
done
echo "CACHE LANE AB DONE"
