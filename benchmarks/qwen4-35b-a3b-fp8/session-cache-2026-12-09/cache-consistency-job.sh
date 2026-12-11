#!/usr/bin/env bash
# Does the re-split session cache of the qwen4 preset change what a cache hit returns? The cache-hit consistency
# probe (greedy, hit against fresh prefill, judged against a second fresh run) on the MTP draft under SGLang's
# cache policy (old: its own state/pool split, level-2 checkpoints, LRU eviction) and under the preset's flags
# (new: the chosen state slots, level-3 checkpoints, cost-based eviction). Same probe arguments, live tree, boots
# in the order old, new, new, old. Results only: no flag is changed from here.
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/cache}; R=/data/r9700-rebase-v100
PY=${JOB_PY:-~/miniforge3/envs/sglang-triton36-v100/bin/python}
O=${JOB_O:-/data/logs/qwen4/cache-consistency}; LG=${JOB_LOGS:-/data/logs/qwen4}; PORT=${JOB_PORT:-23334}; mkdir -p $O
H=${JOB_HAYSTACK:-benchmarks/quality/haystack-platypus.txt}
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
CA=$(head -n 1 ${JOB_CACHE_ARGS_FILE:-/data/logs/qwen4/cachepress/chosen-args} 2>/dev/null); case "$CA" in --*) ;; *) echo "no chosen cache flags: nothing to compare"; exit 2 ;; esac
echo "draft steps $ST | new flags '$CA'"
n=0; files=""
for arm in old new new old; do
  n=$((n+1)); tag=cc-$n-$arm
  case $arm in old) bea="" ;; new) bea="$CA" ;; esac
  probes="$PY -I $R/scripts/eval/cache_hit_consistency.py --port $PORT --tag $tag --haystack $H --tokens ${JOB_TOKENS:-32768,131072} --cells ${JOB_CELLS:-3} --out $O/$tag.json > $O/$tag.log 2>&1"
  BOOT_EXTRA_ARGS="$bea" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 EXTRA_PROBES="$probes" \
    bash $S/boot_probe.sh $tag QWEN4_SPEC=mtp QWEN4_MTP_STEPS=$ST
  echo "[$tag] boot rc=$? | $(grep -a -o -E "'hybrid_cache_checkpoints_level': [0-9]|'radix_eviction_policy': '[a-z_]+'|'speculative_num_steps': [0-9]|max_total_num_tokens=[0-9]+" $LG/$tag/server.log 2>/dev/null | sort -u | tr '\n' ' ')| cached-token lines $(grep -a -c '#cached-token' $LG/$tag/server.log 2>/dev/null) | $(tail -n 1 $O/$tag.log 2>/dev/null | cut -c1-200)"
  [ -s $O/$tag.json ] && files="$files $O/$tag.json"
done
[ -n "$files" ] && python3 -I $W/cache_consistency_summary.py $O/summary.json $files
echo "CACHE CONSISTENCY DONE"
