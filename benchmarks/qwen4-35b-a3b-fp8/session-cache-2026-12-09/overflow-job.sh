#!/usr/bin/env bash
# Qwen4 session cache past the pool: the first A/B's winner (32 state slots, 425K-token pool) held its workload, so
# its checkpoint and eviction flags were never pressed. Here six sessions end at about 478K tokens in total, and the
# three flag sets run at 32 slots: default (o32), checkpoint level 3 (o32l3), level 3 with cost-based state
# eviction (o32c3). One boot each; cache_overflow_pick.py rewrites `chosen-args` for the lanes after this job.
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/cache}; R=/data/r9700-rebase-v100
PY=${JOB_PY:-~/miniforge3/envs/sglang-triton36-v100/bin/python}
O=${JOB_O:-/data/logs/qwen4/cachepress}; LG=${JOB_LOGS:-/data/logs/qwen4}; PORT=${JOB_PORT:-23334}; mkdir -p $O
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
DRIVER=${JOB_DRIVER_ARGS:---sessions 6 --base-tokens 58000 --turns 14 --turn-tokens 1500 --max-tokens 400 --effort low --tool-s 1,3 --long-tool-s 40 --long-turns 2}
flags(){ case $1 in
  o32) echo "--max-mamba-cache-size 32" ;;
  o32l3) echo "--max-mamba-cache-size 32 --hybrid-cache-checkpoints-level 3" ;;
  o32c3) echo "--max-mamba-cache-size 32 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3" ;;
esac; }
echo "draft steps $ST"
for name in o32 o32c3 o32l3; do
  flags $name > $O/args-$name
  probes="$PY -I $W/sessions_pressure.py $PORT $O/$name.json --label $name $DRIVER > $O/$name.log 2>&1"
  BOOT_EXTRA_ARGS="--enable-cache-report $(flags $name)" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 \
    SKIP_PROBES=1 EXTRA_PROBES="$probes" bash $S/boot_probe.sh cachepress-$name QWEN4_SPEC=mtp QWEN4_MTP_STEPS=$ST
  echo "[$name] boot rc=$? | flags '$(flags $name)' | $(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $LG/cachepress-$name/server.log 2>/dev/null) | $(grep -a '^SUMMARY' $O/$name.log 2>/dev/null | cut -c9-420)"
done
/usr/bin/python3 -I $W/cache_overflow_pick.py $O $LG 2>&1 | cut -c1-500
echo "chosen cache flags: '$(head -n 1 $O/chosen-args 2>/dev/null)'"
echo "CACHE OVERFLOW DONE"
