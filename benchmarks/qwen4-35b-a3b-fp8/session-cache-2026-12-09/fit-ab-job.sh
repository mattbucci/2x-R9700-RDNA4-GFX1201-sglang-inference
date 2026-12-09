#!/usr/bin/env bash
# Qwen4 session cache under pressure: six concurrent long sessions (sessions_pressure.py) against boots that split
# cache memory differently between saved recurrent states and the token pool, and that evict or checkpoint states
# differently. The 36-instance SWE-bench cells showed whole-prompt re-reads (30 to 50 s to the first token) once
# the sessions' contexts outgrew the pool; by default half the cache memory holds state slots that stay unused.
# First pass: every variant once. Second pass: the best variant and base again, in the opposite order. Live tree,
# MTP draft at the step count the step A/B chose. Outputs /data/logs/qwen4/cachepress; `chosen-args` holds the
# server flags the lanes after this job boot with (empty when base stays).
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/cache}; R=/data/r9700-rebase-v100
PY=${JOB_PY:-~/miniforge3/envs/sglang-triton36-v100/bin/python}
O=${JOB_O:-/data/logs/qwen4/cachepress}; LG=${JOB_LOGS:-/data/logs/qwen4}; PORT=${JOB_PORT:-23334}; mkdir -p $O
ST=$(head -n 1 ${JOB_STEPS_FILE:-/data/logs/qwen4/mtpsteps/chosen} 2>/dev/null); case "$ST" in 1|2|3) ;; *) ST=3 ;; esac
DRIVER=${JOB_DRIVER_ARGS:---sessions 6 --base-tokens 44000 --turns 14 --turn-tokens 1500 --max-tokens 400 --effort low --tool-s 1,3 --long-tool-s 40 --long-turns 2}
flags(){ case $1 in
  base) echo "" ;;
  s32) echo "--max-mamba-cache-size 32" ;;
  s32c) echo "--max-mamba-cache-size 32 --radix-eviction-policy state_cost" ;;
  s32c3) echo "--max-mamba-cache-size 32 --radix-eviction-policy state_cost --hybrid-cache-checkpoints-level 3" ;;
  s24c) echo "--max-mamba-cache-size 24 --radix-eviction-policy state_cost" ;;
esac; }
for v in base s32 s32c s32c3 s24c; do flags $v > $O/args-$v; done
arm(){ name=$1; v=${name%-*}
  probes="(cd $R && $PY scripts/bench/decode_ab.py --port $PORT --contexts 128,8192 --runs 3 --think-off --label $name --out $O/$name-sweep.json > $O/$name-sweep.log 2>&1)"
  probes="$probes; $PY -I $W/sessions_pressure.py $PORT $O/$name.json --label $name $DRIVER > $O/$name.log 2>&1"
  BOOT_EXTRA_ARGS="--enable-cache-report $(flags $v)" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 \
    SKIP_PROBES=1 EXTRA_PROBES="$probes" bash $S/boot_probe.sh cachepress-$name QWEN4_SPEC=mtp QWEN4_MTP_STEPS=$ST
  rc=$?; L=$LG/cachepress-$name/server.log
  echo "[$name] boot rc=$rc | flags '$(flags $v)' | $(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $L 2>/dev/null) | state slots $(grep -a -o -m1 'max_mamba_cache_size: [0-9]*' $L 2>/dev/null | grep -oE '[0-9]+$') | $(grep -a '^SUMMARY' $O/$name.log 2>/dev/null | cut -c9-420)"
}
echo "draft steps $ST"
for v in base s32 s32c s32c3 s24c; do arm $v-a; done
/usr/bin/python3 -I $W/cache_pressure_summary.py pick $O $LG base-a s32-a s32c-a s32c3-a s24c-a 2>&1 | cut -c1-300
best=$(head -n 1 $O/best 2>/dev/null)
if [ -n "$best" ]; then
  arm $best-b; arm base-b
  /usr/bin/python3 -I $W/cache_pressure_summary.py final $O $LG base-a s32-a s32c-a s32c3-a s24c-a $best-b base-b 2>&1 | cut -c1-300
else
  /usr/bin/python3 -I $W/cache_pressure_summary.py final $O $LG base-a s32-a s32c-a s32c3-a s24c-a 2>&1 | cut -c1-300
fi
echo "chosen cache flags: '$(head -n 1 $O/chosen-args 2>/dev/null)'"
echo "CACHE PRESSURE DONE"
