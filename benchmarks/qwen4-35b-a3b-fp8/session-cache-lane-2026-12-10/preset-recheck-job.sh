#!/usr/bin/env bash
# Qwen4 preset as shipped (BARE_PRESET=1: no speculative or cache variable named): the MTP draft at 2 steps and the
# re-split session cache must come up by default. Boot 1 (8 request slots, 42 state slots): identity, capabilities,
# speed, steps, then the six-session cache driver of the cache A/B. Boot 2 (32 request slots for the burst levels,
# SGLang's slot split): identity and the canonical sweep into /data/logs/qwen4/canonical-preset2/results.json.
S=${JOB_S:-/data/qwen4-work/scripts}; W=/data/qwen4-work/cache; PY=${JOB_PY:-~/miniforge3/envs/sglang-triton36-v100/bin/python}
LG=${JOB_LOGS:-/data/logs/qwen4}; PORT=${JOB_PORT:-23334}; O=$LG/preset2-check; mkdir -p $O
# The checkpoint level and eviction policy the preset should carry: what the cache A/B chose.
CA=$(head -n 1 ${JOB_CACHE_ARGS_FILE:-/data/logs/qwen4/cachepress/chosen-args} 2>/dev/null)
lvl=2; [[ "$CA" =~ --hybrid-cache-checkpoints-level\ ([0-9]+) ]] && lvl=${BASH_REMATCH[1]}
pol=lru; [[ "$CA" =~ --radix-eviction-policy\ ([a-z_]+) ]] && pol=${BASH_REMATCH[1]}
DRIVER=${JOB_DRIVER_ARGS:---sessions 6 --base-tokens 44000 --turns 14 --turn-tokens 1500 --max-tokens 400 --effort low --tool-s 1,3 --long-tool-s 40 --long-turns 2}
ident(){ echo "/usr/bin/python3 -I $W/preset_identity.py $LG/$1/server.log speculative_num_steps=2 max_mamba_cache_size=$2 max_running_requests=$3 hybrid_cache_checkpoints_level=$lvl radix_eviction_policy=$pol --lines type=Qwen4ExpForCausalLMMTP=2 > $O/identity-$1.txt 2>&1"; }
echo "expected: checkpoint level $lvl, eviction policy $pol"
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 \
  EXTRA_PROBES="$(ident preset2-default 42 8) && $PY -I $W/sessions_pressure.py $PORT $O/sessions.json --label preset $DRIVER > $O/sessions.log 2>&1" \
  bash $S/boot_probe.sh preset2-default
echo "[preset] boot rc=$? | $(tr '\n' '|' < $O/identity-preset2-default.txt 2>/dev/null | cut -c1-600)"
echo "[preset] $(grep -a -o -m1 'max_total_num_tokens=[0-9]*, .*max_running_requests=[0-9]*' $LG/preset2-default/server.log 2>/dev/null) | $(grep -a '^SUMMARY' $O/sessions.log 2>/dev/null | cut -c9-520)"
grep -a "caps rc\|speed rc\|steps rc\|extra rc" $LG/preset2-default/driver.log 2>/dev/null | cut -c1-400
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
  EXTRA_PROBES="$(ident preset2-canon None 32) && bash /data/qwen4-work/loopcd/canonical_sweep_to.sh $LG/canonical-preset2 'Qwen4-35B-A3B FP8 + MTP draft (MoE + Gated DeltaNet + QSA, PLE in host RAM)'" \
  bash $S/boot_probe.sh preset2-canon _ENV_MAX_RUNNING=32
echo "[canon] boot rc=$? | $(tr '\n' '|' < $O/identity-preset2-canon.txt 2>/dev/null | cut -c1-600)"
echo "[canon] $(grep -a -o -m1 'max_total_num_tokens=[0-9]*, .*max_running_requests=[0-9]*' $LG/preset2-canon/server.log 2>/dev/null)"
grep -a "extra rc" $LG/preset2-canon/driver.log 2>/dev/null | cut -c1-200
tail -n 4 $LG/preset2-canon/extra.log 2>/dev/null | cut -c1-700
# Boot 3: the preset with the draft switched off (QWEN4_SPEC=0) keeps the same cache split: identity, pool, driver.
id3="/usr/bin/python3 -I $W/preset_identity.py $LG/preset2-nodraft/server.log speculative_algorithm=None max_mamba_cache_size=42 max_running_requests=8 hybrid_cache_checkpoints_level=$lvl radix_eviction_policy=$pol > $O/identity-preset2-nodraft.txt 2>&1"
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=20 SKIP_PROBES=1 \
  EXTRA_PROBES="$id3 && $PY -I $W/sessions_pressure.py $PORT $O/sessions-nodraft.json --label preset2-nodraft $DRIVER > $O/sessions-nodraft.log 2>&1" \
  bash $S/boot_probe.sh preset2-nodraft QWEN4_SPEC=0
echo "[nodraft] boot rc=$? | $(tr '\n' '|' < $O/identity-preset2-nodraft.txt 2>/dev/null | cut -c1-500)"
echo "[nodraft] $(grep -a -o -m1 'max_total_num_tokens=[0-9]*, .*max_running_requests=[0-9]*' $LG/preset2-nodraft/server.log 2>/dev/null) | $(grep -a '^SUMMARY' $O/sessions-nodraft.log 2>/dev/null | cut -c9-520)"
echo "PRESET CHECK DONE"
