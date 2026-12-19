#!/usr/bin/env bash
# README speed rows re-measured on the current tree (v1.0.0 + 134 patches, patch 172 in), canonical settings
# (decode_ab, 5 runs, 80 tokens, the preset as shipped), merged into each model's results.json:
#   laguna        README 74.0 (62) / 55.1 (220K) under a "fastest preset without a draft at depth" claim; its chart file
#                 laguna-xs2/results.json is the July v0.5.15 sweep (48.5 / 30.9)
#   nemotron-omni README 95.6 (28) / 60.9 (198K), July v0.5.15 sweep
#   flint         README 45.9 (14) / 39.2 (219K), November v0.5.22 sweep
# North-mini was re-measured in job 6600 (72.4 / 57.4 at 197K).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/readme-rows-2026-12-19}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
TAG="$(cat $R/VERSION 2>/dev/null || echo v1.0.0+patches)"
row(){  # <preset> <results dir> <contexts> <label>
  local preset=$1 slug=$2 ctx=$3 label=$4 rc L pid
  fleet_up $preset rebench-$preset; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $preset: stopping the job"; echo "README ROWS STOPPED"; exit 2; }
  [ $rc != 0 ] && return 0
  L=$FO/rebench-$preset.server.log; pid=$(cat $FO/rebench-$preset.pid)
  flog "$preset served: $(grep -a -o -m1 "'model_path': '[^']*'" $L) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L) environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_BF16_GATHER|SGLANG_EXTEND_HWCVT|SGLANG_EXTEND_FP8_QK|GPU_MAX_HW_QUEUES)=' | tr '\n' ' ')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $ctx --runs 5 --maxtok 80 \
     --label "$label" --tag "$TAG" --note "canonical sweep settings, preset as shipped" \
     --results-json $R/benchmarks/$slug/results.json --out $FO/rebench-$preset.json > $FO/rebench-$preset.log 2>&1); rc=$?
  flog "$preset decode rc=$rc: $(grep -a MEDIAN $FO/rebench-$preset.log | cut -c1-70 | tr '\n' '|')"
  flog "$preset server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
}
row laguna laguna-xs2 128,8192,65536,221184,245760 "Laguna XS.2 FP8"
row nemotron-omni nemotron-omni-30b-fp8 128,8192,65536,221184 "Nemotron-3-Nano-Omni-30B FP8"
row flint flint-fp8 128,8192,65536,131072,221184,245760 "Flint FP8"
fleet_down
echo "README ROWS DONE"
