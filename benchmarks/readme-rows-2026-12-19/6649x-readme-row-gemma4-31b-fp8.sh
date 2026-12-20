#!/usr/bin/env bash
# README speed row for Gemma 4 31B after the preset moved to the local FP8 build (issue #12: the AWQ build is gone
# and had no vision tower), canonical settings (decode_ab, 5 runs, 80 tokens, the preset as shipped), merged into results.json:
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/readme-row-gemma4-31b-fp8}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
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
row gemma4-31b gemma4-31b 128,8192,32768,122880 "Gemma 4 31B FP8 (local build, dense + SWA, vision + video)"
fleet_down
echo "README ROWS DONE"
