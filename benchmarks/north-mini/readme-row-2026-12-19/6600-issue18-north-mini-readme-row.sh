#!/usr/bin/env bash
# Issue 18 follow-up on the live tree with patch 172 (north-mini preset: bf16 K scratch + gfx12 casts). The README
# speed row for north-mini (71.8 / 35.6 tok/s) is from the July v0.5.15 sweep; re-measured with the canonical
# settings (decode_ab, 5 runs, 80 tokens, contexts 128 / 8K / 64K / 216K, the preset as shipped) and merged into
# benchmarks/north-mini/results.json. Then one cold prefill near the context limit (about 240K tokens), the largest
# gather the preset allows, checked for out-of-memory and faults.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-north-mini-readme-row}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
TAG="$(cat $R/VERSION 2>/dev/null || echo v1.0.0+patches)"
slug=north-mini
fleet_up north-mini rebench-$slug; rc=$?
[ $rc = 2 ] && { flog "GPU fault on $slug: stopping the job"; echo "ISSUE18 README ROW STOPPED"; exit 2; }
if [ $rc = 0 ]; then
  L=$FO/rebench-$slug.server.log
  pid=$(cat $FO/rebench-$slug.pid)
  flog "$slug served: $(grep -a -o -m1 "'model_path': '[^']*'" $L) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L) environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_BF16_GATHER|SGLANG_EXTEND_HWCVT|PYTHONPATH)=' | tr '\n' ' ')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,221184 --runs 5 --maxtok 80 \
     --label "North-Mini-Code-1.0 FP8" --tag "$TAG" \
     --note "canonical sweep settings, preset as shipped (patch 172)" --results-json $R/benchmarks/$slug/results.json \
     --out $FO/rebench-$slug.json > $FO/rebench-$slug.log 2>&1); rc=$?
  flog "$slug decode rc=$rc: $(grep -a MEDIAN $FO/rebench-$slug.log | cut -c1-70 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 245760 --runs 1 --label $slug-limit \
     --out $FO/limit-ttft.json > $FO/limit-ttft.log 2>&1); rc=$?
  flog "$slug near-limit prefill rc=$rc: $(grep -a -o 'prompt_tokens=[0-9]* prefill [0-9.]* s' $FO/limit-ttft.log | tr '\n' '|')"
  flog "$slug server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
fi
fleet_down
echo "ISSUE18 README ROW DONE"
