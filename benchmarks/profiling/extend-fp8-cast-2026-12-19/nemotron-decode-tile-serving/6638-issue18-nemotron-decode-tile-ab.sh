#!/usr/bin/env bash
# Issue 18 follow-up: grouped Triton decode kernel tile on nemotron-omni (one KV head per rank). Kernel sweep (job
# 6634): BLOCK 64 + waves_per_eu 2 0.89x / 0.96x / 0.87x of the served tile (32,4,1) at 65K / 174K / 246K (max abs
# difference 1.5e-5: a different accumulation order); waves_per_eu 2 alone bit-identical, 0.93x / 0.99x / 0.97x.
# Dev tree /data/sgl-v100-dev10 = live + SGLANG_DECODE_GROUPED_TILE (BLOCK,num_warps,waves_per_eu). Arms served /
# 32,4,2 / 64,4,2, boots A B C C B A: capabilities on each arm's first boot, deep greedy identity at 32K / 131K,
# decode_ab at 128 / 8K / 64K / 216K / 240K requested.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-nemotron-decode-tile}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev10/python
[ "$(grep -c '_GROUPED_TILE is not None' $DEV/sglang/kernels/ops/attention/decode_attention.py)" = 1 ] || { echo "ISSUE18 TILE A/B REFUSED: dev10 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
P=${JOB_PRESET:-nemotron-omni}; i=0
for arm in ${JOB_ARMS:-served wpe2 b64 b64 wpe2 served}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in served) t=;; wpe2) t=32,4,2;; b64) t=64,4,2;; *) echo "bad arm $arm"; exit 1;; esac
  fleet_up $P $tag SGLANG_DECODE_GROUPED_TILE=$t; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 TILE A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_DECODE_GROUPED_TILE|SGLANG_EXTEND_FP8_QK|PYTHONPATH)=' | tr '\n' ' ')"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,221184,245760 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4 5 6; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 TILE A/B DONE"
