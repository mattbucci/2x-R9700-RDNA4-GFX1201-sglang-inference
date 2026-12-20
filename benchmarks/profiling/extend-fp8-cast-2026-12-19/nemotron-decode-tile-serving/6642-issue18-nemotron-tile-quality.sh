#!/usr/bin/env bash
# Issue 18: quality gate for the decode tile BLOCK 64 + waves_per_eu 2 on nemotron-omni (job 6638: decode +1.0 % at
# 198K and +3.0 % at 220K, neutral to 58K, capabilities 5/5; greedy replies diverge from the served tile at char
# 253 / 283, both coherent). #13 protocol (deep_context_probe.py --full-attn 0, thinking off, 1,024 tokens): per boot
# a cold greedy probe at 184320 / 221184 / 245760 requested (~165K / ~198K / ~220K tokens), then six T=0.7 samples at
# 221184 (two cold, four on the prefix-cache hit). Dev tree /data/sgl-v100-dev10, boots served b64 b64 served.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-nemotron-tile-quality}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev10/python
[ "$(grep -c '_GROUPED_TILE is not None' $DEV/sglang/kernels/ops/attention/decode_attention.py)" = 1 ] || { echo "ISSUE18 TILE QUALITY REFUSED: dev10 lacks the switch"; exit 1; }
export FLEET_PYTHONPATH=$DEV
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
probe(){  # <tag> <key> <tokens> <temperature>
  (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $3 --slug $2 --full-attn 0 --temperature $4 --save $FO/$1.json >> $FO/$1.log 2>&1)
  flog "$1 $2 rc=$?: $(tail -n 1 $FO/$1.log | cut -c1-260)"
}
P=nemotron-omni; i=0
for arm in ${JOB_ARMS:-served b64 b64 served}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in served) t=;; b64) t=64,4,2;; *) echo "bad arm $arm"; exit 1;; esac
  fleet_up $P $tag SGLANG_DECODE_GROUPED_TILE=$t; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 TILE QUALITY STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_DECODE_GROUPED_TILE|PYTHONPATH)=' | tr '\n' ' ')"
  flush; probe $tag greedy-184320 184320 0
  flush; probe $tag greedy-221184 221184 0
  flush; probe $tag greedy-245760 245760 0
  for n in 1 2; do flush; probe $tag t07-cold$n 221184 0.7; done
  for n in 1 2 3 4; do probe $tag t07-hit$n 221184 0.7; done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE18 TILE QUALITY DONE"
