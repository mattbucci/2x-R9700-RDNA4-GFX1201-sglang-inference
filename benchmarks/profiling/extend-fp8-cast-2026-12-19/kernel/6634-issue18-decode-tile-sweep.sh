#!/usr/bin/env bash
# Issue 18 follow-up: tile sweep of the grouped Triton decode kernel on fp8 pools at depth (BLOCK, num_warps,
# waves_per_eu; served 32,4,1). fp8 pools read 290-515 GB/s where bf16 pools reach 450-580 (job 6613). One card,
# dev copy /data/fleet-work/issue18/decode_attention_dev.py (SGLANG_DECODE_TILE_DEV hook), 64 splits.
O=${JOB_OUT:-/data/logs/fleet/issue18-decode-tile}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 TILE BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 2400 $PY scripts/bench/decode_tile_sweep_bench.py \
  --module /data/fleet-work/issue18/decode_attention_dev.py --out $O/decode-tile-sweep.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "depth|DONE|Error|error" $O/bench.log | cut -c1-400
echo "ISSUE18 DECODE TILE SWEEP DONE"
