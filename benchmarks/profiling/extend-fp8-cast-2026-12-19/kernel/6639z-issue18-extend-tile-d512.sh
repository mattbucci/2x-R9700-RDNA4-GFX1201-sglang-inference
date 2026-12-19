#!/usr/bin/env bash
# Issue 18: extend kernel tile sweep at head dim 512 (Gemma 4 global layers, fp8 cache, the live kernel with patch
# 172). The HIP tile is 64,64,4 at every head dim. One card, live tree, chunk 1,024 / 4,096 / 8,192 behind a prefix.
O=${JOB_OUT:-/data/logs/fleet/issue18-extend-tile-d512}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 D512 TILE REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 PYTHONPATH=/data/sgl-v100/python timeout 3600 $PY scripts/bench/extend_tile_sweep_bench.py \
  --out $O/extend-tile-d512.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]+:|DONE|Error" $O/bench.log | cut -c1-600
echo "ISSUE18 D512 TILE DONE"
