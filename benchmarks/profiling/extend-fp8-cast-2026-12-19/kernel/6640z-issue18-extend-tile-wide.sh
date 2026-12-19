#!/usr/bin/env bash
# Issue 18: extend kernel tile sweep, follow-up to job 6639z (head dim 512: 16,32,4 0.48-0.51x of the served 64,64,4,
# max abs diff 6e-5; 16,64,4 0.82x bit-identical). Smaller tiles at 512, and the head-dim 128 / 256 presets (the
# 2026-11 sweep tried only larger tiles, before patch 172 removed the cast cost). Live kernel, one card.
O=${JOB_OUT:-/data/logs/fleet/issue18-extend-tile-wide}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 WIDE TILE REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 PYTHONPATH=/data/sgl-v100/python timeout 5400 $PY scripts/bench/extend_tile_sweep_bench.py \
  --shapes gemma4-12b-global:8:1:512:0,qwen36-27b:12:2:256:1,qwen36-moe:8:1:256:1,north-mini:16:2:128:0,flint:16:2:128:1,nemotron-omni:16:1:128:1 \
  --cases 4096x88064,1024x172032 \
  --tiles "64,64,4;16,64,4;16,32,4;16,32,2;16,32,8;16,16,4;16,16,2;32,32,4;32,16,4;16,64,8;32,32,8;32,64,4" \
  --out $O/extend-tile-wide.json > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]+:|DONE|Error" $O/bench.log | cut -c1-900
echo "ISSUE18 WIDE TILE DONE"
