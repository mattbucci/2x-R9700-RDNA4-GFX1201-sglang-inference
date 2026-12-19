#!/usr/bin/env bash
# Issue 18 follow-up: the grouped Triton decode kernel casts each fp8 V tile to bf16 with Triton's integer sequences;
# north-mini's decode attention at 175K reads the cache at about 57 % of bandwidth. Times one decode step's attention
# (batch 1, per-rank shapes, 64K and 174K, splits 16 / 32 / 64) with the served cast, the gfx12 instruction (dev copy
# /data/fleet-work/issue18/decode_attention_dev.py, must be bit-identical) and bf16 pools for scale. One card.
O=${JOB_OUT:-/data/logs/fleet/issue18-decode-cast}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 DECODE BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 2400 $PY scripts/bench/decode_fp8_cast_bench.py \
  --module /data/fleet-work/issue18/decode_attention_dev.py --out $O/decode-fp8-cast.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "splits|DONE|Error|error" $O/bench.log | cut -c1-300
echo "ISSUE18 DECODE CAST BENCH DONE"
