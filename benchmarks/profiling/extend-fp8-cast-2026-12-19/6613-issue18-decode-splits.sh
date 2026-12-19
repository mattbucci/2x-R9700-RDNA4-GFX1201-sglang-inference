#!/usr/bin/env bash
# Issue 18 follow-up 2: decode attention split cap. Job 6610 found the V cast is not the limiter (bit-identical,
# 0.94-1.08x) and fp8 pools reach 313-515 GB/s at 64 splits (the cap, patch 086) against 457-583 for bf16 pools;
# nemotron-omni runs 64 programs on 64 CUs. Splits 32 / 64 / 128 / 256 with the cap equal to the count, at 64K,
# 174K and 246K. A cap above 64 is SGLANG_KV_SPLITS_OVERRIDE at the server.
O=${JOB_OUT:-/data/logs/fleet/issue18-decode-splits}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 DECODE BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 2400 $PY scripts/bench/decode_fp8_cast_bench.py \
  --module /data/fleet-work/issue18/decode_attention_dev.py --out $O/decode-splits.json --splits 32,64,128,256 --depths 65536,174080,245760 --shapes north-mini:16:2:128,nemotron-omni:16:1:128,qwen36-27b:12:2:256,qwen36-moe:8:1:256 ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "splits|DONE|Error|error" $O/bench.log | cut -c1-300
echo "ISSUE18 DECODE SPLITS BENCH DONE"
