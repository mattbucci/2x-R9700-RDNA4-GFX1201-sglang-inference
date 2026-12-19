#!/usr/bin/env bash
# Issue 24, the 128-row tile: Triton 3.6 compiles it offline (combine stage 33 s at head dim 128, 76 s at 256), with
# 4,201 / 8,865 spilled registers against 732 / 1,955 at 64 rows. Times one 128-row call against the 64-row call
# (a 128-token turn is two 64-row chunks today) on flint and qwen36-27b shapes, both casts arms. One card.
#
O=${JOB_OUT:-/data/logs/fleet/issue24-row128}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 VERIFY BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 1800 $PY scripts/bench/verify_fp8_cast_bench.py \
  --dev-dir /data/fleet-work/issue18 --out $O/verify-row128.json --cases flint-turn64:splitkv:16:2:128:64:0,flint-turn128:splitkv:16:2:128:128:0,qwen36-27b-turn64:splitkv:12:2:256:64:0,qwen36-27b-turn128:splitkv:12:2:256:128:0 ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "depth|DONE|Error|error" $O/bench.log | cut -c1-300
echo "ISSUE24 ROW128 BENCH DONE"
