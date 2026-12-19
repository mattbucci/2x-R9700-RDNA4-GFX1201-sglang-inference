#!/usr/bin/env bash
# Issue 18 follow-up: the split-KV prefix stages (qwen38 DSpark target verify through verify_gqa_rdna4; the <=256-token
# turn route on flint / qwen36 through verify_splitkv) cast their probabilities to fp8 with Triton's integer sequences.
# Times each served call with and without patch 172's hardware casts (dev copies /data/fleet-work/issue18/
# verify_splitkv_dev.py and verify_gqa_rdna4_dev.py, SGLANG_VERIFY_HWCVT_DEV), outputs must be bit-identical. One card.
O=${JOB_OUT:-/data/logs/fleet/issue18-verify-cast}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 VERIFY BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 2400 $PY scripts/bench/verify_fp8_cast_bench.py \
  --dev-dir /data/fleet-work/issue18 --out $O/verify-fp8-cast.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "depth|DONE|Error|error" $O/bench.log | cut -c1-300
echo "ISSUE18 VERIFY CAST BENCH DONE"
