#!/usr/bin/env bash
# Issues 24 and 18: the Triton extend kernel with exp2 softmax and num_stages 2, against the kernel as served, at the
# per-rank shapes of laguna, flint, north-mini, nemotron-omni, qwen36-27b and qwen36-moe (fp8 KV; 512 / 2048 / 8192
# rows behind 64K and 192K). One card, no server. The kernel under test is a copy of the live extend_attention.py
# with two environment hooks (/data/fleet-work/issue24/extend_attention_dev.py); the live tree is untouched.
O=${JOB_OUT:-/data/logs/fleet/issue24-extend}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE24 BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 5400 $PY scripts/bench/extend_exp2_stages_bench.py \
  --module /data/fleet-work/issue24/extend_attention_dev.py --out $O/extend-exp2-stages.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]|DONE|Error|error" $O/bench.log | cut -c1-300
echo "ISSUE24 EXTEND BENCH DONE"
