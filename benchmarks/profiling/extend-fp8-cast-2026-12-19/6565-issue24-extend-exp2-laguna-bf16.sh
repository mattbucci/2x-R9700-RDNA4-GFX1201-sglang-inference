#!/usr/bin/env bash
# Issues 24 and 18, follow-up of job 6550: laguna serves a bf16 KV cache (KV_DTYPE auto), not fp8, so its exp2 row
# is re-measured on bf16 pools before the laguna serving A/B (job 6570); north-mini (fp8, fp8 QK off) repeats as
# the control. Arms base and exp2 only (num_stages 2 lost everywhere in 6550). One card, no server.
# with two environment hooks (/data/fleet-work/issue24/extend_attention_dev.py); the live tree is untouched.
O=${JOB_OUT:-/data/logs/fleet/issue24-extend}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE24 BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 5400 $PY scripts/bench/extend_exp2_stages_bench.py \
  --module /data/fleet-work/issue24/extend_attention_dev.py --out $O/extend-exp2-laguna-bf16.json ${JOB_ARGS:---shapes laguna:24:4:128:0:bf16,north-mini:16:2:128:0 --arms base,exp2} > $O/bench-laguna-bf16.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]|DONE|Error|error" $O/bench-laguna-bf16.log | cut -c1-300
echo "ISSUE24 LAGUNA BF16 BENCH DONE"
