#!/usr/bin/env bash
# Issue 24 on top of patch 172: the base-2 softmax was 0.78-0.87x on the software-cast upcast path (job 6550); with
# the gfx12 casts and the bf16 K scratch the cast cost is gone, so does exp2 still pay? Kernel only, one card, same
# shapes and cases as job 6580; arms base, hwcvt, hwcvt_exp2, prek_hwcvt, prek_hwcvt_exp2, prekv, prekv_exp2.
O=${JOB_OUT:-/data/logs/fleet/issue24-exp2-on-172}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE24 BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 5400 $PY scripts/bench/extend_fp8_upcast_bench.py \
  --module /data/fleet-work/issue24/extend_attention_dev.py --out $O/extend-exp2-on-172.json \
  --arms base,hwcvt,hwcvt_exp2,prek_hwcvt,prek_hwcvt_exp2,prekv,prekv_exp2 ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]|DONE|Error|error|conversion check" $O/bench.log | cut -c1-400
echo "ISSUE24 EXP2 ON 172 BENCH DONE"
