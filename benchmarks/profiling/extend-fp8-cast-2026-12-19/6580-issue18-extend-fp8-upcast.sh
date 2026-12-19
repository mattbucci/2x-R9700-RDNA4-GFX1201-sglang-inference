#!/usr/bin/env bash
# Issues 18, 24 and 36: the fp8 cache costs the Triton extend kernel 3.6x at laguna's shape (job 6550 fp8 pools vs
# 6565 bf16 pools); Triton 3.6 casts fp8 -> bf16 with integer bit work on gfx1201 (no v_cvt_*fp8 in the ISA of the
# cached kernels). Times the served kernel against its own bf16_dot, against a dense bf16 scratch gathered once per
# call (K only: same output; K and V: bf16 probabilities), and against the fp8 QK dot, with an fp32 reference on
# the smaller cases, and the served kernel with the gfx12 conversion instructions through inline asm (hwcvt), after a
# bit-for-bit check of those casts. One card, no server; dev kernel copy /data/fleet-work/issue24/extend_attention_dev.py.
O=${JOB_OUT:-/data/logs/fleet/issue18-fp8-upcast}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 BENCH REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 timeout 5400 $PY scripts/bench/extend_fp8_upcast_bench.py \
  --module /data/fleet-work/issue24/extend_attention_dev.py --out $O/extend-fp8-upcast.json ${JOB_ARGS:-} > $O/bench.log 2>&1
echo "bench rc=$?"
grep -a -E "x[0-9]|DONE|Error|error|conversion check" $O/bench.log | cut -c1-400
echo "ISSUE18 FP8 UPCAST BENCH DONE"
