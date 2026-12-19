#!/usr/bin/env bash
# Patch 172 GPU unit test on the live tree: the gfx12 hardware casts and the dense bf16 K scratch leave the extend
# kernel's output bit-identical (d128 / d256, sinks, sinks + window 513, scattered prefix, two sequences, fp8 QK on
# and off); the K+V scratch lands at least as close to fp32. One card, no server.
O=${JOB_OUT:-/data/logs/fleet/issue18-patch172-unit}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "PATCH172 UNIT REFUSED: a server answers on 23334"; exit 1; }
cd $R && HIP_VISIBLE_DEVICES=0 PYTHONPATH=/data/sgl-v100/python timeout 1200 $PY scripts/test/test_extend_fp8_cast.py > $O/unit.log 2>&1
echo "unit rc=$?"
grep -a -E "PASS|FAIL|failures|Error|error" $O/unit.log | cut -c1-200
echo "PATCH172 UNIT DONE"
