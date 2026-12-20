#!/usr/bin/env bash
# Per-channel FP8 linear on gfx1201, second pass (job 6650z found the served fallback 1.1-2x slower than its own
# GEMM at every served shape: ~40 us of extra launches per call at decode, two fp32 M x N passes at prefill). New arm
# "fused": the served arithmetic in three launches (a Triton copy of the served per-token quantizer padded to 17
# rows, the same unit-scale torch._scaled_mm, one Triton epilogue) that should be bit-identical to served; plus
# accuracy against the unquantized activation for every arm and a quantizer code/scale check on heavy-tailed rows.
# Arms served, gemm, triton, fused; M 1..2048 (no arm above 2048: chunk 4096 hung a card); graphs to M 32. Then the
# patch candidate in /data/sgl-dev-fp8fb (scripts/bench/test_fp8_fallback_fused.py): switch off / on, bitwise and timing.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/fp8-channelwise-linear-v2}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_down
resets0=$(sudo -n dmesg 2>/dev/null | grep -c 'GPU reset begin')
if [ "$DRY" = 1 ]; then flog "DRY bench: $(/usr/bin/python3 -I $R/scripts/bench/bench_fp8_channelwise_linear.py --list | wc -l) shapes"; echo "FP8 CHANNELWISE FUSED BENCH DONE"; exit 0; fi
(cd $R && PYTHONPATH=/data/sgl-v100/python TRITON_CACHE_DIR=/data/cache/triton/cache timeout 3600 $PY scripts/bench/bench_fp8_channelwise_linear.py \
   --device 0 --arms served,gemm,triton,fused --m 1,2,4,8,16,32,64,128,256,512,1024,2048 --graph-max-m 32 \
   --out $FO/fp8-channelwise-fused-dev0.json > $FO/fp8-channelwise-fused-dev0.log 2>&1); rc=$?
L=$FO/fp8-channelwise-fused-dev0.log
flog "bench rc=$rc: rows $(grep -c '"arm"' $L), errors $(grep -c '"error"' $L), graph errors $(grep -c '"graph_error"' $L)"
flog "served-vs-fused bitwise equal: $(grep '"served-vs-fused"' $L | grep -c '"bitwise_equal": true') of $(grep -c '"served-vs-fused"' $L)"
flog "quant-check identical codes and scales: $(grep '"quant-check"' $L | grep '"codes_identical": 1.0' | grep -c '"scales_identical": true') of $(grep -c '"quant-check"' $L)"
(cd $R && PYTHONPATH=/data/sgl-dev-fp8fb/python TRITON_CACHE_DIR=/data/cache/triton/cache timeout 2400 $PY scripts/bench/test_fp8_fallback_fused.py \
   --device 0 --out $FO/fp8-fallback-fused-patch-dev0.json > $FO/fp8-fallback-fused-patch-dev0.log 2>&1); rc2=$?
flog "patch test (dev tree) rc=$rc2: $(tail -1 $FO/fp8-fallback-fused-patch-dev0.log | cut -c1-200)"
flog "GPU resets during the bench: $(( $(sudo -n dmesg 2>/dev/null | grep -c 'GPU reset begin') - resets0 ))"
echo "FP8 CHANNELWISE FUSED BENCH DONE"
