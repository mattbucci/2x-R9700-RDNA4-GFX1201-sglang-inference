#!/usr/bin/env bash
# Per-channel FP8 linear on gfx1201 (the local FP8 builds: gemma4-31b, qwen36-27b, qwen3vl-32b, ...). Serving takes
# apply_fp8_linear's fallback: torch._scaled_mm with unit scales into an fp32 M x N buffer, then the scales in fp32
# passes. Job 6649z: gemma4-31b at chunk 4096 hung card 2 inside that call on two boots (GPU reset, MES REMOVE_QUEUE
# timeout); FP8 decode runs 21.1 tok/s against 37.0 for the old AWQ build. Kernel speed and accuracy rows at the
# served per-rank shapes: served fallback, its GEMM alone, triton_scaled_mm (scales fused), rowwise torch._scaled_mm;
# M 1..4096 (the served and GEMM arms stop at 2048), events plus HIP-graph replay to M 16. Cards free, device 0 only.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/fp8-channelwise-linear}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_down
resets0=$(sudo -n dmesg 2>/dev/null | grep -c 'GPU reset begin')
if [ "$DRY" = 1 ]; then flog "DRY bench: $(/usr/bin/python3 -I $R/scripts/bench/bench_fp8_channelwise_linear.py --list | wc -l) shapes"; echo "FP8 CHANNELWISE BENCH DONE"; exit 0; fi
(cd $R && PYTHONPATH=/data/sgl-v100/python TRITON_CACHE_DIR=/data/cache/triton/cache timeout 3600 $PY scripts/bench/bench_fp8_channelwise_linear.py \
   --device 0 --out $FO/fp8-channelwise-dev0.json > $FO/fp8-channelwise-dev0.log 2>&1); rc=$?
flog "bench rc=$rc: rows $(grep -c '"arm"' $FO/fp8-channelwise-dev0.log), errors $(grep -c '"error"' $FO/fp8-channelwise-dev0.log), graph errors $(grep -c '"graph_error"' $FO/fp8-channelwise-dev0.log)"
flog "GPU resets during the bench: $(( $(sudo -n dmesg 2>/dev/null | grep -c 'GPU reset begin') - resets0 ))"
echo "FP8 CHANNELWISE BENCH DONE"
