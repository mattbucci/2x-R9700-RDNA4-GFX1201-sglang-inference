#!/usr/bin/env bash
# Issues 18 / 64: the per-channel FP8 fallback (every dense linear of the local FP8 builds on gfx12) fused into two
# Triton launches around the same GEMM, dev tree /data/sgl-dev-fp8fb, switch SGLANG_HIP_FP8_FALLBACK_FUSED (job 6650zz:
# kernel bit-identity and speed). Serving A/B per preset as shipped, both arms from the dev tree, boots off / on / on /
# off: the switch in the server environ and the one-time "fused quantizer" log line; capabilities; greedy identity at
# 8K and 32K requested (must match across all four boots); decode at 128 / 8K / 32K; cold prefill at 64K; turn cost of
# 2,048 / 8,192 new tokens behind 64K; fault, traceback and OOM counts.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/fp8-fallback-fused-serving}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
export FLEET_PYTHONPATH=/data/sgl-dev-fp8fb/python
[ -f /data/sgl-dev-fp8fb/python/sglang/srt/layers/quantization/fp8_utils.py ] || { flog "dev tree missing"; exit 1; }
for P in ${JOB_PRESETS:-gemma4-31b qwen36-27b}; do
  i=0
  for arm in ${JOB_ARMS:-off on on off}; do
    i=$((i+1)); tag=$P-$arm-b$i
    if [ $arm = on ]; then fleet_up $P $tag SGLANG_HIP_FP8_FALLBACK_FUSED=1; else fleet_up $P $tag SGLANG_HIP_FP8_FALLBACK_FUSED=0; fi; rc=$?
    [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "FP8 FALLBACK FUSED SERVING A/B STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    pid=$(cat $FO/$tag.pid 2>/dev/null)
    [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_HIP_FP8_FALLBACK_FUSED|PYTHONPATH)=' | tr '\n' ' ') fused lines $(grep -a -c 'fused quantizer and epilogue' $FO/$tag.server.log) $(grep -a -m1 -o "chunked_prefill_size': [0-9]*" $FO/$tag.server.log) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) $(grep -a -m1 -o "'model_path': '[^']*'" $FO/$tag.server.log | sed 's#.*/##')"
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
    (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 8192,32768 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
    flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
    (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,32768 --runs 3 --maxtok 200 --label $tag \
       --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
    flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
    (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
    flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
    (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 65536 --suffix-tokens 2048,8192 --runs 2 \
       --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
    flog "$tag extend rc=$?: $(grep -a -A3 'TTFT ms' $FO/$tag-extend.log | tail -n 2 | tr -s ' ' | tr '\n' '|')"
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
  done
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/$P-identity-compare.log 2>&1)
  flog "$P identity compare: $(tr '\n' '|' < $FO/$P-identity-compare.log | cut -c1-700)"
done
fleet_down
echo "FP8 FALLBACK FUSED SERVING A/B DONE"
