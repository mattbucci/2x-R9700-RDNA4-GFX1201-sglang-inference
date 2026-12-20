#!/usr/bin/env bash
# Patch 174 at the production Inkling 2 configuration (32 slots, decode graphs to 32, LoopCD, stripped thinking cache,
# sliding-window pool ratio 0.25, memory fraction 0.82; /data/tools/inkling2-prod/start.sh) on the test port: the
# int32 rail is max_bs x 262,144 x 4 bytes per backend (32 MiB at 32 slots, target and draft), 8x the A/B's. Boots
# int32 on, then off: boot, KV pool size, route line, capabilities, concurrent_decode at 1 / 8 / 32 (thinking off),
# four concurrent greedy cells, faults. Production itself stays down.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue49-inkling-prod-flags}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c '_INKLING_I32_SLOTS = ' /data/sgl-v100/python/sglang/srt/layers/attention/triton_backend.py)" = 1 ] || { echo "ISSUE49 PROD CHECK REFUSED: live tree lacks patch 174"; exit 1; }
P=inkling2; i=0
for h in 1 0; do
  i=$((i+1)); tag=$P-prod-i32s$h-b$i
  fleet_up $P $tag SGLANG_RDNA4_INKLING_I32_SLOTS=$h INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 _ENV_MEM=0.82 \
    "EXTRA_ARGS=--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE49 PROD CHECK STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag served: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) $(grep -a -m1 -oE "max_running_requests': [0-9]+" $FO/$tag.server.log) $(grep -a -o -E 'Capture cuda graph end[^\n]{0,80}' $FO/$tag.server.log | tail -n 1 | cut -c1-120)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
  flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,8,32 --reasoning-effort none --label $tag --out $FO/$tag-conc.json > $FO/$tag-conc.log 2>&1)
  flog "$tag concurrent_decode rc=$?: $(grep -a 'n=' $FO/$tag-conc.log | tr '\n' '|' | cut -c1-300)"
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --concurrent --lengths 2048,9000,30000,70000 --max-tokens 256 \
     --out $FO/$tag-cident.json > $FO/$tag-cident.log 2>&1)
  flog "$tag concurrent identity rc=$?: $(cut -c1-100 $FO/$tag-cident.log | tr '\n' '|')"
  flog "$tag route: $(grep -a -o 'rel-bias split-KV kernel active.*' $FO/$tag.server.log | sort | uniq -c | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $FO/$P-prod-i32s1-b1-cident.json $FO/$P-prod-i32s0-b2-cident.json > $FO/cident-compare.log 2>&1)
flog "concurrent identity compare: $(tr '\n' '|' < $FO/cident-compare.log | cut -c1-600)"
echo "ISSUE49 PROD CHECK DONE"
