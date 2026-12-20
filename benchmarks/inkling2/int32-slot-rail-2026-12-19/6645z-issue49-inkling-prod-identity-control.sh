#!/usr/bin/env bash
# Issue 49 control for job 6644: at the production Inkling 2 flags, the four-cell concurrent greedy identity (2K / 9K /
# 30K / 70K requested, 256 tokens, one flush, all cells at once) differed between the int32 boot and the int64 boot
# from char 22 to 376, and concurrent_decode read 86.9 / 225.7 / 662.9 vs 69.3 / 291.9 / 669.4 tok/s at 1 / 8 / 32
# (one run each). Without a same-setting control neither says anything about patch 174. Boots i32 1 0 0 1 at the same
# flags; per boot the concurrent identity twice (same-boot repeat) and concurrent_decode twice. Production stays down.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue49-inkling-prod-identity-control}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c '_INKLING_I32_SLOTS = ' /data/sgl-v100/python/sglang/srt/layers/attention/triton_backend.py)" = 1 ] || { echo "ISSUE49 PROD CONTROL REFUSED: live tree lacks patch 174"; exit 1; }
P=inkling2; i=0
for h in ${JOB_ARMS:-1 0 0 1}; do
  i=$((i+1)); tag=$P-prod-i32s$h-b$i
  fleet_up $P $tag SGLANG_RDNA4_INKLING_I32_SLOTS=$h INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 _ENV_MEM=0.82 \
    "EXTRA_ARGS=--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE49 PROD CONTROL STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag served: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) $(grep -a -m1 -oE "max_running_requests': [0-9]+" $FO/$tag.server.log)"
  for r in 1 2; do
    (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --concurrent --lengths 2048,9000,30000,70000 --max-tokens 256 \
       --out $FO/$tag-cident-r$r.json > $FO/$tag-cident-r$r.log 2>&1)
    flog "$tag concurrent identity r$r rc=$?: $(cut -c1-100 $FO/$tag-cident-r$r.log | tr '\n' '|')"
  done
  for r in 1 2; do
    (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,8,32 --reasoning-effort none --label $tag-r$r --out $FO/$tag-conc-r$r.json > $FO/$tag-conc-r$r.log 2>&1)
    flog "$tag concurrent_decode r$r rc=$?: $(grep -a 'n=' $FO/$tag-conc-r$r.log | cut -c1-60 | tr '\n' '|')"
  done
  flog "$tag route: $(grep -a -o 'rel-bias split-KV kernel active.*' $FO/$tag.server.log | sort | uniq -c | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-prod-*-b$n-cident-r1.json $FO/$P-prod-*-b$n-cident-r2.json 2>/dev/null; done) > $FO/cident-compare.log 2>&1)
flog "concurrent identity compare (b1r1 b1r2 b2r1 ... b4r2): $(tr '\n' '|' < $FO/cident-compare.log | cut -c1-1500)"
echo "ISSUE49 PROD CONTROL DONE"
