#!/usr/bin/env bash
# Patches 172 + 173 identity check on the other fp8-cache Triton presets (both switches default on for gfx120x):
# arms 0 = SGLANG_EXTEND_HWCVT=0 SGLANG_SPLITKV_HWCVT=0 (Triton's casts), 1 = both on (as shipped), live tree,
# boots 0 1 1 0. Unit tests and kernel benches show bit-identical outputs; this checks served replies and speed.
# deep greedy identity (cold 32K and 131K prompts, full reply hashes), cold prefill TTFT at 64K and 192K, agent-turn
# extend cost (64 / 256 / 2048 / 8192 new tokens behind 64K and 192K; 64 and 256 run the patch 173 turn route), decode at 128 and 192K, capabilities on each
# arm's first boot. Pass: replies identical to the control (and control b1 = b4), faster extend, decode unchanged.
PRESET=${JOB_PRESET:-gemma4-12b}; DEPTHS=${JOB_DEPTHS:-65536,196608}; ARMS=${JOB_ARMS:-0 1 1 0}
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-hwcvt-identity-$PRESET}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c "_SPLITKV_HWCVT = (" /data/sgl-v100/python/sglang/kernels/ops/attention/verify_splitkv.py)" = 1 ] || { echo "HWCVT IDENTITY REFUSED: live tree lacks patch 173"; exit 1; }
i=0
for v in $ARMS; do
  i=$((i+1)); case $v in 0) arm=tritoncast h=0;; 1) arm=hwcvt h=1;; *) echo "bad arm $v"; exit 1;; esac
  tag=$PRESET-$arm-b$i
  fleet_up $PRESET $tag SGLANG_EXTEND_HWCVT=$h SGLANG_SPLITKV_HWCVT=$h; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "HWCVT IDENTITY STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid)
  flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_HWCVT|SGLANG_SPLITKV_HWCVT|SGLANG_EXTEND_FP8_QK|SGLANG_EXTEND_SPLITKV_MAX_TOKENS)=' | tr '\n' ' ')"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cat $FO/$tag-ident.log | cut -c1-100 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts $DEPTHS --runs 2 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths $DEPTHS --suffix-tokens 64,256,2048,8192 --runs 3 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,196608 --runs 3 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4 5 6; do ls $FO/$PRESET-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-600)"
echo "HWCVT IDENTITY DONE $PRESET"
