#!/usr/bin/env bash
# Issue 18, patch 173 candidate: patch 172's gfx12 fp8 casts in the split-KV prefix stages (verify_splitkv: the
# <=256-token turn route on flint / qwen36 and the per-head verify; verify_gqa_rdna4: qwen38's DSpark target verify on
# every decode cycle). Kernel (job 6612): bit-identical, 0.92x per qwen38 verify layer at 197K, 0.80-0.89x on flint's
# turn chunks. Dev tree /data/sgl-v100-dev9 = live tree + the change, switch SGLANG_SPLITKV_HWCVT (default 1).
#   1. GPU unit test scripts/test/test_splitkv_fp8_cast.py on dev9 (bit-identity on 9 cases).
#   2. qwen38 (DSpark), boots 0 1 1 0: deep greedy identity at 32K / 131K, decode_ab at the canonical depths with
#      --decode-log-interval 4, cycle ms + accept length per depth by scripts/bench/dspark_cycle_times.py.
#   3. flint, boots 0 1 1 0: deep greedy identity, turn cost of 16 / 64 / 256 new tokens behind 64K and 192K.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-splitkv-hwcvt}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
DEV=/data/sgl-v100-dev9/python
[ "$(grep -c '_SPLITKV_HWCVT = (' $DEV/sglang/kernels/ops/attention/verify_splitkv.py)" = 1 ] || { echo "ISSUE18 SPLITKV A/B REFUSED: dev9 lacks the switch"; exit 1; }
if [ "$DRY" != 1 ]; then
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)" = 000 ] || { echo "ISSUE18 SPLITKV A/B REFUSED: a server answers on 23334"; exit 1; }
  (cd $R && HIP_VISIBLE_DEVICES=0 PYTHONPATH=$DEV timeout 900 $PY scripts/test/test_splitkv_fp8_cast.py > $FO/unit.log 2>&1)
  rc=$?; flog "unit rc=$rc: $(grep -a -E 'PASS|FAIL|failures' $FO/unit.log | tr '\n' '|' | cut -c1-900)"
  [ $rc = 0 ] || { echo "ISSUE18 SPLITKV A/B STOPPED: unit test failed"; exit 1; }
fi
export FLEET_PYTHONPATH=$DEV
ab(){  # <preset> <extra args>
  local preset=$1 extra=$2 i=0 h tag pid rc
  for h in 0 1 1 0; do
    i=$((i+1)); tag=$preset-hw$h-b$i
    fleet_up $preset $tag SGLANG_SPLITKV_HWCVT=$h "EXTRA_ARGS=$extra"; rc=$?
    [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 SPLITKV A/B STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    pid=$(cat $FO/$tag.pid 2>/dev/null)
    [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_SPLITKV_HWCVT|SGLANG_EXTEND_HWCVT|SGLANG_RDNA4_VERIFY_GQA|SGLANG_EXTEND_SPLITKV_MAX_TOKENS|PYTHONPATH)=' | tr '\n' ' ')"
    (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
    flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
    if [ $preset = qwen38 ]; then
      (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,221184 --runs 3 --maxtok 200 --label $tag \
         --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
      flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
    else
      (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 65536,196608 --suffix-tokens 16,64,256 --runs 3 \
         --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
      flog "$tag extend rc=$?"
      flog "$tag route lines: $(grep -a -c 'extend split-KV route active' $FO/$tag.server.log)"
    fi
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
  done
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$preset-*-b$n-ident.json 2>/dev/null; done) > $FO/$preset-identity-compare.log 2>&1)
  flog "$preset identity compare: $(tr '\n' '|' < $FO/$preset-identity-compare.log | cut -c1-600)"
}
ab qwen38 "--decode-log-interval 4"
[ "$DRY" = 1 ] || (cd $R && $PY scripts/bench/dspark_cycle_times.py $(for n in 1 2 3 4; do f=$(ls $FO/qwen38-*-b$n.server.log 2>/dev/null); [ -n "$f" ] && echo "--arm $(basename $f .server.log)=$f"; done) --out $FO/qwen38-cycles.json > $FO/qwen38-cycles.log 2>&1)
flog "qwen38 cycles: $(tr '\n' '|' < $FO/qwen38-cycles.log 2>/dev/null | cut -c1-900)"
ab flint ""
fleet_down
echo "ISSUE18 SPLITKV A/B DONE"
