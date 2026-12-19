#!/usr/bin/env bash
# Issues 18 / 36 serving A/B: the Triton extend kernel casts the fp8 cache (and its probabilities) with Triton's
# integer sequences on gfx1201. Dev tree /data/sgl-v100-dev8 = live tree + two switches, both default off:
# SGLANG_EXTEND_HWCVT=1 casts with the gfx12 instructions (inline asm; job 6580: bit-identical, kernel 0.48-0.51x),
# SGLANG_EXTEND_BF16_GATHER=k gathers each call's prefix K into a dense bf16 scratch once (with HWCVT: 0.31-0.34x,
# bit-identical). This copy: nemotron-omni as shipped (fp8 KV, fp8 QK on, so only the probability cast changes; kernel
# 0.84-0.87x in job 6580), boots base hw hw base. Per boot:
# deep greedy identity (cold 32K and 131K prompts, full reply hashes), cold prefill TTFT at 64K and 192K, agent-turn
# extend cost (512 / 2048 / 8192 new tokens behind 64K and 192K), decode at 128 and 192K, capabilities on each
# arm's first boot. Pass: replies identical to the control (and control b1 = b4), faster extend, decode unchanged.
PRESET=${JOB_PRESET:-nemotron-omni}; DEPTHS=${JOB_DEPTHS:-65536,196608}; ARMS=${JOB_ARMS:-0 hw hw 0}
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gather-$PRESET}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
export FLEET_PYTHONPATH=/data/sgl-v100-dev8/python
[ $(grep -c -E '_EXTEND_BF16_GATHER = os.environ.get\("SGLANG_EXTEND_BF16_GATHER"|os.environ.get\("SGLANG_EXTEND_HWCVT"' $FLEET_PYTHONPATH/sglang/kernels/ops/attention/extend_attention.py) = 2 ] || { echo "ISSUE18 A/B REFUSED: dev tree lacks the switches"; exit 1; }
i=0
for v in $ARMS; do
  i=$((i+1)); case $v in 0) arm=base g=0 h=0;; hw) arm=hwcvt g=0 h=1;; khw) arm=gatherk-hwcvt g=k h=1;; k) arm=gatherk g=k h=0;; kv) arm=gatherkv g=kv h=0;; *) echo "bad arm $v"; exit 1;; esac
  tag=$PRESET-$arm-b$i
  fleet_up $PRESET $tag SGLANG_EXTEND_BF16_GATHER=$g SGLANG_EXTEND_HWCVT=$h EXTRA_ARGS=--enable-cache-report; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid)
  flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_BF16_GATHER|SGLANG_EXTEND_HWCVT|PYTHONPATH)=' | tr '\n' ' ') cache-report $(grep -a -c "'enable_cache_report': True" $FO/$tag.server.log)"
  if [ $i -le 3 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cat $FO/$tag-ident.log | cut -c1-100 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts $DEPTHS --runs 2 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths $DEPTHS --suffix-tokens 512,2048,8192 --runs 3 \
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
echo "ISSUE18 GATHER A/B DONE $PRESET"
