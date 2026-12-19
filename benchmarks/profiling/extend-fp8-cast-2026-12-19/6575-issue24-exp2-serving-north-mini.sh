#!/usr/bin/env bash
# Issue 24 / 18 serving A/B: base-2 online softmax in the Triton extend kernel (SGLANG_EXTEND_EXP2=1, dev tree
# /data/sgl-v100-dev7 = live tree + that switch, default off) against the kernel as served, on the north-mini preset as
# shipped. Kernel bench (job 6550): 0.79-0.91x the time at north-mini's per-rank shape (fp8 KV, fp8 QK off), same output. Boots A B B A from the
# same dev tree, the switch the only difference. Per boot: cold prefill TTFT at 64K and 192K, the agent-turn extend
# cost (512 / 2048 / 8192 new tokens behind a cached 64K and 192K prefix), decode at 128 and 192K, capabilities on
# each arm's first boot. Pass: lower extend TTFT on both B boots, decode and capabilities unchanged.
PRESET=${JOB_PRESET:-north-mini}; DEPTHS=${JOB_DEPTHS:-65536,196608}
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue24-exp2-$PRESET}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
export FLEET_PYTHONPATH=/data/sgl-v100-dev7/python
grep -q '_EXTEND_EXP2 = os.environ.get("SGLANG_EXTEND_EXP2"' $FLEET_PYTHONPATH/sglang/kernels/ops/attention/extend_attention.py || { echo "ISSUE24 A/B REFUSED: dev tree lacks the switch"; exit 1; }
i=0
for v in 0 1 1 0; do
  i=$((i+1)); arm=$([ $v = 1 ] && echo exp2 || echo base); tag=$PRESET-$arm-b$i
  fleet_up $PRESET $tag SGLANG_EXTEND_EXP2=$v EXTRA_ARGS=--enable-cache-report; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE24 A/B STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid)
  flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_EXP2|PYTHONPATH)=' | tr '\n' ' ') cache-report $(grep -a -c "'enable_cache_report': True" $FO/$tag.server.log)"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts $DEPTHS --runs 2 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(tail -n 3 $FO/$tag-ttft.log | cut -c1-120 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths $DEPTHS --suffix-tokens 512,2048,8192 --runs 3 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?: $(tail -n 8 $FO/$tag-extend.log | cut -c1-120 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,196608 --runs 3 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE24 EXP2 A/B DONE $PRESET"
