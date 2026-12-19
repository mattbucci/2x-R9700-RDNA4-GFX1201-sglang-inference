#!/usr/bin/env bash
# Issue 13 x patch 172: does a more accurate prefill attention move the ~198K verbatim-recall boundary?
# The Triton extend kernel on an fp8 cache casts its probabilities to fp8 for the P.V dot (relative error against
# fp32 attention 0.019-0.030 in jobs 6580 / 6596). SGLANG_EXTEND_BF16_GATHER=kv (patch 172, live tree) gathers K and V
# into a dense bf16 scratch once per call, so the probabilities stay bf16 (error 0.0022) and the kernel is faster
# (north-mini 0.25-0.31x, nemotron-omni 0.86-0.92x). It changes the arithmetic, so this is a quality A/B, not identity.
# Protocol of jobs 5960 / 5977 (scripts/eval/deep_context_probe.py --full-attn 0, thinking off, 1,024 tokens):
# per boot a cold greedy probe at 184320 and 221184 (~165K / ~198K prompt tokens), then six T=0.7 samples at 221184
# (two cold, four on the prefix-cache hit). Boots control kv kv control per preset (12 samples per arm at 198K).
# Controls: north-mini preset default (k), nemotron-omni preset default (0).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue13-prekv-deep-probe}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
EA=/data/sgl-v100/python/sglang/kernels/ops/attention/extend_attention.py
[ "$(grep -c 'assert _EXTEND_BF16_GATHER in ("0", "k", "kv")' $EA)" = 1 ] || { echo "ISSUE13 PREKV REFUSED: live tree lacks patch 172"; exit 1; }
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
probe(){  # <tag> <key> <tokens> <temperature>
  (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $3 --slug $2 --full-attn 0 --temperature $4 --save $FO/$1.json >> $FO/$1.log 2>&1)
  flog "$1 $2 rc=$?: $(tail -n 1 $FO/$1.log | cut -c1-260)"
}
for PRESET in ${JOB_PRESETS:-north-mini nemotron-omni}; do
  case $PRESET in north-mini) CTL=k;; *) CTL=0;; esac
  i=0
  for g in $CTL kv kv $CTL; do
    i=$((i+1)); tag=$PRESET-gather$g-b$i
    fleet_up $PRESET $tag EXTEND_BF16_GATHER=$g SGLANG_EXTEND_BF16_GATHER=$g; rc=$?
    [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE13 PREKV STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    pid=$(cat $FO/$tag.pid 2>/dev/null)
    [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(SGLANG_EXTEND_BF16_GATHER|SGLANG_EXTEND_HWCVT|SGLANG_EXTEND_FP8_QK)=' | tr '\n' ' ')"
    flush; probe $tag greedy-184320 184320 0
    flush; probe $tag greedy-221184 221184 0
    for n in 1 2; do flush; probe $tag t07-cold$n 221184 0.7; done
    for n in 1 2 3 4; do probe $tag t07-hit$n 221184 0.7; done
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
  done
done
fleet_down
echo "ISSUE13 PREKV DEEP PROBE DONE"
