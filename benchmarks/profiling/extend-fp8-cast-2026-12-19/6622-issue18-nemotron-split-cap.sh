#!/usr/bin/env bash
# Issue 18 follow-up: decode attention split cap on nemotron-omni. With one KV head per rank the grouped decode
# kernel runs one program per split; the cap of 64 (patch 086) leaves 64 programs on 64 CUs. Kernel (job 6613): cap
# 128 is 0.81x at 174K and 0.74x at 246K for nemotron-omni's shape, equal at 64K, slower for every two-KV-head shape
# (north-mini, qwen36), so this is a per-preset question. Changes the split-softmax reduction order (numerics).
# Boots cap 64 / 128 / 128 / 64 (SGLANG_KV_SPLITS_OVERRIDE; empty = the default 64), per boot: capabilities, decode_ab
# at 128 / 8K / 64K / 216K / 240K (5 runs, 80 tokens), greedy deep probe at 184320 / 221184 (#13 protocol), faults.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-nemotron-split-cap}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
i=0
for c in 64 128 128 64; do
  i=$((i+1)); tag=nemotron-omni-cap$c-b$i
  v=""; [ $c != 64 ] && v=$c
  fleet_up nemotron-omni $tag SGLANG_KV_SPLITS_OVERRIDE=$v; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 SPLIT CAP STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^SGLANG_KV_SPLITS_OVERRIDE=' | tr '\n' ' ') server args: $(grep -a -o -m1 "'triton_attention_num_kv_splits': [0-9]*" $FO/$tag.server.log)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
  flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,221184,245760 --runs 5 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  for t in 184320 221184; do
    flush; (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $t --slug greedy-$t --full-attn 0 --temperature 0 --save $FO/$tag-probe.json >> $FO/$tag-probe.log 2>&1)
    flog "$tag probe $t rc=$?: $(tail -n 1 $FO/$tag-probe.log | cut -c1-220)"
  done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE18 SPLIT CAP DONE"
