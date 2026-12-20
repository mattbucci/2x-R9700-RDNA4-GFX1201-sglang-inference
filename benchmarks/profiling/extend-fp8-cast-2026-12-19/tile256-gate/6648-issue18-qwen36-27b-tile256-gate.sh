#!/usr/bin/env bash
# Issue 18: quality gate for the 32,32,4 extend tile on Qwen3.6-27B's head-dim-256 full-attention layers, against the
# served 64,64,4. Job 6645 (dev11, four boots s t256 t256 s): cold prefill 173.6 -> 157.3 s at 175K, 40.2 -> 38.2 s at
# 58K, an 8,192-token turn behind 175K 7.80 -> 6.66 s, decode unchanged, needle grid 4/4, caps 5/5; the deep greedy
# replies are identical within an arm and differ between arms (char 584 at 34K, char 77 at 138K), both coherent.
# Live tree (patch 175's SGLANG_EXTEND_TILE_BY_DIM), preset as shipped (FP8 build). Boots s t256 t256 s: capabilities
# on each arm's first boot; a greedy needle grid (thinking off) 32K / 128K / 224K requested x depth 0.1 / 0.5 / 0.9
# (cold); deep_context_probe at 196,608 requested (~176K tokens, both needles, thinking off): one greedy cold, then
# seven samples at the checkpoint's generation_config T=1.0, top_p 0.95, top_k 20 (three cold, four on the cache hit).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-qwen36-27b-tile256-gate}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c '_EXTEND_TILE_BY_DIM\[Lq\]' /data/sgl-v100/python/sglang/kernels/ops/attention/extend_attention.py)" = 1 ] || { echo "ISSUE18 QWEN36 TILE256 GATE REFUSED: live tree lacks patch 175"; exit 1; }
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
probe(){  # <tag> <key> <tokens> <temperature>
  (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $3 --slug $2 --full-attn 1 --temperature $4 \
     --top-p 0.95 --top-k 20 --save $FO/$1-$2.json >> $FO/$1-probe.log 2>&1)
  flog "$1 $2 rc=$?: $(tail -n 1 $FO/$1-probe.log | cut -c1-240)"
}
P=${JOB_PRESET:-qwen36-27b}; i=0
for arm in ${JOB_ARMS:-s t256 t256 s}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in s) t=;; t256) t=256:32,32,4;; *) echo "bad arm $arm"; exit 1;; esac
  if [ -n "$t" ]; then fleet_up $P $tag SGLANG_EXTEND_TILE_BY_DIM=$t; else fleet_up $P $tag; fi; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 QWEN36 TILE256 GATE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_EXTEND_TILE_BY_DIM|PYTHONPATH)=' | tr '\n' ' ') tile lines $(grep -a -c 'extend tile by head dim' $FO/$tag.server.log) $(grep -a -m1 -o "chunked_prefill_size': [0-9]*" $FO/$tag.server.log) $(grep -a -m1 -o "'model_path': '[^']*'" $FO/$tag.server.log | sed 's#.*/##')"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths 32768,131072,229376 \
     --depths 0.1,0.5,0.9 --think-off --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(grep -a -iE 'score' $FO/$tag-needle.log | tail -n 1 | cut -c1-80)"
  flush; probe $tag greedy-196608 196608 0
  for n in 1 2 3; do flush; probe $tag t10-cold$n 196608 1.0; done
  for n in 1 2 3 4; do probe $tag t10-hit$n 196608 1.0; done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE18 QWEN36 TILE256 GATE DONE"
