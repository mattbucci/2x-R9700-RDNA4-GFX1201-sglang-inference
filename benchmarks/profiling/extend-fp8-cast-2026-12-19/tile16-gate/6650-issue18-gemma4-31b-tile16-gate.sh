#!/usr/bin/env bash
# Issue 18: the 16,16,4 extend tile at head dim 512 on Gemma 4 31B (global layers 16/2 per rank), against patch 175's
# bit-identical default 16,64,4. On gemma4-12b (jobs 6641b, 6642z) 16,16,4 cut cold prefill 299 -> 157 s at 176K and
# 402 -> 252 s at 224K with every needle and probe passing; kernel sweep at the 31B shape 0.42-0.51x. The preset's AWQ
# checkpoint is gone: the preset now serves the local FP8 build (issue #12); preset as shipped at run time (chunk
# 1024 unless job 6649z moves it; 8192 runs out of memory, job 6646), 131K context. Boots t64 t16 t16 t64: capabilities on each arm's first boot;
# cold prefill at 64K / 136K requested (~59K / ~125K tokens); turn cost of 2,048 / 8,192 new tokens behind 128K requested;
# decode at 128; greedy needle grid 32K / 96K / 124K x depth 0.1 / 0.5 / 0.9 (cold); deep_context_probe at 139,264
# requested (~125K tokens, both needles, full attention): one greedy cold, then six samples at Gemma's recommended
# T=1.0, top_p 0.95, top_k 64 (two cold, four on the prefix-cache hit).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-gemma4-31b-tile16-gate-b}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c '_EXTEND_TILE_BY_DIM\[Lq\]' /data/sgl-v100/python/sglang/kernels/ops/attention/extend_attention.py)" = 1 ] || { echo "ISSUE18 G31B TILE16 GATE REFUSED: live tree lacks patch 175"; exit 1; }
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
probe(){  # <tag> <key> <tokens> <temperature>
  (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $3 --slug $2 --full-attn 1 --temperature $4 \
     --top-p 0.95 --top-k 64 --save $FO/$1-$2.json >> $FO/$1-probe.log 2>&1)
  flog "$1 $2 rc=$?: $(tail -n 1 $FO/$1-probe.log | cut -c1-240)"
}
P=gemma4-31b; i=0
for arm in ${JOB_ARMS:-t64 t16 t16 t64}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in t64) t=;; t16) t=512:16,16,4;; *) echo "bad arm $arm"; exit 1;; esac
  if [ -n "$t" ]; then
    fleet_up $P $tag SGLANG_EXTEND_TILE_BY_DIM=$t
  else
    fleet_up $P $tag
  fi; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 G31B TILE16 GATE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_EXTEND_TILE_BY_DIM|PYTHONPATH)=' | tr '\n' ' ') tile lines $(grep -a -c 'extend tile by head dim' $FO/$tag.server.log) $(grep -a -m1 -o "chunked_prefill_size': [0-9]*" $FO/$tag.server.log) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log)"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  flush
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,139264 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s|median' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 131072 --suffix-tokens 2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --maxtok 200 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths 32768,98304,126976 \
     --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(grep -a -iE 'score' $FO/$tag-needle.log | tail -n 1 | cut -c1-80)"
  flush; probe $tag greedy-139264 139264 0
  for n in 1 2; do flush; probe $tag t10-cold$n 139264 1.0; done
  for n in 1 2 3 4; do probe $tag t10-hit$n 139264 1.0; done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE18 G31B TILE16 GATE DONE"
