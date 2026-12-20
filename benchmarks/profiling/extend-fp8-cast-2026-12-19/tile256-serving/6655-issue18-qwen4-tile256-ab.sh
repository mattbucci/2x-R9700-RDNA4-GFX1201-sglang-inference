#!/usr/bin/env bash
# Issue 18: the 32,32,4 extend tile at head dim 256 on Qwen4-35B-A3B (8/1 per rank, bf16 cache, QSA, MTP draft at 2 steps; whether its full-attention prefill reaches this kernel is part of the question),
# against the served 64,64,4. Adopted on qwen36-27b (c0e991f, cold prefill -9.5 % at 175K) and qwen36-moe (e0afe3e,
# -13 %), whose per-rank shapes match. Live tree (patch 175), preset as shipped, the same measurements and gate as job
# 6649: boots s t256 t256 s; capabilities on each arm's first boot; deep greedy identity 32K / 131K; cold prefill
# 64K / 192K; turn cost of 256 / 2,048 / 8,192 new tokens behind 192K; decode at 128 and 192K; needle grid (thinking
# off) 32K / 128K / 224K x depth 0.1 / 0.5 / 0.9; deep_context_probe at 196,608 requested (thinking off): one greedy
# cold, then five samples at the checkpoint's T=1.0, top_p 0.95, top_k 20 (two cold, three on the cache hit).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue18-qwen4-tile256}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
[ "$(grep -c '_EXTEND_TILE_BY_DIM\[Lq\]' /data/sgl-v100/python/sglang/kernels/ops/attention/extend_attention.py)" = 1 ] || { echo "ISSUE18 QWEN4 TILE256 REFUSED: live tree lacks patch 175"; exit 1; }
flush(){ [ "$DRY" = 1 ] && return 0; curl -s -o /dev/null -m 60 -X POST http://127.0.0.1:23334/flush_cache; }
probe(){  # <tag> <key> <tokens> <temperature>
  (cd $R && $PY scripts/eval/deep_context_probe.py --port 23334 --tokens $3 --slug $2 --full-attn 1 --temperature $4 \
     --top-p 0.95 --top-k 20 --save $FO/$1-$2.json >> $FO/$1-probe.log 2>&1)
  flog "$1 $2 rc=$?: $(tail -n 1 $FO/$1-probe.log | cut -c1-240)"
}
P=${JOB_PRESET:-qwen4}; i=0
for arm in ${JOB_ARMS:-s t256 t256 s}; do
  i=$((i+1)); tag=$P-$arm-b$i
  case $arm in s) t=;; t256) t=256:32,32,4;; *) echo "bad arm $arm"; exit 1;; esac
  if [ -n "$t" ]; then fleet_up $P $tag SGLANG_EXTEND_TILE_BY_DIM=$t; else fleet_up $P $tag; fi; rc=$?
  [ $rc = 2 ] && { flog "GPU fault: stopping"; echo "ISSUE18 QWEN4 TILE256 STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  pid=$(cat $FO/$tag.pid 2>/dev/null)
  [ -n "$pid" ] && flog "$tag environ: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(SGLANG_EXTEND_TILE_BY_DIM|SGLANG_EXTEND_FP8_QK|PYTHONPATH)=' | tr '\n' ' ') tile lines $(grep -a -c 'extend tile by head dim' $FO/$tag.server.log) $(grep -a -m1 -o "chunked_prefill_size': [0-9]*" $FO/$tag.server.log) $(grep -a -m1 -o "'model_path': '[^']*'" $FO/$tag.server.log | sed 's#.*/##')"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
    flog "$tag caps rc=$?: $(grep -a passed $FO/$tag-cap.log | tail -n 1 | cut -c1-60)"
  fi
  (cd $R && $PY scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out $FO/$tag-ident.json > $FO/$tag-ident.log 2>&1)
  flog "$tag identity rc=$?: $(cut -c1-100 $FO/$tag-ident.log | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 65536,196608 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'tok/s' $FO/$tag-ttft.log | cut -c1-80 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/measure_extend_cost.py --port 23334 --depths 196608 --suffix-tokens 256,2048,8192 --runs 2 \
     --label $tag --out $FO/$tag-extend.json > $FO/$tag-extend.log 2>&1)
  flog "$tag extend rc=$?: $(grep -a -A3 'TTFT ms' $FO/$tag-extend.log | tail -n 3 | tr -s ' ' | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,196608 --runs 3 --maxtok 80 --label $tag \
     --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-60 | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --lengths 32768,131072,229376 \
     --depths 0.1,0.5,0.9 --think-off --flush > $FO/$tag-needle.log 2>&1; rc=$?; mv -f benchmarks/quality/$tag-needle.json $FO/ 2>/dev/null; exit $rc)
  flog "$tag needle rc=$?: $(grep -a -iE 'score' $FO/$tag-needle.log | tail -n 1 | cut -c1-80)"
  flush; probe $tag greedy-196608 196608 0
  for n in 1 2; do flush; probe $tag t10-cold$n 196608 1.0; done
  for n in 1 2 3; do probe $tag t10-hit$n 196608 1.0; done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log), oom $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
(cd $R && $PY scripts/eval/deep_greedy_identity.py --compare $(for n in 1 2 3 4; do ls $FO/$P-*-b$n-ident.json 2>/dev/null; done) > $FO/identity-compare.log 2>&1)
flog "identity compare: $(tr '\n' '|' < $FO/identity-compare.log | cut -c1-700)"
echo "ISSUE18 QWEN4 TILE256 DONE"
