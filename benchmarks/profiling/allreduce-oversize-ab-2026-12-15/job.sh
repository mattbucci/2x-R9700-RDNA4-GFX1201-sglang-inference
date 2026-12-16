#!/usr/bin/env bash
# Issue 42: on a PCIe-linked pair, patch 129 keeps all-reduce inputs larger than the staging buffer on RCCL. Upstream
# reduces such inputs in buffer-sized pieces through the custom all-reduce instead. Which is faster for prefill, where
# every 4,096-token chunk is oversized? Both arms boot the same dev tree (the live tree plus one switch,
# SGLANG_RDNA4_CUSTOM_AR_OVERSIZE=rccl|chunk), preset qwen38 as shipped, order rccl chunk chunk rccl. Per boot:
# capabilities, cold prefill at 8K / 59K / 198K, decode_ab at four depths (greedy text must match across arms: the
# sum of two ranks is the same either way), and on the first boot of each arm the natural needle grid at 131K.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue42-allreduce-oversize}; export FLEET_PYTHONPATH=/data/sgl-v100-dev6/python
source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
[ -s $R/benchmarks/quality/haystack-platypus.txt ] || { flog "the natural haystack is missing in $R/benchmarks/quality"; echo "ISSUE42 ALLREDUCE STOPPED"; exit 4; }
fleet_pages
n=0
for arm in ${JOB_ORDER:-rccl chunk chunk rccl}; do
  n=$((n+1)); r=a; [ $n -gt 2 ] && r=b; tag=qwen38-$arm-$r
  fleet_up qwen38 $tag SGLANG_RDNA4_CUSTOM_AR_OVERSIZE=$arm; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE42 ALLREDUCE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag identity: $(grep -a -m1 -o 'custom all-reduce: uncached staging.*' $FO/$tag.server.log | cut -c1-160) | $(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid 2>/dev/null)/environ 2>/dev/null | grep -a -E '^(PYTHONPATH|SGLANG_RDNA4_CUSTOM_AR_OVERSIZE|SGLANG_USE_1STAGE_ALLREDUCE)=' | tr '\n' ' ')"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 8192,65536,221184 --runs 2 --label "$tag" --out $FO/$tag-prefill.json > $FO/$tag-prefill.log 2>&1); flog "$tag prefill rc=$?: $(tail -n 4 $FO/$tag-prefill.log | cut -c1-110 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  if [ $r = a ]; then
    (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag qwen38-allreduce-$arm --lengths 131072 --depths 0.1,0.5,0.9 --haystack benchmarks/quality/haystack-platypus.txt --flush > $FO/$tag-needle.log 2>&1); flog "$tag needle rc=$?: $(grep -a -E 'found|MISS|score' $FO/$tag-needle.log | cut -c1-90 | tr '\n' '|')"
  fi
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), rank data overflow $(grep -a -c 'Rank data buffer' $FO/$tag.server.log)"
done
fleet_down
/usr/bin/python3 -I - $FO <<'PY'
import glob, json, os, sys
fo = sys.argv[1]; rows = {}
for f in sorted(glob.glob(fo + "/qwen38-*-prefill.json")):
    tag = os.path.basename(f)[:-13]
    rows[tag] = {r["input_len"]: r["median_s"] for r in json.load(open(f)).get("rows", [])}
dec = {}
for f in sorted(glob.glob(fo + "/qwen38-*-decode.json")):
    tag = os.path.basename(f)[:-12]
    dec[tag] = {p["input_len"]: (p.get("median_tps"), p.get("runs_text_sha")) for p in json.load(open(f)).get("points", [])}
print("cold prefill, median s by input tokens:")
for t, r in rows.items(): print("  ", t, r)
print("decode tok/s by input tokens:")
for t, r in dec.items(): print("  ", t, {k: v[0] for k, v in r.items()})
depths = sorted({k for r in dec.values() for k in r})
for k in depths:
    shas = {t: json.dumps(r.get(k, (None, None))[1]) for t, r in dec.items()}
    print(f"greedy text at {k}: {'identical on every boot' if len(set(shas.values())) == 1 else 'DIFFERS ' + json.dumps(shas)[:300]}")
json.dump(dict(prefill_s=rows, decode={t: {str(k): v for k, v in r.items()} for t, r in dec.items()}), open(fo + "/summary.json", "w"), indent=1)
PY
echo "ISSUE42 ALLREDUCE DONE"
