#!/usr/bin/env bash
# Issue 30 follow-up: qwen36-27b on its FP8 build boots a 176,940-token pool under the preset's --mem-fraction 0.80,
# below the 262,144-token context it declares, with 6.5 GB per card left after the pools (job 5900). Arms: m80 as
# shipped (one request above the pool, to record what the server answers), then m85 through the launcher's
# --mem-fraction, and m87 only if m85 leaves the pool under 270,000 tokens. The raised arms record pool, memory left,
# capabilities, cold prefill at 7.4K / 58.8K / 198K, decode at four depths, a natural-haystack needle at 197K x three
# depths and the VRAM in use after the deep work.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue30-qwen36-27b-mem}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}
trap fleet_free EXIT
fleet_pages
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$d $(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB  "; done; }
arm(){
  local a=$1 tag=qwen36-27b-$1 rc pool
  FLEET_LAUNCH_ARGS=""; [ $a != m80 ] && FLEET_LAUNCH_ARGS="--mem-fraction 0.${a#m}"
  fleet_up qwen36-27b $tag MODEL=$M/Qwen3.6-27B-FP8; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE30 QWEN36-27B MEM STOPPED"; exit 2; }
  [ $rc != 0 ] && { POOL=0; return 1; }
  pool=$(grep -a -o -m1 'max_total_num_tokens=[0-9]*' $FO/$tag.server.log | cut -d= -f2); POOL=${pool:-0}
  flog "$tag pool $pool tokens | $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mem-fraction-static [0-9.]+|--context-length [0-9]+|--max-mamba-cache-size [0-9]+' | tr '\n' ' ')| $(grep -a -m1 -o 'Load weight end.*' $FO/$tag.server.log | grep -o 'avail mem=.*' | cut -c1-60) | $(grep -a -o 'Memory pool end. avail mem=[0-9.]* GB' $FO/$tag.server.log | sort -u | tr '\n' ' ')"
  if [ $a = m80 ]; then
    (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 221184 --runs 1 --label "$tag" --out $FO/$tag-prefill.json > $FO/$tag-prefill.log 2>&1); flog "$tag one request above the pool rc=$?: $(grep -a -i -m2 -E 'error|400|exceeds|longer' $FO/$tag-prefill.log | cut -c1-260 | tr '\n' '|')"
    flog "$tag server said: $(grep -a -m1 -o -E 'Input length \([0-9]+ tokens\) exceeds[^"]{0,200}|The input \([0-9]+ tokens\) is longer[^"]{0,200}' $FO/$tag.server.log | cut -c1-300)"
    return 0
  fi
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 8192,65536,221184 --runs 1 --label "$tag" --out $FO/$tag-prefill.json > $FO/$tag-prefill.log 2>&1); flog "$tag prefill rc=$?: $(tail -n 4 $FO/$tag-prefill.log | cut -c1-110 | tr '\n' '|')"
  flog "$tag VRAM after the 198K prefill: $(vram)"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 196608 --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
  flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-400)"
  flog "$tag VRAM at the end: $(vram)"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), out-of-memory lines $(grep -a -c -i -E 'out of memory|OutOfMemory' $FO/$tag.server.log)"
}
for a in ${JOB_ARMS:-m80 m85}; do arm $a; done
if [ -z "${JOB_ARMS:-}" ] && [ "${POOL:-0}" -lt 270000 ] && [ "$DRY" != 1 ]; then flog "m85 leaves $POOL tokens: trying 0.87"; arm m87; fi
fleet_down
echo "ISSUE30 QWEN36-27B MEM DONE"
