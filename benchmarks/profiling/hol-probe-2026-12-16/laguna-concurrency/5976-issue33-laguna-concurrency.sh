#!/usr/bin/env bash
# Issue 33 (R97-O), the concurrency half on laguna. The head-of-line probe found two overlapping requests decoding at
# 19.8 events/s each against 57.7 alone: the preset captures a decode graph for one request only. The flint preset
# moved to graphs up to its slot count under issue 43; this is the same gate for laguna, plus the two schedule
# switches the experiment names.
#   boots 1 8 8 1 (decode graph batch sizes, both orders): pool, VRAM, capability probes, decode_ab at four depths
#     (one request), concurrent_decode at 1, 2, 4, 8, 16, and the head-of-line probe on the graph-8 boots (the
#     graph-1 probe is job 5950's receipt)
#   graph 8 with the overlap schedule: concurrent_decode and the head-of-line probe
#   graph 8 with --enable-mixed-chunk (decode rows ride in each prefill chunk): the same
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-laguna-concurrency}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
vram(){ for c in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) / 1048576 )) "; done; }
up(){  # <tag> [ENV=VAL ...]: boot laguna, log its pool, flags and VRAM
  local tag=$1 rc; shift
  fleet_up laguna $tag "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 LAGUNA CONCURRENCY STOPPED"; exit 2; }
  [ $rc != 0 ] && return 1
  flog "$tag pool: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | flags [$(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--cuda-graph-max-bs-decode [0-9]+|--disable-overlap-schedule|--enable-mixed-chunk|--max-running-requests [0-9]+' | tr '\n' ' ')] | vram in use MiB: $(vram)"
}
conc(){ (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4,8,16 --label $1 --out $FO/$1-conc.json > $FO/$1-conc.log 2>&1); flog "$1 concurrent rc=$?: $(grep -h 'n=' $FO/$1-conc.log | awk '{printf "%s%s ", $1 $2, $3}')"; }
hol(){
  (cd $R && $PY scripts/bench/hol_probe.py --port 23334 --depth 176000 --interferers short,cold-8192,cold-41000 --runs 3 --label $1 --out $FO/$1-hol.json > $FO/$1-hol.log 2>&1); flog "$1 hol rc=$?"
  while IFS= read -r line; do flog "$1 | $line"; done < <(cut -c1-300 $FO/$1-hol.log 2>/dev/null | tail -n 9)
}
tail_state(){ flog "$1 vram in use after the probes MiB: $(vram)| faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$1.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$1.server.log)"; }
i=0
for g in 1 8 8 1; do
  i=$((i+1)); tag=laguna-g$g-b$i; args=(); [ $g != 1 ] && args=(EXTRA_ARGS="--cuda-graph-max-bs-decode $g")
  up $tag "${args[@]}" || continue
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  conc $tag
  [ $g = 8 ] && hol $tag
  tail_state $tag
done
up laguna-g8-overlap EXTRA_ARGS="--cuda-graph-max-bs-decode 8" ENABLE_OVERLAP_SCHEDULE=1 && { conc laguna-g8-overlap; hol laguna-g8-overlap; tail_state laguna-g8-overlap; }
up laguna-g8-mixed EXTRA_ARGS="--cuda-graph-max-bs-decode 8 --enable-mixed-chunk" && { conc laguna-g8-mixed; hol laguna-g8-mixed; tail_state laguna-g8-mixed; }
fleet_down
echo "ISSUE33 LAGUNA CONCURRENCY DONE"
