#!/usr/bin/env bash
# Issue 43: should the flint preset capture decode graphs up to its 8 slots by default? The fan-out eval reads 1 of
# 24 modules as shipped (graph for one request only) and 11 of 24 with --cuda-graph-max-bs-decode 8. This is the
# single-user and memory side: boots in both orders (1 8 8 1), each with the pool size and VRAM in use at boot, the
# capability probes, decode_ab at four depths (ignore_eos, 3 runs) and one concurrent_decode pass at 1, 2, 4, 8.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue43-flint-graphs}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
i=0
for g in 1 8 8 1; do
  i=$((i+1)); tag=flint-g$g-b$i; args=(); [ $g != 1 ] && args=(EXTRA_ARGS="--cuda-graph-max-bs-decode $g")
  fleet_up flint $tag "${args[@]}"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE43 FLINT GRAPHS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag pool: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | graph flag [$(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -- '--cuda-graph-max-bs-decode [0-9]*')] | vram in use MiB: $(for c in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) / 1048576 )) "; done)"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4,8 --label $tag --out $FO/$tag-conc.json > $FO/$tag-conc.log 2>&1); flog "$tag concurrent: $(grep -h 'n=' $FO/$tag-conc.log | awk '{printf "%s%s ", $1 $2, $3}')"
  flog "$tag vram in use after the probes MiB: $(for c in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) / 1048576 )) "; done)| faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE43 FLINT GRAPHS DONE"
