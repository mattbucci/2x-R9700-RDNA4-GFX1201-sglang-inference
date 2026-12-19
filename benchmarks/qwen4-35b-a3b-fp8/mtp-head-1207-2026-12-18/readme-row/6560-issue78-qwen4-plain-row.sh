#!/usr/bin/env bash
# Issue 78 follow-up, the no-draft control for the README sentence "Qwen4's own MTP head, 82.8 against 64.0": plain
# decode (QWEN4_SPEC=0) re-measured today with the settings of job 6540, so the MTP row and its no-draft control
# come from the same tree and day. Not merged into results.json (that file holds the preset as shipped).
#
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue78-qwen4-plain-row}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
# no fleet_pages: qwen4 needs its reserved 2 MiB pages (the preset warns and can decode slow without them, #60)
[ "$(awk "/HugePages_Free/{print \$2}" /proc/meminfo)" -ge 9850 ] || flog "WARNING: fewer than 9850 free huge pages"
TAG="$(cat $R/VERSION 2>/dev/null || echo v1.0.0+patches)"
slug=qwen4-35b-a3b-fp8
fleet_up qwen4 rebench-$slug QWEN4_SPEC=0; rc=$?
[ $rc = 2 ] && { flog "GPU fault on $slug: stopping the job"; echo "ISSUE78 PLAIN ROW STOPPED"; exit 2; }
if [ $rc = 0 ]; then
  L=$FO/rebench-$slug.server.log
  flog "$slug served: $(grep -a -o -m1 "'model_path': '[^']*'" $L) $(grep -a -o -m1 "'speculative_num_steps': [0-9]" $L) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L)"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,65536,221184 --runs 5 --maxtok 80 \
     --label "Qwen4-35B-A3B FP8, no draft" --tag "$TAG" \
     --note "canonical sweep settings, QWEN4_SPEC=0" \
     --out $FO/rebench-$slug.json > $FO/rebench-$slug.log 2>&1); rc=$?
  flog "$slug decode rc=$rc: $(grep -a MEDIAN $FO/rebench-$slug.log | cut -c1-70 | tr '\n' '|')"
  flog "$slug server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L)"
fi
fleet_down
echo "ISSUE78 PLAIN ROW DONE"
