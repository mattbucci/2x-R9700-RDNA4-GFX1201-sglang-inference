#!/usr/bin/env bash
# Issue 33 (R97-O): head-of-line probe. A long-context user (a cached prefix of about 176K tokens) streams a turn;
# a second request arrives mid-stream: a one-line chat request, a cold 8K prompt and a cold 41K prompt (the median
# first turn of a coding agent). scripts/bench/hol_probe.py records the long user's stream gaps alone and during the
# second request's prefill and decode, and the second request's first-token time alone and beside the long user.
# Presets as shipped: laguna (the preset the experiment was written for) and inkling2 (the production model).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-hol-probe}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
for preset in ${JOB_PRESETS:-laguna inkling2}; do
  tag=$preset-hol
  fleet_up $preset $tag; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 HOL PROBE STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--max-running-requests [0-9]+|--chunked-prefill-size [0-9]+|--cuda-graph-max-bs-decode [0-9]+|--speculative-algorithm [A-Za-z0-9_]+|--num-continuous-decode-steps [0-9]+' | tr '\n' ' ')"
  (cd $R && $PY scripts/bench/hol_probe.py --port 23334 --depth ${JOB_DEPTH:-176000} --interferers short,cold-8192,cold-41000 --runs 3 --label $tag --out $FO/$tag.json > $FO/$tag.log 2>&1); flog "$tag probe rc=$?"
  while IFS= read -r line; do flog "$tag | $line"; done < <(cut -c1-300 $FO/$tag.log 2>/dev/null | tail -n 14)
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 HOL PROBE DONE"
