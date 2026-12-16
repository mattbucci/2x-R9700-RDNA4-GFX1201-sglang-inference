#!/usr/bin/env bash
# Issue 33 follow-up 8. The Laguna overlap gate read +3 to +5 % at one request, but with the overlap schedule on a
# repeated greedy request (prefix cached) wrote a different text from the cold request at all four depths on both
# boots, while the preset (overlap off) wrote the same text on every run. This reads what diverges: the cache-hit
# consistency probe (fresh against hit, with the fresh-against-fresh floor and first-token logprob deltas) on the
# preset and with the overlap schedule on.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-laguna-overlap-consistency}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
for arm in off on; do
  tag=laguna-cons-$arm; e=""; [ $arm = on ] && e="ENABLE_OVERLAP_SCHEDULE=1"
  fleet_up laguna $tag $e; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 LAGUNA CONSISTENCY STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag flags [$(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--disable-overlap-schedule|--max-running-requests [0-9]+|--cuda-graph-max-bs-decode [0-9]+' | tr '\n' ' ')]"
  (cd $R && $PY scripts/eval/cache_hit_consistency.py --port 23334 --tag $tag --tokens 8192,58000 --cells 3 --out $FO/$tag-consistency.json > $FO/$tag-consistency.log 2>&1); flog "$tag consistency rc=$? (rc 1 = some pair differs; read against the other arm)"
  while IFS= read -r line; do flog "$tag | $line"; done < <(grep -a -v '^\s*$' $FO/$tag-consistency.log 2>/dev/null | cut -c1-330 | tail -n 9)
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192 --runs 4 --maxtok 128 --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag repeat runs rc=$?: $(grep -a 'MEDIAN' $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  flog "$tag server log: cache-hit prefills $(grep -a 'Prefill batch' $FO/$tag.server.log | grep -a -c -v '#cached-token: 0,'), faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 LAGUNA CONSISTENCY DONE"
