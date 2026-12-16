#!/usr/bin/env bash
# Issue 33 follow-up 4: what level 3 costs in cached recurrent states. The gate job (path states) asked /v1/loads,
# which does not report the state cache; the gauges are on /metrics (sglang:mamba_evictable_tokens counts cached
# states, sglang:mamba_available_tokens free slots of the 257). One boot at level 2 and one at level 3, the same
# stages on each, the gauges read after every stage (a one-token request first, so the gauges are fresh):
#   a 188K session with two appended 1,536-token turns; a 51K session with six appended 1,536-token turns;
#   six concurrent tool-using sessions (344K tokens at the end); the same six again with another seed, which
#   takes the cache past the 517K token pool so that eviction runs on both arms.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-inkling2-state-slots}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
CP=${JOB_CP:-/data/qwen4-work/cache}
trap fleet_free EXIT
fleet_pages
pools(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 pools ($2): DRY"; return 0; }
  /usr/bin/python3 -I - > /dev/null 2>&1 <<'PY'
import json, urllib.request
b = "http://127.0.0.1:23334"
m = json.load(urllib.request.urlopen(b + "/v1/models", timeout=30))["data"][0]["id"]
r = urllib.request.Request(b + "/v1/chat/completions", json.dumps({"model": m, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1}).encode(), {"Content-Type": "application/json"})
urllib.request.urlopen(r, timeout=120).read()
PY
  curl -s -m 30 http://127.0.0.1:23334/metrics > $FO/$1-metrics-${2// /-}.txt
  flog "$1 pools ($2): $(grep -E '^sglang:(mamba_(evictable|available|used)_tokens|swa_(evictable|available)_tokens|kv_(evictable|available)_tokens)' $FO/$1-metrics-${2// /-}.txt | sed -E 's/\{[^}]*\}//; s/^sglang://' | awk '{printf "%s=%s ", $1, $2}')"
}
probe(){  # <tag> <depth> <turns> <arms>
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth $2 --turns $3 --arms $4 --label $1 --out $FO/$1.json > $FO/$1.log 2>&1); flog "$1 probe rc=$?"
  while IFS= read -r line; do flog "$1 | $line"; done < <(cut -c1-330 $FO/$1.log 2>/dev/null | tail -n 3)
}
for l in 2 3; do
  tag=inkling2-l$l; x="--enable-cache-report"; [ $l = 3 ] && x="$x --hybrid-cache-checkpoints-level 3"
  fleet_up inkling2 $tag EXTRA_ARGS="$x"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 STATE SLOTS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--enable-metrics|--max-running-requests [0-9]+|--enable-cache-report' | tr '\n' ' ')| pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log)"
  pools $tag "at boot"
  probe $tag-176k 176000 2 append:1536; pools $tag "after a 188K session with two long turns"
  probe $tag-48k 48000 6 append:1536; pools $tag "after a 51K session with six long turns"
  for seed in 1 2; do
    $PY -I $CP/sessions_pressure.py 23334 $FO/$tag-sessions-$seed.json --sessions 6 --base-tokens 40000 --turns 14 --max-tokens 1024 --seed $seed --label $tag-seed$seed > $FO/$tag-sessions-$seed.log 2>&1; flog "$tag six sessions seed $seed rc=$?: $(grep -a '^SUMMARY' $FO/$tag-sessions-$seed.log | cut -c1-640)"
    pools $tag "after six sessions seed $seed"
  done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 STATE SLOTS DONE"
