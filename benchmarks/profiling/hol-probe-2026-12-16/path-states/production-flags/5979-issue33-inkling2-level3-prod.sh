#!/usr/bin/env bash
# Issue 33 follow-up 6: level-3 checkpoints at the production flags. The production start script launches the
# inkling2 preset, so a level-3 preset default reaches it; the gate so far ran at the preset's 4 slots. Production
# flags as the start script sets them (32 slots, decode graphs to 32, LoopCD, stripped thinking cache, window pool
# ratio 0.25, memory fraction 0.82), boots 2 3 3 2. Each boot: capabilities, concurrent_decode at 1, 8, 16, 32
# (thinking and answer rows, 512 tokens per request), twelve concurrent tool-using sessions that outgrow the token
# pool (checked answers), the cached-state gauges and the cards' free memory after each stage; the first boot of
# each arm adds a branch after 1,536 tokens at 51K (the stripped thinking cache may change what a branch costs).
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-inkling2-level3-prod}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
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
  flog "$1 pools ($2): $(grep -E '^sglang:(mamba_(evictable|available)_tokens|swa_(evictable|available)_tokens|kv_(evictable|available)_tokens)' $FO/$1-metrics-${2// /-}.txt | sed -E 's/\{[^}]*\}//; s/^sglang://' | awk '{printf "%s=%s ", $1, $2}')| free MiB per card: $(bash $R/scripts/check_headroom.sh | awk '{printf "%s ", $2}')"
}
i=0
for l in 2 3 3 2; do
  i=$((i+1)); tag=prod-l$l-b$i
  x="--cuda-graph-max-bs-decode 32 --enable-cache-report --strip-thinking-cache --swa-full-tokens-ratio 0.25"; [ $l = 3 ] && x="$x --hybrid-cache-checkpoints-level 3"
  fleet_up inkling2 $tag INKLING_LOOPCD=1 INKLING_LOOPCD_LAZY=0 _ENV_MAX_RUNNING=32 _ENV_MEM=0.82 EXTRA_ARGS="$x"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 LEVEL3 PROD STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--mem-fraction-static [0-9.]+|--max-running-requests [0-9]+|--strip-thinking-cache|--swa-full-tokens-ratio [0-9.]+' | tr '\n' ' ')| pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log)"
  pools $tag "at boot"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed' $FO/$tag-cap.log | tail -n 1 | cut -c1-80)"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,8,16,32 --tokens 512 --label $tag-think --out $FO/$tag-conc-think.json > $FO/$tag-conc-think.log 2>&1); flog "$tag thinking rows rc=$?: $(grep -h 'n=' $FO/$tag-conc-think.log | awk '{printf "%s%s ", $1 $2, $3}')"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,8,16,32 --tokens 512 --reasoning-effort none --label $tag-answer --out $FO/$tag-conc-answer.json > $FO/$tag-conc-answer.log 2>&1); flog "$tag answer rows rc=$?: $(grep -h 'n=' $FO/$tag-conc-answer.log | awk '{printf "%s%s ", $1 $2, $3}')"
  pools $tag "after concurrency"
  $PY -I $CP/sessions_pressure.py 23334 $FO/$tag-sessions.json --sessions 12 --base-tokens 16000 --turns 12 --max-tokens 1024 --label $tag > $FO/$tag-sessions.log 2>&1; flog "$tag twelve sessions rc=$?: $(grep -a '^SUMMARY' $FO/$tag-sessions.log | cut -c1-640)"
  pools $tag "after twelve sessions"
  if [ $i -le 2 ]; then
    (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms branch:1536,append:1536 --label $tag-48k --out $FO/$tag-48k.json > $FO/$tag-48k.log 2>&1); flog "$tag-48k probe rc=$?"
    while IFS= read -r line; do flog "$tag-48k | $line"; done < <(cut -c1-330 $FO/$tag-48k.log 2>/dev/null | tail -n 2)
    pools $tag "after the 48K turns"
  fi
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), out-of-memory lines $(grep -a -c -i 'out of memory' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE33 LEVEL3 PROD DONE"
