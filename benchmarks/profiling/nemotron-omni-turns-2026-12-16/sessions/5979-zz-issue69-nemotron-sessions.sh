#!/usr/bin/env bash
# Issue 69. The single-session gate read no_buffer at checkpoint level 3 clean on nemotron-omni (0 of 60 re-reads
# against 60 of 60, consistency equal to the control cell by cell, decode equal). Level 3 publishes a state per
# prefill chunk and the state cache has 190 slots (176 in use after five 43K sessions), so this pass loads it:
# six concurrent tool-using sessions with checked answers, twice per boot (the second run takes the state cache
# past its slots), boots in the order level 2, 3, 3, 2, with the cached-state gauges after each run.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-nemotron-sessions}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
CP=${JOB_CP:-/data/qwen4-work/cache}
trap fleet_free EXIT
fleet_pages
pools(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 pools ($2): DRY"; return 0; }
  curl -s -m 30 http://127.0.0.1:23334/metrics > $FO/$1-metrics-${2// /-}.txt
  flog "$1 pools ($2): $(grep -E '^sglang:(mamba_(evictable|available)_tokens|kv_(evictable|available)_tokens)' $FO/$1-metrics-${2// /-}.txt | sed -E 's/\{[^}]*\}//; s/^sglang://' | awk '{printf "%s=%s ", $1, $2}')| vram in use MiB: $(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | awk '$1 > 8e9 {printf "%d ", $1 / 1048576}')"
}
i=0
for l in 2 3 3 2; do
  i=$((i+1)); tag=nemotron-l$l-b$i
  fleet_up nemotron-omni $tag MAMBA_CACHE_STRATEGY=no_buffer EXTRA_ARGS="--enable-cache-report --hybrid-cache-checkpoints-level $l"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 NEMOTRON SESSIONS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mamba-radix-cache-strategy [a-z_]+|--hybrid-cache-checkpoints-level [0-9]+|--max-running-requests [0-9]+' | tr '\n' ' ')| state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log)"
  for seed in 1 2; do
    $PY -I $CP/sessions_pressure.py 23334 $FO/$tag-sessions-$seed.json --sessions 6 --base-tokens 40000 --turns 14 --max-tokens 1024 --seed $seed --label $tag-seed$seed > $FO/$tag-sessions-$seed.log 2>&1; flog "$tag six sessions seed $seed rc=$?: $(grep -a '^SUMMARY' $FO/$tag-sessions-$seed.log | cut -c1-640)"
    pools $tag "after six sessions seed $seed"
  done
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log), state allocation warnings $(grep -a -c -i -E 'no available mamba|mamba.*(exhaust|out of)' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE69 NEMOTRON SESSIONS DONE"
