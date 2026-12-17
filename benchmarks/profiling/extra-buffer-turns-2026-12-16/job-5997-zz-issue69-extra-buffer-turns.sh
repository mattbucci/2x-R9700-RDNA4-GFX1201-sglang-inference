#!/usr/bin/env bash
# Issue 69. nemotron-omni lost every cache hit on v1.0.0 (no_buffer below checkpoint level 3) and nothing in the
# promotion A/B could see it. This runs the same turn-shape probe on the other recurrent-state presets as shipped:
# qwen38, qwen36-27b, qwen36-moe (extra_buffer) and qwen4 (extra_buffer, level 3). One boot each, six turns per
# shape on a 48K-token first message: append, append after 768 tokens, branch, branch after 768 tokens, repeat.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-extra-buffer-turns}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
pools(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 pools ($2): DRY"; return 0; }
  curl -s -m 30 http://127.0.0.1:23334/metrics > $FO/$1-metrics-${2// /-}.txt
  flog "$1 pools ($2): $(grep -E '^sglang:(mamba_(evictable|available)_tokens|kv_(evictable|available)_tokens)' $FO/$1-metrics-${2// /-}.txt | sed -E 's/\{[^}]*\}//; s/^sglang://' | awk '{printf "%s=%s ", $1, $2}')| vram in use MiB: $(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | awk '$1 > 8e9 {printf "%d ", $1 / 1048576}')"
}
for preset in qwen38 qwen36-27b qwen36-moe qwen4; do
  tag=$preset-turns
  fleet_up $preset $tag EXTRA_ARGS="--enable-cache-report"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 EXTRA BUFFER TURNS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mamba-radix-cache-strategy [a-z_]+|--hybrid-cache-checkpoints-level [0-9]+|--max-running-requests [0-9]+|--max-mamba-cache-size [0-9]+' | tr '\n' ' ')| state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log)"
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms append,append:768,branch,branch:768,repeat --label $tag-48k --out $FO/$tag-48k.json > $FO/$tag-48k.log 2>&1); flog "$tag-48k probe rc=$?"
  while IFS= read -r line; do flog "$tag-48k | $line"; done < <(cut -c1-330 $FO/$tag-48k.log 2>/dev/null | tail -n 5)
  pools $tag "after the 48K turns"
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE69 EXTRA BUFFER TURNS DONE"
