#!/usr/bin/env bash
# Issue 69 (session cache on the recurrent-state presets). nemotron-omni serves on the no_buffer state cache by
# choice (the extra_buffer arm read the worst restored-state class in the fleet in November). Job 5977 saw the cost
# on the current tree: the same 198,311-token prompt was read in full twice (32.3 s each, 0 cached tokens). This
# pass runs the turn-shape probe on the preset as shipped and with MAMBA_CACHE_STRATEGY=extra_buffer: turns that
# append, branch or repeat, short (48 tokens) and after 768 generated tokens, and an appended turn after a cut-off.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-nemotron-turns}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
for s in no_buffer extra_buffer; do
  tag=nemotron-omni-$s
  fleet_up nemotron-omni $tag MAMBA_CACHE_STRATEGY=$s EXTRA_ARGS="--enable-cache-report"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 NEMOTRON TURNS STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mamba-radix-cache-strategy [a-z_]+|--disable-overlap-schedule|--enable-cache-report|--max-running-requests [0-9]+' | tr '\n' ' ')| pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log)"
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms append,append:768,append-abort,branch,branch:768,repeat --label $tag --out $FO/$tag.json > $FO/$tag.log 2>&1); flog "$tag probe rc=$?"
  while IFS= read -r line; do flog "$tag | $line"; done < <(cut -c1-330 $FO/$tag.log 2>/dev/null | tail -n 6)
  grep -a 'Prefill batch' $FO/$tag.server.log | grep -a -v ' TP1 ' | grep -a -o -E '^\[[0-9: -]+|#new-token: [0-9]+, #cached-token: [0-9]+' | paste - - > $FO/$tag.prefill.txt
  flog "$tag server log: prefill batches $(wc -l < $FO/$tag.prefill.txt), faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE69 NEMOTRON TURNS DONE"
