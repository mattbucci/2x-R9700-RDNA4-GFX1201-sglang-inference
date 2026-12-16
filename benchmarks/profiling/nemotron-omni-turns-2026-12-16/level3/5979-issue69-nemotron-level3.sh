#!/usr/bin/env bash
# Issue 69. nemotron-omni as shipped (no_buffer state cache, SGLang's checkpoint level 2) re-reads its whole prompt
# on every turn on v1.0.0: 0 cached tokens on 36 of 36 turns, 4.1 s at 43K, 32.3 s at 198K. Below level 3 a running
# request publishes a state only at its branching point, and no_buffer donates one state at the end of prompt plus
# output, which no later turn can name. Level 3 publishes every prefill chunk. Arms:
#   A  no_buffer, level 2 (as shipped, the control)
#   B  no_buffer, level 3
#   C  extra_buffer (64-token state grid; pinned off in November for its restored-state consistency)
# Boots A B C B A. Every boot: decode_ab at four depths and the turn-shape probe at 48K. First boot of each arm:
# capabilities and the cache-hit consistency probe (hit against fresh with the fresh-against-fresh floor). B and C
# also run appended and branching turns at 176K. Cached-state gauges after the probes.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue69-nemotron-level3}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
pools(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 pools ($2): DRY"; return 0; }
  curl -s -m 30 http://127.0.0.1:23334/metrics > $FO/$1-metrics-${2// /-}.txt
  flog "$1 pools ($2): $(grep -E '^sglang:(mamba_(evictable|available)_tokens|kv_(evictable|available)_tokens)' $FO/$1-metrics-${2// /-}.txt | sed -E 's/\{[^}]*\}//; s/^sglang://' | awk '{printf "%s=%s ", $1, $2}')| vram in use MiB: $(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | awk '$1 > 8e9 {printf "%d ", $1 / 1048576}')"
}
seen=""
i=0
for arm in A B C B A; do
  i=$((i+1)); tag=nemotron-$arm-b$i
  case $arm in
    A) s=no_buffer; x="--enable-cache-report" ;;
    B) s=no_buffer; x="--enable-cache-report --hybrid-cache-checkpoints-level 3" ;;
    C) s=extra_buffer; x="--enable-cache-report" ;;
  esac
  fleet_up nemotron-omni $tag MAMBA_CACHE_STRATEGY=$s EXTRA_ARGS="$x"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE69 NEMOTRON LEVEL3 STOPPED"; exit 2; }
  [ $rc != 0 ] && continue
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--mamba-radix-cache-strategy [a-z_]+|--hybrid-cache-checkpoints-level [0-9]+|--disable-overlap-schedule|--max-running-requests [0-9]+|--enable-metrics' | tr '\n' ' ')| pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log)"
  first=1; case " $seen " in *" $arm "*) first=0 ;; esac; seen="$seen $arm"
  if [ $first = 1 ]; then
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'FAIL|passed' $FO/$tag-cap.log | cut -c1-110 | tr '\n' '|')"
  fi
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a 'MEDIAN' $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  [ "$DRY" = 1 ] || flog "$tag text hash by run: $(/usr/bin/python3 -I -c 'import json,sys; print(" | ".join(str(p["input_len"]) + ": " + " ".join(x[:6] for x in p["runs_text_sha"]) for p in json.load(open(sys.argv[1]))["points"]))' $FO/$tag-decode.json 2>&1 | cut -c1-240)"
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms append,append:768,branch,branch:768,repeat --label $tag-48k --out $FO/$tag-48k.json > $FO/$tag-48k.log 2>&1); flog "$tag-48k probe rc=$?"
  while IFS= read -r line; do flog "$tag-48k | $line"; done < <(cut -c1-330 $FO/$tag-48k.log 2>/dev/null | tail -n 5)
  pools $tag "after the 48K turns"
  if [ $first = 1 ]; then
    (cd $R && $PY scripts/eval/cache_hit_consistency.py --port 23334 --tag $tag --tokens 8192,58000 --cells 3 --out $FO/$tag-consistency.json > $FO/$tag-consistency.log 2>&1); flog "$tag consistency rc=$? (rc 1 = some pair differs; read against the control arm)"
    while IFS= read -r line; do flog "$tag | $line"; done < <(grep -a -v '^\s*$' $FO/$tag-consistency.log 2>/dev/null | cut -c1-330 | tail -n 7)
    if [ $arm != A ]; then
      (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 176000 --turns 4 --arms append:768,branch:768 --label $tag-176k --out $FO/$tag-176k.json > $FO/$tag-176k.log 2>&1); flog "$tag-176k probe rc=$?"
      while IFS= read -r line; do flog "$tag-176k | $line"; done < <(cut -c1-330 $FO/$tag-176k.log 2>/dev/null | tail -n 2)
    fi
    pools $tag "at the end"
  fi
  flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
done
fleet_down
echo "ISSUE69 NEMOTRON LEVEL3 DONE"
