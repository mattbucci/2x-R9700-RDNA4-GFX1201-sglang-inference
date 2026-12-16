#!/usr/bin/env bash
# Issue 33 follow-up 3. Job 5976 (window slide): on inkling2 a cache-hit turn that generates a long answer costs the
# next turn that branches before it the whole prefix (3 of 6 turns at 51K after 1,536 tokens, 19.4 s against
# 0.24 s; 6 of 12 at 188K in the head-of-line probe). --hybrid-cache-checkpoints-level 3 removed it on one arm. On
# a sliding-window model level 3 changes one thing: the cap of one cached recurrent state per conversation path is
# lifted. This job:
#   1. the cap as a lever: --mamba-max-states-per-path 2 and 8 with branch after 256 and 1,536 tokens
#   2. the gate for level 3 on the preset, boots in both orders (2 3 3 2): pool, VRAM, capabilities, decode_ab at
#      four depths and over 1,536-token outputs, concurrent_decode at 1 2 4, six concurrent tool-using sessions with
#      checked answers (sessions_pressure.py), and the cached state slots from /v1/loads after each stage; the first
#      boot of each arm adds the branch arms at 48K and a branch after 1,536 tokens at 176K
#   3. qwen4 as shipped (the other thinking preset with recurrent state): branch after 1,536 tokens
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-inkling2-path-states}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
CP=${JOB_CP:-/data/qwen4-work/cache}
trap fleet_free EXIT
fleet_pages
vram(){ for c in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) / 1048576 )) "; done; }
probe(){  # <tag> <depth> <turns> <arms>
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth $2 --turns $3 --arms $4 --label $1 --out $FO/$1.json > $FO/$1.log 2>&1); flog "$1 probe rc=$?"
  while IFS= read -r line; do flog "$1 | $line"; done < <(cut -c1-330 $FO/$1.log 2>/dev/null | tail -n 6)
}
up(){  # <tag> [ENV=VAL ...]
  local tag=$1 rc; shift
  fleet_up inkling2 $tag "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 PATH STATES STOPPED"; exit 2; }
  [ $rc != 0 ] && return 1
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--mamba-max-states-per-path [0-9-]+|--max-mamba-cache-size [0-9]+|--max-running-requests [0-9]+|--enable-cache-report|--speculative-algorithm [A-Za-z0-9_]+' | tr '\n' ' ')| pool $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | state cache $(grep -a -m1 -oE 'max_mamba_cache_size: [0-9]+' $FO/$tag.server.log) | vram in use MiB: $(vram)"
}
state(){
  grep -a 'Prefill batch' $FO/$1.server.log | grep -a -v ' TP1 ' | grep -a -o -E '^\[[0-9: -]+|#new-token: [0-9]+, #cached-token: [0-9]+' | paste - - > $FO/$1.prefill.txt
  flog "$1 server log: prefill batches $(wc -l < $FO/$1.prefill.txt), faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$1.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$1.server.log)"
}
# Cached recurrent states and window tokens as the scheduler counts them (the log's "mamba num" leaves the cache out).
loads(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 pools ($2): DRY"; return 0; }
  curl -s -m 30 'http://127.0.0.1:23334/v1/loads?include=all' > $FO/$1-loads-${2// /-}.json
  flog "$1 pools ($2): $(/usr/bin/python3 -I -c '
import json, sys
def walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{pre}{k}.")
    elif isinstance(o, list):
        for i, v in enumerate(o[:1]):
            yield from walk(v, pre)
    elif any(s in pre for s in ("mamba", "swa_", "kv_evictable", "kv_used", "window_evictable")):
        yield f"{pre[:-1].split(chr(46), 1)[-1]}={o}"
try:
    print(" ".join(walk(json.load(open(sys.argv[1]))))[:420] or "no pool fields")
except Exception as e:
    print(f"unreadable: {type(e).__name__}")' $FO/$1-loads-${2// /-}.json)"
}

# 1. The per-path cap as a lever.
for c in 2 8; do
  tag=inkling2-cap$c
  up $tag EXTRA_ARGS="--enable-cache-report --mamba-max-states-per-path $c" || continue
  probe $tag 48000 6 branch:256,branch:1536
  loads $tag "after the branch arms"; state $tag
done

# 2. Level 3 against the preset, both orders.
i=0
for l in 2 3 3 2; do
  i=$((i+1)); tag=inkling2-l$l-b$i; x="--enable-cache-report"; [ $l = 3 ] && x="$x --hybrid-cache-checkpoints-level 3"
  up $tag EXTRA_ARGS="$x" || continue
  loads $tag "at boot"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,197000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 8192,58000 --runs 2 --maxtok 1536 --think-off --ignore-eos --label $tag-long --out $FO/$tag-decode-long.json > $FO/$tag-decode-long.log 2>&1); flog "$tag decode over 1,536 tokens rc=$?: $(grep -a MEDIAN $FO/$tag-decode-long.log | cut -c1-70 | tr '\n' '|')"
  loads $tag "after decode"
  (cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4 --label $tag --out $FO/$tag-conc.json > $FO/$tag-conc.log 2>&1); flog "$tag concurrent rc=$?: $(grep -h 'n=' $FO/$tag-conc.log | awk '{printf "%s%s ", $1 $2, $3}')"
  flog "$tag vram in use after decode and concurrency MiB: $(vram)"
  $PY -I $CP/sessions_pressure.py 23334 $FO/$tag-sessions.json --sessions 6 --base-tokens 40000 --turns 14 --max-tokens 1024 --label $tag > $FO/$tag-sessions.log 2>&1; flog "$tag six sessions rc=$?: $(grep -a '^SUMMARY' $FO/$tag-sessions.log | cut -c1-640)"
  loads $tag "after six sessions"
  if [ $i -le 2 ]; then
    probe $tag-48k 48000 6 branch:1536,branch-abort:320,append:1536
    loads $tag "after the 48K branch arms"
    probe $tag-176k 176000 4 branch:1536
    loads $tag "after the 176K branch arm"
  fi
  flog "$tag vram in use at the end MiB: $(vram)"; state $tag
done
fleet_down

# 3. Qwen4 boots through its own helper (huge pages for the n-gram table, readiness, teardown).
S4=${JOB_S:-/data/qwen4-work/scripts}
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python SKIP_PROBES=1 BOOT_EXTRA_ARGS="--enable-cache-report" \
  EXTRA_PROBES="cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms branch:1536,branch-abort:320 --label qwen4-shipped --out $FO/qwen4-shipped.json > $FO/qwen4-shipped.log 2>&1; echo \"probe rc=\$?\"; cut -c1-330 $FO/qwen4-shipped.log | tail -n 6" \
  bash $S4/boot_probe.sh path-states-qwen4
flog "qwen4-shipped boot helper rc=$?"
while IFS= read -r line; do flog "qwen4-shipped | $line"; done < <(cut -c1-330 $FO/qwen4-shipped.log 2>/dev/null | tail -n 6)
grep -a -E 'BOOT FAIL|UP:|extra rc' ${JOB_LOGS:-/data/logs/qwen4}/path-states-qwen4/driver.log 2>/dev/null | tail -n 3 | cut -c1-220
echo "ISSUE33 PATH STATES DONE"
