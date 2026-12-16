#!/usr/bin/env bash
# Issue 33 follow-up 2. Job 5975 found no prefix re-read on any preset when turns append, branch or repeat at about
# 50K with short outputs (48 tokens, or a cut after 16 events). The head-of-line probe's inkling2 turns that did
# re-read (6 of 12 at 188K) each followed a turn that had streamed 256 events, about 1,200 tokens, past the model's
# 1,024-token sliding window. This pass varies the output length of the turn before a branch:
#   inkling2 (window 1,024, recurrent state)  branch after 256 and 1,536 tokens, a cut after 320 events, append and
#                                             repeat after 1,536; then level-3 checkpoints with branch after 1,536
#   laguna   (window 512, no recurrent state) branch after 256, 768 and 1,536 tokens, append after 768
#   qwen38   (recurrent state, no window)     branch after 1,536 tokens
# If inkling2 does not re-read at 48K, one arm repeats branch after 1,536 tokens at the 176K depth of the original.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue33-window-slide}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
probe(){  # <tag> <depth> <turns> <arms>
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth $2 --turns $3 --arms $4 --label $1 --out $FO/$1.json > $FO/$1.log 2>&1); flog "$1 probe rc=$?"
  while IFS= read -r line; do flog "$1 | $line"; done < <(cut -c1-330 $FO/$1.log 2>/dev/null | tail -n 6)
}
up(){  # <preset> <tag> [ENV=VAL ...]
  local preset=$1 tag=$2 rc; shift 2
  fleet_up $preset $tag "$@"; rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE33 WINDOW SLIDE STOPPED"; exit 2; }
  [ $rc != 0 ] && return 1
  flog "$tag command line: $(tr '\0' ' ' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -o -E -- '--hybrid-cache-checkpoints-level [0-9]+|--max-mamba-cache-size [0-9]+|--mamba-radix-cache-strategy [a-z_]+|--swa-full-tokens-ratio [0-9.]+|--enable-cache-report|--speculative-algorithm [A-Za-z0-9_]+' | tr '\n' ' ')"
}
state(){
  grep -a 'Prefill batch' $FO/$1.server.log | grep -a -v ' TP1 ' | grep -a -o -E '^\[[0-9: -]+|#new-token: [0-9]+, #cached-token: [0-9]+' | paste - - > $FO/$1.prefill.txt
  flog "$1 server log: prefill batches $(wc -l < $FO/$1.prefill.txt), faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$1.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$1.server.log)"
}
rereads(){ /usr/bin/python3 -I -c "import json,sys; print(sum(v['rereads'] for v in json.load(open(sys.argv[1]))['arms'].values()))" $FO/$1.json 2>/dev/null || echo 0; }
if up inkling2 inkling2-shipped EXTRA_ARGS="--enable-cache-report"; then
  probe inkling2-shipped 48000 6 branch:256,branch:1536,branch-abort:320,append:1536,repeat:1536
  n=$(rereads inkling2-shipped); flog "inkling2-shipped re-reads at 48K: $n"
  [ "$n" = 0 ] && probe inkling2-shipped-176k 176000 4 branch:1536
  state inkling2-shipped
fi
up inkling2 inkling2-level3 EXTRA_ARGS="--enable-cache-report --hybrid-cache-checkpoints-level 3" && { probe inkling2-level3 48000 6 branch:1536; state inkling2-level3; }
up laguna laguna-shipped EXTRA_ARGS="--enable-cache-report" && { probe laguna-shipped 48000 6 branch:256,branch:768,branch:1536,append:768; state laguna-shipped; }
up qwen38 qwen38-shipped EXTRA_ARGS="--enable-cache-report" && { probe qwen38-shipped 48000 6 branch:1536; state qwen38-shipped; }
fleet_down
echo "ISSUE33 WINDOW SLIDE DONE"
