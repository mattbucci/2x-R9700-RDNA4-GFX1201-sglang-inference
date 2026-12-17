#!/usr/bin/env bash
# Issue 62, last item: the one-stage custom all-reduce on the qwen4 preset at 4 hardware queues (the preset value).
# It was rejected at 8 queues because 5 of 11 boots decoded at ~37 ms a step. Eight boots of the preset as shipped
# (MTP at 2 steps), custom all-reduce (c) against RCCL (r) in both orders; every boot records the fast-check step,
# decode_ab at three depths and two concurrency passes. JOB_S points at a stub dir for a CPU dry run.
S=${JOB_S:-/data/qwen4-work/scripts}; R=/data/r9700-rebase-v100; PY=${JOB_PY:-$HOME/miniforge3/envs/sglang-triton36-v100/bin/python}
LG=${JOB_LOGS:-/data/logs/qwen4}; O=$LG/custom-ar-q4; mkdir -p $O
arm(){ local name=$1; shift
  BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python SKIP_PROBES=1 REQUIRE_FAST=1 FAST_TRIES=1 FAST_MS=33 \
    EXTRA_PROBES="cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $name --out $O/$name-decode.json > $O/$name-decode.log 2>&1; for i in 1 2; do $PY scripts/bench/concurrent_decode.py 23334 1,2,4,8 --reasoning-effort none --label $name-\$i --out $O/$name-conc\$i.json > $O/$name-conc\$i.log 2>&1; done" \
    bash $S/boot_probe.sh customar-$name "$@"
  local rc=$? B=$LG/customar-$name
  echo "$name boot rc=$rc [$*] $(grep -a -o -m1 -E "'disable_custom_all_reduce': [A-Za-z]+" $B/server.log 2>/dev/null) | $(grep -a 'fast check' $B/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | decode $(grep -a MEDIAN $O/$name-decode.log 2>/dev/null | awk '{printf "%s ", $3}') | conc $(for i in 1 2; do grep -h 'n=' $O/$name-conc$i.log 2>/dev/null | awk '{printf "%s%s ", $1 $2, $3}'; echo -n '/ '; done) | faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $B/server.log 2>/dev/null)" | tee -a $O/summary.log
}
arm c1 ENABLE_CUSTOM_ALL_REDUCE=1
arm r2
arm r3
arm c4 ENABLE_CUSTOM_ALL_REDUCE=1
arm c5 ENABLE_CUSTOM_ALL_REDUCE=1
arm r6
arm r7
arm c8 ENABLE_CUSTOM_ALL_REDUCE=1
