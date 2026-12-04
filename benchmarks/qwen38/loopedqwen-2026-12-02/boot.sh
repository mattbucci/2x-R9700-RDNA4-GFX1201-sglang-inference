#!/bin/bash
# usage: boot.sh <label> [ENV=val ...]   boots qwen38 (no draft) from the loop dev tree on port 23334 and waits for health
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference; cd $R
label=$1; shift
L=/data/logs/loopq/$label-server.log
bash scripts/free_gpu.sh >/dev/null 2>&1; sleep 30
env "$@" PYTHONPATH=/data/sgl-dev-loop/python QWEN38_SPEC=0 CTX=${CTX:-65536} PORT=23334 \
  setsid bash scripts/launch.sh qwen38 > $L 2>&1 < /dev/null &
t=0; ok=0
until [ $ok -ge 3 ]; do
  if curl -s -m 10 -o /dev/null -w '%{http_code}' localhost:23334/health | grep -q 200; then ok=$((ok+1)); else ok=0; fi
  if grep -qE 'GPU Hang|HW Exception|Memory access fault|Received sigquit|Traceback \(most recent call last\)' $L; then echo "$label: BOOT FAILED"; exit 1; fi
  sleep 5; t=$((t+1)); [ $t -gt 240 ] && { echo "$label: BOOT TIMEOUT"; exit 1; }
done
echo "$label up: $(grep -aoE 'Qwen3.8 loop active.{0,160}' $L | head -1)"
