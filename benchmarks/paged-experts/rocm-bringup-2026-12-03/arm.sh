#!/bin/bash
# usage: arm.sh <tag> <K or ""> [tp2]   stop any server, boot, wait, probe twice
TAG=$1; K=$2; MODE=$3
for f in /data/logs/paged/*.pid; do p=$(cat $f); s=$(ps -o sid= -p $p 2>/dev/null | tr -d ' '); [ -n "$s" ] && kill -- -$s 2>/dev/null; done
until ! pgrep -f "[s]glang.launch_server" >/dev/null; do sleep 2; done
sleep 30
if [ "$MODE" = tp2 ]; then
  R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference
  cd /data/paged-work; TP=2 MODEL=/home/letsrtfm/AI/models/Qwen3.6-35B-A3B-FP8 EXTRA_ARGS="--context-length 32768 --disable-radix-cache --max-running-requests 4 --cuda-graph-max-bs-decode 4" setsid bash $R/scripts/launch.sh qwen36-moe > /data/logs/paged/q36-$TAG.log 2>&1 < /dev/null &
  echo $! > /data/logs/paged/q36-$TAG.pid
else
  bash /data/paged-work/boot_q36.sh $TAG $K
fi
L=/data/logs/paged/q36-$TAG.log
until grep -qE "fired up|Traceback" $L; do sleep 5; done
grep -oE "Paged experts active.{0,60}|Load weight end.{0,140}" $L
n=0; while [ $n -lt 3 ]; do [ "$(curl -s -m 25 -o /dev/null -w '%{http_code}' localhost:23334/health)" = 200 ] && n=$((n+1)) || n=0; sleep 2; done
/usr/bin/python3 -I /data/paged-work/probe.py 23334 /data/logs/paged/probe-q36-$TAG.json
/usr/bin/python3 -I /data/paged-work/probe.py 23334 /data/logs/paged/probe-q36-$TAG-b.json
echo ARM_DONE
