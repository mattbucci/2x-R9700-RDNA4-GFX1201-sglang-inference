#!/bin/bash
# usage: boot_q36.sh <tag> [K]   one card, port 23334, Qwen3.6-35B-A3B-FP8 (37 GB)
TAG=$1; K=${2:-}
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference
EA="--context-length 32768 --disable-radix-cache --max-running-requests 4 --cuda-graph-max-bs-decode 4"
[ -n "$K" ] && EA="$EA --enable-paged-experts --paged-experts-num-resident $K"
cd /data/paged-work
GPU_IDS=${GPU:-0} TP=1 MODEL=/home/letsrtfm/AI/models/Qwen3.6-35B-A3B-FP8 EXTRA_ARGS="$EA" setsid bash $R/scripts/launch.sh qwen36-moe > /data/logs/paged/q36-$TAG.log 2>&1 < /dev/null &
echo $! > /data/logs/paged/q36-$TAG.pid
