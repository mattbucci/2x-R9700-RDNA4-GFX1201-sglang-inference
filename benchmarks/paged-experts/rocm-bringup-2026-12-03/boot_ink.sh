#!/bin/bash
# usage: boot_ink.sh <tag> [K]   (K empty = unpaged control). One card, port 23334.
TAG=$1; K=${2:-}
R=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference
EA="--context-length 32768 --disable-radix-cache"
[ -n "$K" ] && EA="$EA --enable-paged-experts --paged-experts-num-resident $K --disable-shared-experts-fusion"
cd /data/paged-work
GPU_IDS=0 TP=1 INKLING_SPEC=0 EXTRA_ARGS="$EA" setsid bash $R/scripts/launch.sh inkling2 > /data/logs/paged/ink-$TAG.log 2>&1 < /dev/null &
echo $! > /data/logs/paged/ink-$TAG.pid
