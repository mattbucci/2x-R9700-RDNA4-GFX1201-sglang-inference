#!/usr/bin/env bash
# Issue 78, owner approved: move the served Qwen4 FP8 copy to the release's Dec 7 MTP head before the preset gate
# (job 6530). CPU only; refuses while any server answers or a process holds a shard. Log: /data/logs/qwen4/mtp1207/swap.log
mkdir -p /data/logs/qwen4/mtp1207
bash /data/qwen4-work/mtp1207/swap_head.sh > /data/logs/qwen4/mtp1207/swap.log 2>&1; rc=$?
cat /data/logs/qwen4/mtp1207/swap.log; echo "ISSUE78 SWAP rc=$rc"
