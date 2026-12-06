#!/usr/bin/env bash
# Per-graph slow state (each captured decode graph steps ~20 ms slower at random, flips between passes): does the HIP
# runtime's queue / graph dispatch configuration decide it? Arms on the dense graph list, three passes each.
S=/data/qwen4-work/scripts; R=/data/r9700-rebase-v100; PY=/home/letsrtfm/miniforge3/envs/sglang-triton36-v100/bin/python
O=/data/logs/qwen4/hwq-ab; mkdir -p $O; LV=1,2,4,8,10,12,14,16,18,20,24
arm(){ name=$1; shift
  SKIP_PROBES=1 BOOT_EXTRA_ARGS="--cuda-graph-bs-decode 1 2 4 8 10 12 14 16 18 20 24" EXTRA_PROBES="cd $R && for i in 1 2 3; do $PY scripts/bench/concurrent_decode.py 23334 $LV --reasoning-effort none --label $name-\$i --out $O/$name-\$i.json > $O/$name-\$i.log 2>&1; done; sudo -n cat /sys/kernel/debug/kfd/mqds 2>/dev/null | grep -c 'Queue id' > $O/$name-queues.txt" \
    bash $S/boot_probe.sh hwq-$name _ENV_MAX_RUNNING=32 "$@"
  for i in 1 2 3; do echo "$name-$i: $(grep -h 'n=' $O/$name-$i.log | awk '{printf "%s%s ", $1 $2, $3}')"; done | tee -a $O/summary.log
  echo "$name kfd queue lines: $(cat $O/$name-queues.txt 2>/dev/null)" | tee -a $O/summary.log
}
arm base1
arm hwq1 GPU_MAX_HW_QUEUES=1
arm pktcap0 DEBUG_CLR_GRAPH_PACKET_CAPTURE=0
arm hwq4 GPU_MAX_HW_QUEUES=4
arm base2
arm hwq1b GPU_MAX_HW_QUEUES=1
