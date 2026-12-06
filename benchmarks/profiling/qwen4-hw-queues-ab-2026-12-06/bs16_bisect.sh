#!/usr/bin/env bash
# The 16-row decode graph steps at ~57 ms (12 rows 31, 24 rows 41). Arms: a denser graph list (is it 16 or a band?),
# then one decode route switched off per boot. Each arm: concurrent_decode at the listed levels, two passes.
S=/data/qwen4-work/scripts; R=/data/r9700-rebase-v100; PY=/home/letsrtfm/miniforge3/envs/sglang-triton36-v100/bin/python
O=/data/logs/qwen4/bs16-bisect; mkdir -p $O
arm(){ name=$1; levels=$2; extra=$3; shift 3
  SKIP_PROBES=1 BOOT_EXTRA_ARGS="$extra" EXTRA_PROBES="cd $R && for i in 1 2; do $PY scripts/bench/concurrent_decode.py 23334 $levels --reasoning-effort none --label $name-\$i --out $O/$name-\$i.json > $O/$name-\$i.log 2>&1; done" \
    bash $S/boot_probe.sh bs16-$name _ENV_MAX_RUNNING=32 "$@"
  echo "$name: $(grep -h 'n=' $O/$name-1.log $O/$name-2.log | awk '{printf "%s%s ", $1 $2, $3}')" | tee -a $O/summary.log
}
arm dense 10,12,14,16,18,20,24 "--cuda-graph-bs-decode 1 2 4 8 10 12 14 16 18 20 24"
arm hcmix0 12,16,24 "" SGLANG_RDNA4_HC_MIX=0
arm moe0 12,16,24 "" SGLANG_RDNA4_FP8_MOE_DECODE=0
arm gemv0 12,16,24 "" SGLANG_RDNA4_BF16_GEMV=0
arm splitk0 12,16,24 "" SGLANG_QSA_SPLITK_DECODE=0
arm attnsum0 12,16,24 "" SGLANG_HIP_BF16_ATTN_SUM=0
arm customar 12,16,24 "" ENABLE_CUSTOM_ALL_REDUCE=1
