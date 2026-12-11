#!/usr/bin/env bash
# usage: lane_ab_report.sh <arm>...   (arms of the session-cache lane A/B: l2, d, c3; the first one is the base)
# Prints, per arm: the server log's cold starts and whole-prompt re-reads, cold turns by idle gap, per-turn cache
# use and decode speed, and the paired SWE-bench result against the first arm. CPU only; reads logs and run dirs.
set -u
RUNS=evals/swebench/runs
STORE=~/.omp-lane/agent/sessions; LG=/data/logs/qwen4; OUT=$LG/cache-lane-ab; mkdir -p $OUT
logs=(); cells=(); names=()
for a in "$@"; do logs+=("$a=$LG/swe-cab-$a-boot/server.log"); cells+=("cab-$a=$RUNS/qwen4-omp-cab-$a"); names+=("cab-$a"); done
cd /data/qwen4-work || exit 1
echo "== boots"; for a in "$@"; do echo "$a: $(tail -n 1 $LG/swe-cab-$a-boot/pool-gate.log | cut -c1-140) | $(grep -a -o -E "'hybrid_cache_checkpoints_level': [0-9]|'radix_eviction_policy': '[a-z_]+'|'speculative_num_steps': [0-9]|'max_mamba_cache_size': [0-9]+" $LG/swe-cab-$a-boot/server.log | sort -u | tr '\n' ' ') | freeze failed $(grep -a -c 'post-warmup freeze_gc failed' $LG/swe-cab-$a-boot/server.log)"; done
echo "== server log: cold starts and re-reads"; python3 -I cache/cold_split.py "${logs[@]}" | tee $OUT/cold-split.txt
echo "== cold turns by idle gap"; python3 -I cache/reread_gaps.py $STORE $OUT/reread-gaps.json "${cells[@]}"
echo "== paired"; bash loopcd/pair_report.sh cab "${names[@]}"
