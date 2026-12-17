#!/usr/bin/env bash
# Issue 72: the M4 rig's cycle probe on this rig's FP8 server. Six of their thinking-off omp sessions that ended in a
# tool-call cycle are cut 3 and 12 laps into the cycle; the next turn is sampled 8 times as sent and in three edited
# forms (192 requests a run, at most 1,024 output tokens). The server is the qwen4 preset as shipped (MTP at 2 steps,
# 4 request slots), which is what the thinking-off lane v5-mtp-thinkoff-s4 ran on; requests carry omp's own fields
# (a top-level enable_thinking false, no sampling fields, so generation_config.json decodes them).
# JOB_S points at a stub dir for a CPU dry run.
S=${JOB_S:-/data/qwen4-work/scripts}; PY=${JOB_PY:-$HOME/miniforge3/envs/sglang-triton36-v100/bin/python}
LG=${JOB_LOGS:-/data/logs/qwen4}; O=$LG/cycle-probe-m4; mkdir -p $O
P=${JOB_PROBE:-/data/m4-probe/src-2a60917/evals/swebench}; RUN=$P/runs/qwen4-omp-allenvs-26inst-2026-12-15
probes="$PY -I /data/qwen4-work/scripts/thinkoff_gate.py 23334 $P/omp-request-18.12.2.json $O/gate.json > $O/gate.log 2>&1; echo \"gate rc=\$?: \$(tail -n 1 $O/gate.log | cut -c1-300)\"
name=\$(/usr/bin/python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"served_model\"])' $O/gate.json)
for laps in 3 12; do
  env -u PORT -u UPSTREAM $PY -I $P/probe_cycle_break.py $RUN --base-url http://127.0.0.1:23334 --model \"\$name\" --thinking leave --laps \$laps --samples 8 --out $O/laps\$laps.json > $O/laps\$laps.log 2>&1
  echo \"laps \$laps rc=\$?\"; tail -n 9 $O/laps\$laps.log
done"
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python SKIP_PROBES=1 REQUIRE_FAST=1 FAST_TRIES=3 FAST_MS=33 EXTRA_PROBES="$probes" \
  bash $S/boot_probe.sh cycleprobe-m4
rc=$?; B=$LG/cycleprobe-m4
echo "boot rc=$rc | $(grep -a 'fast check' $B/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | $(grep -a -o -m1 -E 'max_total_num_tokens=[0-9]+' $B/server.log 2>/dev/null)" | tee $O/summary.log
tail -n 30 $B/extra.log 2>/dev/null | cut -c1-300 | tee -a $O/summary.log
echo "server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $B/server.log 2>/dev/null), reasoning tokens lines $(grep -a -c 'reasoning_tokens' $B/server.log 2>/dev/null)" | tee -a $O/summary.log
