#!/usr/bin/env bash
# Qwen4 settings tuning, step 2: replay the turns where thinking stalled in the hard-set baseline run (exact token
# ids from its request log) under sampler and thinking-budget settings. Boot A is the preset as shipped: presence /
# frequency / repetition penalties and temperature. Boot B adds --enable-strict-thinking with an unlimited server
# budget, so a per-request thinking budget acts: budgets alone and with a presence penalty. 24 stalled turns x 3
# samples per arm, and 8 plain control turns plus 8 edit / write turns x 2 samples per arm (does the setting leave
# ordinary tool calls and copied code alone); rows in /data/logs/qwen4/tune/sweep1. Re-queue to resume.
W=${JOB_W:-/data/qwen4-work/tune}; S=${JOB_S:-/data/qwen4-work/scripts}; LG=${JOB_LOGS:-/data/logs/qwen4}
RL=${JOB_REQLOG:-$LG/tune/reqlog-v5-mtp-hard-base}; O=${JOB_OUT:-$LG/tune/sweep1}; P=$O/prompts; PY=/usr/bin/python3
mkdir -p $O
if [ ! -s $P/index.json ]; then
  nice $PY -I $W/extract_stalls.py $RL $P --stalls ${JOB_STALLS:-24} --controls ${JOB_CONTROLS:-8} --edits ${JOB_EDITS:-8} > $O/extract.log 2>&1
fi
tail -n 3 $O/extract.log | cut -c1-400
ns=$(ls $P/stall-*.json 2>/dev/null | wc -l)
if [ "$ns" -lt 12 ]; then echo "[sweep] only $ns stalled turns extracted: not booting"; echo "TUNE SWEEP DONE"; exit 0; fi
SW="--samples ${JOB_SAMPLES:-3} --control-samples 2 --concurrency 8 --max-new 20000"
# Boot A: sampler arms on the preset as shipped.
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
  EXTRA_PROBES="$PY -I $W/penalty_check.py 23334 > $O/penalty-check.log 2>&1; $PY -I $W/replay_sweep.py 23334 $P $W/arms-a.json $O/rows-a.jsonl $SW > $O/sweep-a.log 2>&1" \
  bash $S/boot_probe.sh tune-sweep-a
echo "[sweep a] boot rc=$? | $(tail -n 1 $O/penalty-check.log 2>/dev/null | cut -c1-200) | $(tail -n 1 $O/sweep-a.log 2>/dev/null | cut -c1-120) | rows $(wc -l < $O/rows-a.jsonl 2>/dev/null)"
grep -a -c "second request" $O/sweep-a.log 2>/dev/null | sed 's/^/[sweep a] prompts run: /'
# Boot B: thinking-budget arms. The server default budget is set far above any output so that requests without a
# budget think freely and requests with one are held to it. The fast check (thinking off) keeps both boots in the
# same decode state, so the base arms of the two boots show what the strict filter costs in speed.
BARE_PRESET=1 BOOT_EXTRA_ARGS="--enable-strict-thinking" DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_MS=33 SKIP_PROBES=1 \
  EXTRA_PROBES="$PY -I $W/budget_check.py 23334 $P > $O/budget-check.log 2>&1 && $PY -I $W/replay_sweep.py 23334 $P $W/arms-b.json $O/rows-b.jsonl $SW > $O/sweep-b.log 2>&1" \
  bash $S/boot_probe.sh tune-sweep-b SGLANG_MAX_THINK_TOKENS=1000000
echo "[sweep b] boot rc=$? | $(tail -n 1 $O/budget-check.log 2>/dev/null | cut -c1-240) | $(tail -n 1 $O/sweep-b.log 2>/dev/null | cut -c1-120) | rows $(wc -l < $O/rows-b.jsonl 2>/dev/null)"
grep -a -E "strict|think_tokens|token filter" $LG/tune-sweep-b/server.log 2>/dev/null | head -n 3 | cut -c1-220
grep -a "step p50\|BOOT FAIL" $LG/tune-sweep-a/driver.log $LG/tune-sweep-b/driver.log 2>/dev/null | cut -c1-200
[ -s $O/rows-a.jsonl ] && $PY -I $W/sweep_summary.py $O/rows-a.jsonl --base base --json $O/summary-a.json 2>&1 | cut -c1-260
[ -s $O/rows-b.jsonl ] && $PY -I $W/sweep_summary.py $O/rows-b.jsonl --base sbase --json $O/summary-b.json 2>&1 | cut -c1-260
echo "TUNE SWEEP DONE"
