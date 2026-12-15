#!/usr/bin/env bash
# Report of a hard-set cell against the baseline cell. usage: lane_report.sh <cell> [budget]
# (cell without the qwen4-omp- prefix; outputs in /data/logs/qwen4/tune/report-<cell>)
W=/data/qwen4-work/tune; M=${JOB_M:?repo root}; RUNS=$M/evals/swebench/runs
cell=${1:?cell}; B=${2:-}; BASE=${BASE_CELL:-v5-mtp-hard-base}; O=/data/logs/qwen4/tune/report-$cell; PY="nice -n 19 /usr/bin/python3 -I"
mkdir -p $O
echo "== resolved, wall, paired"; $PY $W/hard_compare.py $RUNS $W/hard-set.json $BASE $cell --json $O/compare.json 2>&1 | cut -c1-260
echo "== per-session speed and volume"; $PY $W/load_compare.py ${OMP_STORE:-$HOME/.omp-lane/agent/sessions} $W/hard-set.json $O/load.json base=$RUNS/qwen4-omp-$BASE $cell=$RUNS/qwen4-omp-$cell 2>&1 | cut -c1-260
SINCE=$(head -n 1 /data/logs/qwen4/swe-$cell/rollouts.log 2>/dev/null | sed -n 's/^\[\([0-9-]*\) \([0-9:]*\)\].*/\1T\2/p')
echo "== turns (since ${SINCE:-the start of the log})"; $PY $W/lane_turns.py /data/logs/qwen4/tune/reqlog-$cell $O/turns.json ${B:+--budget $B} ${SINCE:+--since $SINCE} 2>&1 | cut -c1-420
echo "== by outcome"; $PY $W/budget_by_outcome.py $O/turns.json $RUNS/qwen4-omp-$cell $O/by-outcome.json 2>&1 | cut -c1-260
