#!/usr/bin/env bash
# Issue 74, the subset cells: the 12-, 27- and 36-instance cells of the LoopCD, loop and Qwen4 pair work hold one to
# five instances each that the scorer could not resolve before the repair. This job rescores those instances with
# each cell's own predictions: the 24 of affected-ids.txt plus what job 5911 added (the swapped local builds whose
# gold resolves, and matplotlib-23913 under the CPU limit that job chose). Four cells at a time, into this job's
# directory; the cells' own score files are not touched. No server may be up; the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-subsets}; R=${JOB_R:-/data/r9700-rebase-v100}
P=${JOB_PREV:-/data/logs/fleet/issue74-followup}
RUNS=${JOB_RUNS:-$HOME/AI/2x-R9700-RDNA4-GFX1201-sglang-inference/evals/swebench/runs}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; M=matplotlib__matplotlib-23913
mkdir -p $O/cells; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
stop(){ flog "$*"; echo "ISSUE74 SUBSETS STOPPED"; exit 4; }
for f in $W/affected-ids.txt $W/subset-cells-all.txt $W/rescore_summary.py $E/score_docker.py $E/local_httpbin.py $E/eval_container_shim.py; do
  [ -s $f ] || stop "input missing: $f"
done
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 SUBSETS STOPPED"; exit 3; }
fi
cat $W/affected-ids.txt $P/rescore-ids.txt 2>/dev/null | grep . | sort -u > $O/rescore-ids.txt
LIM=$(grep -a -o "limit for $M: [0-9.]*" $P/driver.log 2>/dev/null | tail -n 1 | grep -o '[0-9.]*$')
LIMARG=""; [ -n "$LIM" ] && grep -q "^$M$" $O/rescore-ids.txt && LIMARG="--cpu-limit $M=$LIM"
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); $(wc -l < $O/rescore-ids.txt) instance ids; ${LIMARG:-no CPU limit argument}"
one_cell(){
  local cell=$1 src=$RUNS/$1/predictions.jsonl
  [ -s $src ] || { flog "$cell: no predictions.jsonl, skipped"; return; }
  mkdir -p $O/cells/$cell
  $PY -I - $src $O/rescore-ids.txt $O/cells/$cell/predictions.jsonl > /dev/null <<'PYEOF'
import json, sys
ids = set(open(sys.argv[2]).read().split()); n = 0
with open(sys.argv[3], "w") as f:
    for l in open(sys.argv[1]):
        if l.strip() and json.loads(l)["instance_id"] in ids:
            f.write(l if l.endswith("\n") else l + "\n"); n += 1
print(n)
PYEOF
  local n=$(wc -l < $O/cells/$cell/predictions.jsonl)
  [ "$n" -ge 1 ] || { rm -rf $O/cells/$cell; return; }
  run $PY $E/score_docker.py --predictions $O/cells/$cell/predictions.jsonl --out $O/cells/$cell/scores.jsonl --run-id $cell-r74 --max-workers 3 $LIMARG --fresh > $O/cells/$cell/score.log 2>&1
  flog "$cell: $n predictions | $(grep -a -c 'local httpbin' $O/cells/$cell/score.log 2>/dev/null) httpbin | $(tail -n 1 $O/cells/$cell/score.log 2>/dev/null | cut -c1-160)"
}
n=0
for cell in $(cat $W/subset-cells-all.txt); do
  one_cell $cell &
  n=$((n+1)); [ $((n % 4)) = 0 ] && wait
done; wait
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/rescore_summary.py $O/rescore-summary.json $RUNS $O/cells $O/rescore-ids.txt 2>&1 | cut -c1-300 | tee -a $O/driver.log
flog "cells rescored: $(ls $O/cells | wc -l); containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^(sweb.eval|swe-httpbin)'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 SUBSETS DONE"
