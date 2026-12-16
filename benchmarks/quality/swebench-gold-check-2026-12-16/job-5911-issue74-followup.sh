#!/usr/bin/env bash
# Issue 74, follow-up to job 5909. Its gold gate found two more local builds of 2026-09-18 on which the dataset's
# patch fails (sphinx-8474: docutils.utils.roman is gone and every test of the file errors; pytest-11148: a
# pass-to-pass test needs pkg_resources), and showed matplotlib-23913's timing test is a coin on this host (gold
# failed in job 5907 and resolved in 5909's gate; one cell lost the instance to that test alone). This job
#   1. swaps the two local builds for the Hub images and repeats gold on them twice;
#   2. times the legend placement the matplotlib test times, and scores matplotlib-23913 gold alone on the host:
#      no limit x3, --cpu-limit 0.5 x3, --cpu-limit 0.25 x2 (the scorer's own per-instance limit);
#   3. rescores, for the 13 full cells, the swapped instances whose gold now resolves, and matplotlib-23913 under
#      the largest limit that resolved gold every time. Four cells at a time, into this job's directory.
# The cells' own score files are not touched. No server may be up; the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-followup}; R=${JOB_R:-/data/r9700-rebase-v100}
RUNS=${JOB_RUNS:-$HOME/AI/2x-R9700-RDNA4-GFX1201-sglang-inference/evals/swebench/runs}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; M=matplotlib__matplotlib-23913
mkdir -p $O/cells $O/arms; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
stop(){ flog "$*"; echo "ISSUE74 FOLLOWUP STOPPED"; exit 4; }
for f in $W/swap2-ids.txt $W/rescore-cells.txt $W/all_resolved.py $W/legend_timing.py $W/rescore_summary.py $E/score_docker.py $E/gold_check.py $E/eval_container_shim.py $E/pull_hub_images.sh; do
  [ -s $f ] || stop "input missing: $f"
done
grep -q -- "--cpu-limit" $E/score_docker.py || stop "score_docker.py has no --cpu-limit"
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 FOLLOWUP STOPPED"; exit 3; }
fi
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free on /data"

# 1. the two local builds
SWAP=$(tr '\n' ' ' < $W/swap2-ids.txt)
run env REPLACE_LOCAL=1 bash $E/pull_hub_images.sh $SWAP > $O/pull-hub.log 2>&1
flog "pull_hub_images.sh: $(grep -c 'pulled ->' $O/pull-hub.log 2>/dev/null) pulled, $(grep -c FAILED $O/pull-hub.log 2>/dev/null) failed, $(grep -c 'kept as' $O/pull-hub.log 2>/dev/null) local builds kept"
run $PY -I $E/gold_check.py make $O/gold-swap.jsonl $SWAP > $O/gold-swap-make.log 2>&1; flog "gold: $(tail -n 1 $O/gold-swap-make.log 2>/dev/null)"
ARGS=""
for rep in 1 2; do
  run $PY $E/score_docker.py --predictions $O/gold-swap.jsonl --out $O/swap-rep$rep/scores.jsonl --run-id gold-swap$rep --max-workers 2 --fresh > $O/swap-rep$rep.log 2>&1
  flog "swapped gold, repeat $rep: $(tail -n 1 $O/swap-rep$rep.log 2>/dev/null | cut -c1-160)"; ARGS="$ARGS swap$rep=$O/swap-rep$rep/docker-score"
done
[ "$DRY" = 1 ] || /usr/bin/python3 -I $E/gold_check.py summary $O/swap-summary.json $ARGS 2>&1 | cut -c1-300 | tee -a $O/driver.log
OKIDS=$(/usr/bin/python3 -I $W/all_resolved.py $O/swap-rep1/scores.jsonl $O/swap-rep2/scores.jsonl)
flog "swapped instances whose gold resolved twice: ${OKIDS:-none}"

# 2. matplotlib-23913: the timed placement, then gold under the scorer's CPU limit
: > $O/legend-timing.txt
for cpus in none 0.75 0.5 0.25; do for rep in 1 2 3; do
  lim=""; [ "$cpus" = none ] || lim="--cpus $cpus"
  if [ "$DRY" = 1 ]; then flog "DRY docker run $lim legend_timing.py"; else
    echo "cpus=$cpus rep=$rep $(timeout 600 docker run --rm --network none $lim -v $W/legend_timing.py:/probe/legend_timing.py:ro sweb.eval.x86_64.$M:latest \
      bash -c 'source /opt/miniconda3/bin/activate testbed && cd /testbed && python /probe/legend_timing.py' 2>&1 | tail -n 1 | cut -c1-200)" >> $O/legend-timing.txt
  fi
done; done
[ "$DRY" = 1 ] || tee -a $O/driver.log < $O/legend-timing.txt
run $PY -I $E/gold_check.py make $O/gold-23913.jsonl $M > $O/gold-23913-make.log 2>&1
ARGS=""
for arm in none-1 none-2 none-3 cpu50-1 cpu50-2 cpu50-3 cpu25-1 cpu25-2; do
  case $arm in none-*) lim="$M=0";; cpu50-*) lim="$M=0.5";; cpu25-*) lim="$M=0.25";; esac
  run $PY $E/score_docker.py --predictions $O/gold-23913.jsonl --out $O/arms/$arm/scores.jsonl --run-id gold-23913-$arm --max-workers 1 --cpu-limit $lim --fresh > $O/arms/$arm.log 2>&1
  flog "$arm: $(grep -a -c 'limited to' $O/arms/$arm.log 2>/dev/null) limited container(s) | $(tail -n 1 $O/arms/$arm.log 2>/dev/null | cut -c1-120)"; ARGS="$ARGS $arm=$O/arms/$arm/docker-score"
done
[ "$DRY" = 1 ] || /usr/bin/python3 -I $E/gold_check.py summary $O/arms-summary.json $ARGS 2>&1 | grep -E "resolved|UNRESOLVED|ERROR" | cut -c1-300 | tee -a $O/driver.log
LIM=""
[ -n "$(/usr/bin/python3 -I $W/all_resolved.py $O/arms/cpu25-1/scores.jsonl $O/arms/cpu25-2/scores.jsonl)" ] && LIM=0.25
[ -n "$(/usr/bin/python3 -I $W/all_resolved.py $O/arms/cpu50-1/scores.jsonl $O/arms/cpu50-2/scores.jsonl $O/arms/cpu50-3/scores.jsonl)" ] && LIM=0.5
[ "$DRY" = 1 ] && { OKIDS=$SWAP; LIM=0.5; }
flog "limit for $M: ${LIM:-none (gold did not resolve every time under either limit)}"

# 3. the cells
IDS="$OKIDS"; LIMARG=""; [ -n "$LIM" ] && { IDS="$IDS $M"; LIMARG="--cpu-limit $M=$LIM"; }
echo $IDS | tr ' ' '\n' | grep . > $O/rescore-ids.txt
[ -s $O/rescore-ids.txt ] || { flog "nothing to rescore"; echo "ISSUE74 FOLLOWUP DONE"; exit 0; }
flog "rescoring $(wc -l < $O/rescore-ids.txt) instance(s) per cell: $(tr '\n' ' ' < $O/rescore-ids.txt)$LIMARG"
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
  run $PY $E/score_docker.py --predictions $O/cells/$cell/predictions.jsonl --out $O/cells/$cell/scores.jsonl --run-id $cell-r74b --max-workers 3 $LIMARG --fresh > $O/cells/$cell/score.log 2>&1
  flog "$cell: $(wc -l < $O/cells/$cell/predictions.jsonl) predictions | $(grep -a -c 'limited to' $O/cells/$cell/score.log 2>/dev/null) limited | $(tail -n 1 $O/cells/$cell/score.log 2>/dev/null | cut -c1-160)"
}
n=0
for cell in $(cat $W/rescore-cells.txt); do
  one_cell $cell &
  n=$((n+1)); [ $((n % 4)) = 0 ] && wait
done; wait
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/rescore_summary.py $O/rescore-summary.json $RUNS $O/cells $O/rescore-ids.txt 2>&1 | cut -c1-300 | tee -a $O/driver.log
flog "containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^(sweb.eval|swe-httpbin)'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 FOLLOWUP DONE"
