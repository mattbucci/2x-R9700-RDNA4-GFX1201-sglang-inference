#!/usr/bin/env bash
# Issue 74, sphinx-8721: its local build of 2026-09-18 lacks docutils.utils.roman, so no test runs (gold 0 of 3, job
# 9998); job 6510 put the Hub image in its place and gold resolved 3 of 3. This job rescores that instance in every cell
# of the earlier #74 rescoring that holds a non-empty patch for it, plus the two #76 rest cells, each cell's own
# predictions, into this job's directory. The cells' own score files are not touched. (sympy-13146, the other
# instance job 6510 swapped, is flaky in either image, gold 4 of 8 local and 5 of 8 Hub with the hash seed fixed or
# not: it keeps its local build and is not rescored.) It refuses to run unless job 6510's gold resolved sphinx-8721 in
# every repeat. No server may be up; no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-sphinx-rescore}; R=${JOB_R:-/data/r9700-rebase-v100}
H=${JOB_HUB:-/data/logs/fleet/issue74-hub-two}
RUNS=${JOB_RUNS:-$HOME/AI/2x-R9700-RDNA4-GFX1201-sglang-inference/evals/swebench/runs}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}
mkdir -p $O/cells; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
stop(){ flog "$*"; echo "ISSUE74 SPHINX RESCORE STOPPED"; exit 4; }
for f in $W/one-ids.txt $W/two-cells.txt $W/rescore_summary.py $E/score_docker.py $E/local_httpbin.py $E/eval_container_shim.py; do
  [ -s $f ] || stop "input missing: $f"
done
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 SPHINX RESCORE STOPPED"; exit 3; }
fi
# Gate: in every repeat of job 6510, both instances resolved.
for iid in $(cat $W/one-ids.txt); do
  reps=0; ok=0
  for s in $H/rep*/scores.jsonl; do
    [ -s "$s" ] || continue; reps=$((reps+1))
    /usr/bin/python3 -I -c 'import json,sys; r={x["instance_id"]:x for x in map(json.loads, filter(str.strip, open(sys.argv[1])))}; sys.exit(0 if r.get(sys.argv[2],{}).get("resolved") else 1)' "$s" "$iid" && ok=$((ok+1))
  done
  flog "gate $iid: gold resolved in $ok of $reps repeats of job 6510"
  [ "$reps" -ge 3 ] && [ "$ok" = "$reps" ] || stop "gate failed for $iid"
done
for iid in $(cat $W/one-ids.txt); do
  t=sweb.eval.x86_64.$iid:latest; hub=swebench/sweb.eval.x86_64.${iid//__/_1776_}:latest
  [ "$(docker image inspect -f '{{.Id}}' $t 2>/dev/null)" = "$(docker image inspect -f '{{.Id}}' $hub 2>/dev/null)" ] || stop "$t is not the Hub image"
done
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); the tag is the Hub image"
one_cell(){
  local cell=$1 src=$RUNS/$1/predictions.jsonl
  [ -s $src ] || { flog "$cell: no predictions.jsonl, skipped"; return; }
  mkdir -p $O/cells/$cell
  $PY -I - $src $W/one-ids.txt $O/cells/$cell/predictions.jsonl > /dev/null <<'PYEOF'
import json, sys
ids = set(open(sys.argv[2]).read().split())
with open(sys.argv[3], "w") as f:
    for l in open(sys.argv[1]):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["instance_id"] in ids and (r.get("model_patch") or "").strip():
            f.write(l if l.endswith("\n") else l + "\n")
PYEOF
  local n=$(wc -l < $O/cells/$cell/predictions.jsonl)
  [ "$n" -ge 1 ] || { flog "$cell: no non-empty patch for the instance"; rm -rf $O/cells/$cell; return; }
  run $PY $E/score_docker.py --predictions $O/cells/$cell/predictions.jsonl --out $O/cells/$cell/scores.jsonl --run-id $cell-r74s --max-workers 2 --fresh > $O/cells/$cell/score.log 2>&1
  flog "$cell: $n predictions | $(tail -n 1 $O/cells/$cell/score.log 2>/dev/null | cut -c1-160)"
}
n=0
for cell in $(cat $W/two-cells.txt); do
  one_cell $cell &
  n=$((n+1)); [ $((n % 4)) = 0 ] && wait
done; wait
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/rescore_summary.py $O/rescore-summary.json $RUNS $O/cells $W/one-ids.txt 2>&1 | cut -c1-300 | tee -a $O/driver.log
flog "cells rescored: $(ls $O/cells | wc -l); containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^(sweb.eval|swe-httpbin)'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 SPHINX RESCORE DONE"
