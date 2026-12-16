#!/usr/bin/env bash
# Issue 74, rescore: with the Hub images in place (job 5907) and the local httpbin wired into score_docker.py, this job
#   1. gates the integrated scorer on gold: the 24 affected instances, requests-3362 and the ten zero-resolve instances
#      that the first gold check left out (fewer than ten applied patches), 35 in all, at the 8 workers cells use;
#   2. repeats the gold failures three times (flaky or fixed?), and tries matplotlib-23913 under a CPU limit;
#   3. rescores the affected instances of the 13 full cells scored since November, each cell's own predictions,
#      into the job's directory. The cells' own score files are not touched.
# No server may be up; the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-rescore}; R=${JOB_R:-/data/r9700-rebase-v100}
RUNS=${JOB_RUNS:-$HOME/AI/2x-R9700-RDNA4-GFX1201-sglang-inference/evals/swebench/runs}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; WK=${JOB_WORKERS:-8}
mkdir -p $O/cells; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
stop(){ flog "$*"; echo "ISSUE74 RESCORE STOPPED"; exit 4; }
for f in $W/affected-ids.txt $W/gate-ids.txt $W/rescore-cells.txt $W/shim_cpu.py $W/rescore_summary.py $E/score_docker.py $E/gold_check.py $E/local_httpbin.py $E/eval_container_shim.py $E/httpbin/Dockerfile; do
  [ -s $f ] || stop "input missing: $f"
done
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 RESCORE STOPPED"; exit 3; }
fi
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free on /data"
run bash $E/pull_hub_images.sh > $O/pull-hub.log 2>&1; flog "pull_hub_images.sh: $(grep -c 'pulled ->' $O/pull-hub.log 2>/dev/null) pulled, $(grep -c FAILED $O/pull-hub.log 2>/dev/null) failed"

# 1. gate
run $PY -I $E/gold_check.py make $O/gold-gate.jsonl $(cat $W/gate-ids.txt) > $O/gold-make.log 2>&1; flog "gold: $(tail -n 1 $O/gold-make.log 2>/dev/null)"
flog "gate: gold on $(wc -l < $W/gate-ids.txt) instances through score_docker.py at $WK workers"
run $PY $E/score_docker.py --predictions $O/gold-gate.jsonl --out $O/gate/scores.jsonl --run-id gold-gate --max-workers $WK --fresh > $O/gate.log 2>&1
flog "gate: $(grep -a 'local httpbin\|LOCAL HTTPBIN' $O/gate.log 2>/dev/null | cut -c1-160) | $(grep -a -c 'local CA appended' $O/gate.log 2>/dev/null) bundle appends | $(tail -n 1 $O/gate.log 2>/dev/null | cut -c1-200)"
if [ "$DRY" != 1 ]; then
  /usr/bin/python3 -I $E/gold_check.py summary $O/gate-summary.json gate=$O/gate/docker-score 2>&1 | grep -E "^gate|UNRESOLVED|ERROR" | cut -c1-300 | tee -a $O/driver.log
  $PY -I - $O/gate/scores.jsonl $W/affected-ids.txt > $O/gate-verdict.txt <<'PYEOF'
import json, sys
rows = {r["instance_id"]: r for r in (json.loads(l) for l in open(sys.argv[1]) if l.strip())}
req = [r for i, r in rows.items() if i.startswith("psf__requests-")]
fails = sorted(i for i, r in rows.items() if not r["resolved"])
ok = len(req) == 6 and all(r["resolved"] and r.get("httpbin") == "local" for r in req)
print("REQUESTS_OK" if ok else "REQUESTS_FAIL", "fails:", " ".join(fails))
open(sys.argv[1] + ".fails", "w").write("\n".join(fails) + ("\n" if fails else ""))
PYEOF
  flog "gate verdict: $(cat $O/gate-verdict.txt | cut -c1-400)"
  grep -q REQUESTS_OK $O/gate-verdict.txt || stop "the six requests instances do not all resolve through the integrated scorer: no rescoring"
fi

# 2. repeats of the gate's gold failures, and the CPU-limit experiment
FAILS=$(cat $O/gate/scores.jsonl.fails 2>/dev/null | tr '\n' ' ')
if [ -n "$FAILS" ] || [ "$DRY" = 1 ]; then
  run $PY -I $E/gold_check.py make $O/gold-fails.jsonl ${FAILS:-matplotlib__matplotlib-23913} > $O/gold-fails-make.log 2>&1
  ARGS=""
  for rep in 1 2 3; do
    run $PY $E/score_docker.py --predictions $O/gold-fails.jsonl --out $O/rep$rep/scores.jsonl --run-id gold-rep$rep --max-workers 2 --fresh > $O/rep$rep.log 2>&1
    flog "repeat $rep: $(tail -n 1 $O/rep$rep.log 2>/dev/null | cut -c1-160)"; ARGS="$ARGS rep$rep=$O/rep$rep/docker-score"
  done
  [ "$DRY" = 1 ] || /usr/bin/python3 -I $E/gold_check.py summary $O/repeats-summary.json $ARGS 2>&1 | cut -c1-300 | tee -a $O/driver.log
fi
if echo " $FAILS " | grep -q " matplotlib__matplotlib-23913 " || [ "$DRY" = 1 ]; then
  run $PY -I $E/gold_check.py make $O/gold-23913.jsonl matplotlib__matplotlib-23913 > $O/gold-23913-make.log 2>&1
  ARGS=""
  for lim in 500000000 250000000; do for rep in a b; do
    tag=cpu$((lim/10000000))-$rep; mkdir -p $O/$tag/docker-score /data/dockerscore-tmp
    ( cd $O/$tag/docker-score && run env TMPDIR=/data/dockerscore-tmp SWE_EVAL_NANO_CPUS=$lim $PY $W/shim_cpu.py $E/eval_container_shim.py --dataset_name princeton-nlp/SWE-bench_Lite --split test \
        --predictions_path $O/gold-23913.jsonl --run_id gold-$tag --max_workers 1 --namespace none --cache_level instance --instance_ids matplotlib__matplotlib-23913 ) > $O/$tag.log 2>&1
    flog "$tag: $(grep -a -c 'nano_cpus=' $O/$tag.log 2>/dev/null) limited container(s); $(grep -a -E 'Instances resolved|Instances completed' $O/$tag.log 2>/dev/null | tr '\n' ' ' | cut -c1-120)"; ARGS="$ARGS $tag=$O/$tag/docker-score"
  done; done
  [ "$DRY" = 1 ] || /usr/bin/python3 -I $E/gold_check.py summary $O/cpu-summary.json $ARGS 2>&1 | cut -c1-300 | tee -a $O/driver.log
fi

# 3. the cells
for cell in $(cat $W/rescore-cells.txt); do
  src=$RUNS/$cell/predictions.jsonl; [ -s $src ] || { flog "$cell: no predictions.jsonl, skipped"; continue; }
  mkdir -p $O/cells/$cell
  $PY -I - $src $W/affected-ids.txt $O/cells/$cell/predictions.jsonl > /dev/null <<'PYEOF'
import json, sys
ids = set(open(sys.argv[2]).read().split()); n = 0
with open(sys.argv[3], "w") as f:
    for l in open(sys.argv[1]):
        if l.strip() and json.loads(l)["instance_id"] in ids:
            f.write(l if l.endswith("\n") else l + "\n"); n += 1
print(n)
PYEOF
  n=$(wc -l < $O/cells/$cell/predictions.jsonl)
  run $PY $E/score_docker.py --predictions $O/cells/$cell/predictions.jsonl --out $O/cells/$cell/scores.jsonl --run-id $cell-r74 --max-workers $WK --fresh > $O/cells/$cell/score.log 2>&1
  flog "$cell: $n predictions | $(grep -a -c 'local CA appended' $O/cells/$cell/score.log 2>/dev/null) bundle appends | $(tail -n 1 $O/cells/$cell/score.log 2>/dev/null | cut -c1-160)"
done
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/rescore_summary.py $O/rescore-summary.json $RUNS $O/cells $W/affected-ids.txt 2>&1 | cut -c1-300 | tee -a $O/driver.log
flog "containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^(sweb.eval|swe-httpbin)'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 RESCORE DONE"
