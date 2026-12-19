#!/usr/bin/env bash
# Issue 74, the scorer's receipt: the dataset's own patch for all 300 SWE-bench Lite instances through score_docker.py
# (Hub images, local httpbin, the CPU limit job 5911 chose for matplotlib-23913), then every failure twice more.
# Until now 71 instances were gold-checked (the ones no cell had resolved); the other 229 are known to work only
# because some cell resolved them. No server may be up; the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-gold-all}; R=${JOB_R:-/data/r9700-rebase-v100}
P=${JOB_PREV:-/data/logs/fleet/issue74-followup}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; WK=${JOB_WORKERS:-12}; M=matplotlib__matplotlib-23913
mkdir -p $O; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
stop(){ flog "$*"; echo "ISSUE74 GOLD ALL STOPPED"; exit 4; }
for f in $W/all_resolved.py $E/score_docker.py $E/gold_check.py $E/local_httpbin.py $E/eval_container_shim.py; do [ -s $f ] || stop "input missing: $f"; done
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 GOLD ALL STOPPED"; exit 3; }
fi
LIM=$(grep -a -o "limit for $M: [0-9.]*" $P/driver.log 2>/dev/null | tail -n 1 | grep -o '[0-9.]*$')
LIMARG=""; [ -n "$LIM" ] && LIMARG="--cpu-limit $M=$LIM"
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); ${LIMARG:-no CPU limit argument}; disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free on /data"
run $PY -I $E/gold_check.py make $O/gold-all.jsonl --all > $O/gold-make.log 2>&1; flog "gold: $(tail -n 1 $O/gold-make.log 2>/dev/null)"
run $PY $E/score_docker.py --predictions $O/gold-all.jsonl --out $O/all/scores.jsonl --run-id gold-all --max-workers $WK $LIMARG --fresh > $O/all.log 2>&1
flog "all: $(grep -a 'local httpbin\|LOCAL HTTPBIN\|cpu limits' $O/all.log 2>/dev/null | tr '\n' ' ' | cut -c1-220) | $(tail -n 1 $O/all.log 2>/dev/null | cut -c1-200)"
[ "$DRY" = 1 ] && { flog "DRY: no summary, no repeats"; echo "ISSUE74 GOLD ALL DONE"; exit 0; }
/usr/bin/python3 -I $E/gold_check.py summary $O/all-summary.json all=$O/all/docker-score 2>&1 | grep -E "^all|UNRESOLVED|ERROR" | cut -c1-300 | tee -a $O/driver.log
$PY -I - $O/all/scores.jsonl > $O/fails.txt <<'PYEOF'
import json, sys
print("\n".join(sorted(r["instance_id"] for r in (json.loads(l) for l in open(sys.argv[1]) if l.strip()) if not r["resolved"])))
PYEOF
FAILS=$(grep . $O/fails.txt | tr '\n' ' ')
if [ -n "$FAILS" ]; then
  $PY -I $E/gold_check.py make $O/gold-fails.jsonl $FAILS > $O/gold-fails-make.log 2>&1; ARGS=""
  for rep in 1 2; do
    $PY $E/score_docker.py --predictions $O/gold-fails.jsonl --out $O/rep$rep/scores.jsonl --run-id gold-all-rep$rep --max-workers 2 $LIMARG --fresh > $O/rep$rep.log 2>&1
    flog "repeat $rep of the failures: $(tail -n 1 $O/rep$rep.log 2>/dev/null | cut -c1-160)"; ARGS="$ARGS rep$rep=$O/rep$rep/docker-score"
  done
  /usr/bin/python3 -I $E/gold_check.py summary $O/repeats-summary.json $ARGS 2>&1 | cut -c1-300 | tee -a $O/driver.log
  flog "resolved in neither repeat nor the pass: $(comm -23 <(grep . $O/fails.txt) <(cat $O/rep1/scores.jsonl $O/rep2/scores.jsonl | grep '"resolved": true' | grep -o '"instance_id": "[^"]*"' | cut -d'"' -f4 | sort -u) | tr '\n' ' ')"
fi
flog "containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^(sweb.eval|swe-httpbin)'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 GOLD ALL DONE"
