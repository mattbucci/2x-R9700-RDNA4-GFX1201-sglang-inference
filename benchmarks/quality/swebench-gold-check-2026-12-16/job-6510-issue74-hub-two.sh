#!/usr/bin/env bash
# Issue 74, after the all-300 gold receipt (job 9998: 297 of 300). Two of the three failures run in eval images built
# locally on 2026-09-18, the build date the Dec 16 repair found drifted:
# - sphinx-doc__sphinx-8721: the image has docutils 0.23, without docutils.utils.roman, and no `roman` package, so
#   every Sphinx test app fails to load the LaTeX builder. The one cell that resolved it had patched
#   sphinx/writers/latex.py.
# - sympy__sympy-13146: test_evalf_bugs dies in a recursion through the assumptions system.
# The third, sympy__sympy-13177, already runs on the Hub image and resolved gold in 2 of 5 runs on Dec 16 and 0 of 3 now.
# This job keeps the two local builds under :local-build, points the local names at the official Hub images (the
# mechanism of job 5907), then scores gold on all three, three times each. No server may be up; the job uses no GPU.
O=${JOB_OUT:-/data/logs/fleet/issue74-hub-two}; R=${JOB_R:-/data/r9700-rebase-v100}; E=$R/evals/swebench
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}
SWAP="sphinx-doc__sphinx-8721 sympy__sympy-13146"; ALL="$SWAP sympy__sympy-13177"
mkdir -p $O; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
for f in $E/score_docker.py $E/gold_check.py; do [ -s $f ] || { flog "input missing: $f"; echo "ISSUE74 HUB TWO STOPPED"; exit 4; }; done
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 HUB TWO STOPPED"; exit 3; }
fi
flog "harness at $(git -C $R rev-parse --short HEAD), uncommitted under evals/swebench: $(git -C $R status --short evals/swebench | wc -l); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free on /data"
swapped=0
for id in $SWAP; do
  loc=sweb.eval.x86_64.$id; hub=swebench/sweb.eval.x86_64.${id//__/_1776_}:latest
  if [ "$DRY" = 1 ]; then flog "DRY keep $loc:latest as $loc:local-build, pull $hub, tag it $loc:latest"; continue; fi
  flog "$id: local image created $(docker image inspect $loc:latest --format '{{.Created}}' 2>/dev/null | cut -c1-10)"
  docker image inspect $loc:local-build >/dev/null 2>&1 || docker tag $loc:latest $loc:local-build || { flog "$id: could not keep the local build: skipped"; continue; }
  ok=0; for try in 1 2 3; do docker pull -q $hub > $O/pull-$id.log 2>&1 && { ok=1; break; }; /usr/bin/sleep 30; done
  if [ $ok = 1 ] && docker tag $hub $loc:latest; then
    swapped=$((swapped+1)); flog "$id: Hub image in place ($(docker image inspect $loc:latest --format '{{.Created}}' | cut -c1-10)); local build kept as :local-build"
  else
    flog "$id: pull FAILED ($(tail -n 1 $O/pull-$id.log | cut -c1-160)); local build stays"
  fi
done
flog "Hub images in place: $swapped of 2"
run $PY -I $E/gold_check.py make $O/gold.jsonl $ALL > $O/gold-make.log 2>&1; flog "gold: $(tail -n 1 $O/gold-make.log 2>/dev/null)"
ARGS=""
for rep in 1 2 3; do
  run $PY $E/score_docker.py --predictions $O/gold.jsonl --out $O/rep$rep/scores.jsonl --run-id gold-hub-two-rep$rep --max-workers 3 --fresh > $O/rep$rep.log 2>&1
  flog "run $rep: $(tail -n 1 $O/rep$rep.log 2>/dev/null | cut -c1-160)"; ARGS="$ARGS rep$rep=$O/rep$rep/docker-score"
done
[ "$DRY" = 1 ] && { echo "ISSUE74 HUB TWO DONE"; exit 0; }
/usr/bin/python3 -I $E/gold_check.py summary $O/summary.json $ARGS 2>&1 | cut -c1-300 | tee -a $O/driver.log
flog "containers left: $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -c -E '^sweb.eval'); disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"
echo "ISSUE74 HUB TWO DONE"
