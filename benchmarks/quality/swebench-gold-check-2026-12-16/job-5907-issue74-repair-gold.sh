#!/usr/bin/env bash
# Issue 74, repair: the dataset's own patch fails on 24 instances of this rig's Docker scorer (job 5905). Nineteen of
# them run in eval images built locally on 2026-09-18 (matplotlib, sphinx, pylint-6506, django-15789, sympy-13177):
# this job keeps each local build under the tag :local-build, pulls the official Hub image and points the local name
# at it (the mechanism of pull_hub_images.sh, which skips names that already exist), then scores gold again. The five
# psf/requests failures are network drift: gold is scored twice more with a local httpbin behind the name httpbin.org.
# No server may be up; the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-repair}; R=${JOB_R:-/data/r9700-rebase-v100}
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; G=$W/gold-requests.jsonl; GH=$W/gold-hub-swap.jsonl; NAME=issue74-httpbin
mkdir -p $O; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
[ -s $G ] && [ -s $GH ] && [ -s $W/hub-swap-ids.txt ] && [ -s $W/certs/ca.pem ] && [ -s $W/eval_shim.py ] || { flog "inputs missing"; echo "ISSUE74 REPAIR STOPPED"; exit 4; }
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 REPAIR STOPPED"; exit 3; }
fi
trap '[ "$DRY" = 1 ] || docker rm -f $NAME >/dev/null 2>&1' EXIT
flog "disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free on /data"

swapped=0; failed=0
for id in $(cat $W/hub-swap-ids.txt); do
  loc=sweb.eval.x86_64.$id; hub=swebench/sweb.eval.x86_64.${id//__/_1776_}:latest
  if [ "$DRY" = 1 ]; then flog "DRY keep $loc:latest as $loc:local-build, pull $hub, tag it $loc:latest"; continue; fi
  docker image inspect $loc:local-build >/dev/null 2>&1 || docker tag $loc:latest $loc:local-build || { flog "$id: could not keep the local build: skipped"; failed=$((failed+1)); continue; }
  ok=0; for try in 1 2 3; do docker pull -q $hub > $O/pull-$id.log 2>&1 && { ok=1; break; }; /usr/bin/sleep 30; done
  if [ $ok = 1 ] && docker tag $hub $loc:latest; then
    swapped=$((swapped+1)); flog "$id: Hub image in place ($(docker image inspect $loc:latest --format '{{.Created}}' | cut -c1-10)); local build kept as :local-build"
  else
    failed=$((failed+1)); flog "$id: pull FAILED ($(tail -n 1 $O/pull-$id.log | cut -c1-160)); local build stays"
  fi
done
flog "Hub images in place: $swapped, failed: $failed; disk: $(df -h --output=avail /data | tail -n 1 | tr -d ' ') free"

flog "arm hub: gold on the swapped instances, score_docker.py as cells use it"
run $PY $R/evals/swebench/score_docker.py --predictions $GH --out $O/hub/scores.jsonl --run-id gold-hub --max-workers ${JOB_WORKERS:-6} --fresh > $O/hub.log 2>&1
flog "hub: $(tail -n 1 $O/hub.log 2>/dev/null | cut -c1-200)"

flog "build and start the local httpbin"
run docker build -q -t issue74-httpbin:latest $W/httpbin > $O/httpbin-build.log 2>&1 || flog "image build failed: $(tail -n 3 $O/httpbin-build.log | tr '\n' ' ' | cut -c1-400)"
run docker rm -f $NAME >/dev/null 2>&1
run docker run -d --name $NAME issue74-httpbin:latest > $O/httpbin-run.log 2>&1
IP=172.17.0.99
if [ "$DRY" != 1 ]; then
  /usr/bin/sleep 8
  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $NAME 2>/dev/null)
  docker exec $NAME cat /httpbin-versions.txt > $O/httpbin-versions.txt 2>&1
  docker exec $NAME /opt/miniconda3/bin/python -c "
import ssl, urllib.request
print('http', urllib.request.urlopen('http://127.0.0.1/get', timeout=10).status)
ctx = ssl.create_default_context(cafile='/certs/ca.pem')
print('https', urllib.request.urlopen('https://localhost/status/200', timeout=10, context=ctx).status)" > $O/httpbin-smoke.log 2>&1
  flog "httpbin at ${IP:-none}: $(tr -s ' \n' ' ' < $O/httpbin-versions.txt | cut -c1-160) | smoke: $(tail -n 2 $O/httpbin-smoke.log | tr '\n' ' ' | cut -c1-200)"
fi
if [ -n "$IP" ] && { [ "$DRY" = 1 ] || grep -q "https 200" $O/httpbin-smoke.log; }; then
  IDS=$($PY -I -c "import json,sys; print(' '.join(json.loads(l)['instance_id'] for l in open(sys.argv[1]) if l.strip()))" $G)
  for arm in loopback-a loopback-b; do
    flog "arm $arm: the same harness call with httpbin.org at $IP and the local CA in the testbed bundle"
    mkdir -p $O/$arm/docker-score /data/dockerscore-tmp
    ( cd $O/$arm/docker-score && run env TMPDIR=/data/dockerscore-tmp SWE_EVAL_EXTRA_HOSTS="{\"httpbin.org\": \"$IP\", \"www.httpbin.org\": \"$IP\"}" SWE_EVAL_CA_FILE=$W/certs/ca.pem \
        $PY $W/eval_shim.py --dataset_name princeton-nlp/SWE-bench_Lite --split test --predictions_path $G --run_id gold-requests-$arm --max_workers 2 \
        --namespace none --cache_level instance --instance_ids $IDS ) > $O/$arm.log 2>&1
    flog "$arm: $(grep -a -c 'local CA appended' $O/$arm.log 2>/dev/null) bundle appends; $(grep -a -E 'Instances resolved|Instances completed|Instances with errors' $O/$arm.log 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
  done
  [ "$DRY" = 1 ] || docker logs $NAME > $O/httpbin-access.log 2>&1
else
  flog "no working local httpbin: the loopback arms are skipped"
fi
run docker rm -f $NAME >/dev/null 2>&1
ARGS="hub=$O/hub/docker-score"; for arm in loopback-a loopback-b; do [ -d $O/$arm/docker-score/logs ] && ARGS="$ARGS $arm=$O/$arm/docker-score"; done
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/gold_summary.py $O/summary.json $ARGS 2>&1 | cut -c1-400 | tee -a $O/driver.log
echo "ISSUE74 REPAIR DONE"
