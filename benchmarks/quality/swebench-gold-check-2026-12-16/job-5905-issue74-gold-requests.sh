#!/usr/bin/env bash
# Issue 74: do the dataset's own patches resolve on this rig's Docker scorer? Arm 1 scores the gold patch of the 62
# instances no cell has resolved since November (the six psf/requests instances and pylint-6506 among them), with the
# scorer as cells use it. For the requests instances: Archived cells show none of five resolved since early November (certificate failures on https://httpbin.org
# inside the eval image, HTTP 429 from httpbin.org). Arm 1 is the scorer as cells use it. Arms 2 and 3 repeat it with
# a local httpbin behind the name httpbin.org (eval_shim.py: extra_hosts plus the local CA appended to the testbed's
# bundle). No server may be up (Docker scoring does not run beside one); the job uses no GPU.
W=${JOB_W:-/data/fleet-work/issue74}; O=${JOB_OUT:-/data/logs/fleet/issue74-gold}; R=${JOB_R:-/data/r9700-rebase-v100}
PY=${SWEBENCH_PY:-/data/swebench-harness-env/bin/python}; DRY=${JOB_DRY:-0}; G=$W/gold-requests.jsonl; GS=${JOB_GS:-$W/gold-never-resolved.jsonl}; NAME=issue74-httpbin
mkdir -p $O; flog(){ echo "[$(date +%T)] $*" | tee -a $O/driver.log; }
run(){ if [ "$DRY" = 1 ]; then flog "DRY $*"; else "$@"; fi; }
[ -s $G ] && [ -s $GS ] && [ -s $W/certs/ca.pem ] && [ -s $W/eval_shim.py ] && [ -s $R/evals/swebench/score_docker.py ] || { flog "inputs missing"; echo "ISSUE74 GOLD STOPPED"; exit 4; }
IDS=$($PY -I -c "import json,sys; print(' '.join(json.loads(l)['instance_id'] for l in open(sys.argv[1]) if l.strip()))" $G)
flog "stock arm: $(grep -c . $GS) gold patches; loopback arms: $IDS"
if [ "$DRY" != 1 ]; then
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health); [ "$code" = 000 ] || { flog "a server answers on 23334 ($code): not scoring beside it"; echo "ISSUE74 GOLD STOPPED"; exit 3; }
fi
trap '[ "$DRY" = 1 ] || docker rm -f $NAME >/dev/null 2>&1' EXIT

flog "arm stock: score_docker.py as cells use it"
run $PY $R/evals/swebench/score_docker.py --predictions $GS --out $O/stock/scores.jsonl --run-id gold-stock --max-workers ${JOB_WORKERS:-6} --fresh > $O/stock.log 2>&1
flog "stock: $(tail -n 1 $O/stock.log 2>/dev/null | cut -c1-200)"

flog "build and start the local httpbin"
run docker build -q -t issue74-httpbin:latest $W/httpbin > $O/httpbin-build.log 2>&1 || { flog "image build failed: $(tail -n 3 $O/httpbin-build.log | tr '\n' ' ' | cut -c1-400)"; }
run docker rm -f $NAME >/dev/null 2>&1
run docker run -d --name $NAME issue74-httpbin:latest > $O/httpbin-run.log 2>&1
IP=172.17.0.99
if [ "$DRY" != 1 ]; then
  /usr/bin/sleep 8
  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $NAME 2>/dev/null)
  docker exec $NAME cat /httpbin-versions.txt > $O/httpbin-versions.txt 2>&1
  docker exec $NAME /opt/miniconda3/bin/python -c "
import ssl, urllib.request, json
print('http', urllib.request.urlopen('http://127.0.0.1/get', timeout=10).status)
ctx = ssl.create_default_context(cafile='/certs/server.pem'); ctx.check_hostname = False
print('https', urllib.request.urlopen('https://127.0.0.1/status/200', timeout=10, context=ctx).status)" > $O/httpbin-smoke.log 2>&1
  flog "httpbin at ${IP:-none}: $(tr '\n' ' ' < $O/httpbin-versions.txt | cut -c1-160) | smoke: $(tr '\n' ' ' < $O/httpbin-smoke.log | cut -c1-200)"
fi
if [ -n "$IP" ] && { [ "$DRY" = 1 ] || grep -q "https 200" $O/httpbin-smoke.log; }; then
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
ARGS="stock=$O/stock/docker-score"; for arm in loopback-a loopback-b; do [ -d $O/$arm/docker-score/logs ] && ARGS="$ARGS $arm=$O/$arm/docker-score"; done
[ "$DRY" = 1 ] || /usr/bin/python3 -I $W/gold_summary.py $O/summary.json $ARGS 2>&1 | cut -c1-400 | tee -a $O/driver.log
echo "ISSUE74 GOLD DONE"
