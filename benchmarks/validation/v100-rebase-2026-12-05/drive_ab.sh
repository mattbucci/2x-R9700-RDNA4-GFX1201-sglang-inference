#!/bin/bash
# v1.0.0 basic evals: one preset at a time on SGLang v1.0.0 + candidate series.
# rows: name|env assignments|preset|capability flags
R=${AB_REPO:-/data/r9700-rebase-v100}; O=${AB_OUT:-/data/logs/rebase-v100/evals}; PORT=23334
export SGLANG_DIR=${AB_SGLANG_DIR:-/data/sgl-v100} ENV_NAME=${AB_ENV:-sglang-triton36-v100}
PY=/home/letsrtfm/miniforge3/envs/sglang-triton36-v100/bin/python
ROWS=("$@")
[ ${#ROWS[@]} -eq 0 ] && ROWS=(
 "qwen38||qwen38|"
 "qwen38-nospec|QWEN38_SPEC=0|qwen38|"
 "qwen38-loop2|QWEN38_LOOP=2|qwen38|"
 "inkling2|INKLING_LOOPCD=1|inkling2|--skip-video"
 "inkling2-plain|INKLING_SPEC=0 INKLING_LOOPCD=0|inkling2|--skip-video"
 "flint||flint|--skip-vision --skip-video"
 "laguna||laguna|--skip-vision --skip-video"
 "north-mini||north-mini|--skip-vision --skip-video"
 "nemotron-omni||nemotron-omni|"
 "qwen36-moe||qwen36-moe|"
 "gemma4-12b||gemma4-12b|"
)
cleanup(){ bash $R/scripts/free_gpu.sh >/dev/null 2>&1; }
trap cleanup EXIT
for row in "${ROWS[@]}"; do
  IFS='|' read -r name envs preset flags <<< "$row"
  echo "=== $name ($(date +%H:%M:%S))"
  cleanup; sleep 20
  log=$O/$name-server.log
  ( cd $R && env $envs PORT=$PORT setsid bash scripts/launch.sh $preset > $log 2>&1 < /dev/null ) &
  ok=0
  for i in $(seq 1 600); do
    if grep -q "fired up" $log 2>/dev/null; then ok=1; break; fi
    if [ $i -gt 20 ] && ! pgrep -f "sglang.launch_server" >/dev/null; then break; fi
    sleep 3
  done
  if [ $ok = 1 ]; then
    n=0; for i in $(seq 1 30); do [ "$(curl -s -m 25 -o /dev/null -w '%{http_code}' localhost:$PORT/health)" = 200 ] && n=$((n+1)) || n=0; [ $n -ge 3 ] && break; sleep 2; done
    [ $n -ge 3 ] || ok=0
  fi
  if [ $ok != 1 ]; then
    echo "  BOOT FAIL: $(grep -E 'Error|error:|Traceback' $log | tail -3 | tr '\n' ' ' | cut -c1-400)"
    echo "{\"name\":\"$name\",\"boot\":false}" > $O/$name-cap.json
    continue
  fi
  echo "  booted; active lines: $(grep -ciE 'active|\[RDNA4\]' $log)"
  $PY $R/scripts/eval/validate_capabilities.py --port $PORT $flags --save $O/$name-cap.json --tag v100-$name > $O/$name-cap.txt 2>&1
  grep -E "\[(PASS|FAIL|SKIP)\]|passed in" $O/$name-cap.txt | sed 's/^/  /' | cut -c1-200
  $PY -I /data/rebase-v100/evals/speed.py $PORT $O/$name-speed.json 2>&1 | tail -1 | sed 's/^/  speed: /'
done
echo "=== ALL DONE ($(date +%H:%M:%S))"
