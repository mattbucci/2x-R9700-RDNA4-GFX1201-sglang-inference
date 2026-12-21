#!/usr/bin/env bash
# Mistral 5 Nano on SGLang (issue #82): first GPU run of MTP on gfx1201.
# Step 0: the Triton GDP kernel tests on one card (verify kernel, decode graph bit-exactness).
# Then arms at 262K context, 270K-token pool request, one running request, text-only
# (tag:kv dtype:mem fraction:graph key:MTP steps). Per arm: three greedy chat probes (sha against the
# non-MTP boots), decode rows at 128 / 32K / 131K, accept length from the server log.
export FLEET_OUT=${JOB_OUT:-logs/mistral5-sglang-mtp}; source ${JOB_F:-work}/fleet_boot.sh
W=work/nemochonk; VPY=$HOME/miniforge3/envs/sglang-triton36-v101/bin/python; P=23334
TREE=${JOB_TREE:-sglang}
stop(){ [ -n "${SPID:-}" ] && kill -TERM -- -$SPID 2>/dev/null; sleep 8; [ -n "${SPID:-}" ] && kill -KILL -- -$SPID 2>/dev/null; SPID=; fleet_free; }
trap stop EXIT
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB "; done; }
fleet_pages; fleet_down
[ -d $TREE/python/sglang ] || { flog "no tree $TREE"; exit 1; }
[ "$DRY" = 1 ] && { flog "DRY tree $TREE"; echo "MISTRAL5 SGLANG MTP DONE"; exit 0; }
export TRITON_CACHE_DIR=cache/triton/cache
T=$TREE/test/registered/unit/models/test_nemotron_shortcut_gdp_kernels.py
if [ "${JOB_SKIP_KTEST:-0}" != 1 ]; then
  for k in "TestGDPTritonKernels and not cuda_graph" "TestGDPTritonKernels and cuda_graph"; do
    n=$(echo "$k" | tr ' ' '_')
    (cd $W/work2 && HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$TREE/python timeout 900 $VPY -m pytest -q -p no:cacheprovider -o addopts="" --rootdir $TREE $T -k "$k" > $FO/ktest-$n.log 2>&1)
    flog "kernel tests [$k] rc=$?: $(tail -n 1 $FO/ktest-$n.log | cut -c1-200)"
  done
  sleep 10
fi
for arm in ${JOB_ARMS:-mtp3-eager-fp8:fp8_e4m3:0.95:eager:3 mtp3-graph-fp8:fp8_e4m3:0.95:graph:3 mtp2-graph-fp8:fp8_e4m3:0.95:graph:2}; do
  IFS=: read -r tag kv mf gk steps <<< "$arm"; L=$FO/$tag.server.log
  case $gk in eager) gf="--disable-decode-cuda-graph --disable-prefill-cuda-graph" ;; *) gf="--disable-prefill-cuda-graph --cuda-graph-max-bs-decode 1" ;; esac
  sed "s/KVDTYPE/$kv/; s/MEMFRAC/$mf/; s/GRAPHFLAGS/$gf/" $W/work2/nano262k-tpl2.args > $FO/$tag.args
  spec="--speculative-algorithm NEXTN --speculative-num-steps $steps --speculative-eagle-topk 1 --speculative-num-draft-tokens $((steps+1))"
  ( exec 9>&-; cd $W/work2 && exec env SGLANG_MISTRAL5_TEXT_ONLY=${JOB_TEXT_ONLY:-1} ${JOB_ENV:-} PYTHONPATH=$TREE/python setsid $VPY -m sglang.launch_server $(cat $FO/$tag.args) $spec ${JOB_EXTRA_ARGS:-} > $L 2>&1 < /dev/null ) &
  SPID=$!; t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt ${JOB_BOOT_S:-1800} ]; do
    kill -0 $SPID 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$P/health)" = 200 ] && { ok=1; break; }
    sleep 5
  done
  flog "$tag boot ok=$ok after $(( $(date +%s) - t0 )) s; VRAM $(vram); $(grep -a -oE 'max_total_num_tokens=[0-9]+' $L | sort -u | tr '\n' ' ') $(grep -a -oE 'available_gpu_mem=[0-9.]+ GB' $L | tail -n 1); mamba: $(grep -a -m1 -oE 'Mamba Cache is allocated.{0,80}' $L); graph lines: $(grep -a -c -i 'CUDA graph end' $L)"
  if [ $ok != 1 ]; then flog "$tag BOOT FAIL: $(grep -a -v 'Ignore import error' $L | grep -a -E 'Error|Traceback|NotImplemented|out of memory|fault|File "' | tail -n 18 | cut -c1-230 | tr '\n' '|')"; stop; sleep 20; continue; fi
  i=0
  for q in "What is 17 + 25? Answer with the number only." "List the prime numbers below 60, then give their sum." "Write a Python function that merges two sorted lists without using sort, with a short test."; do
    i=$((i+1))
    /usr/bin/python3 -I -c 'import json,sys; print(json.dumps({"model":"nemochonk-nano","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":400,"temperature":0}))' "$q" > $FO/$tag-chat$i.req.json
    curl -s -m 600 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d @$FO/$tag-chat$i.req.json > $FO/$tag-chat$i.json
    flog "$tag chat$i: $(/usr/bin/python3 -I -c 'import json,sys,hashlib; r=json.load(open(sys.argv[1])); c=r["choices"][0]; m=c["message"]; t=(m.get("reasoning_content") or "")+"|"+(m.get("content") or ""); print(r.get("usage",{}).get("completion_tokens"), c.get("finish_reason"), "sha", hashlib.sha256(t.encode()).hexdigest()[:10], "content:", repr((m.get("content") or "")[:150]))' $FO/$tag-chat$i.json 2>&1 | cut -c1-300)"
  done
  if grep -a -q Traceback $L; then flog "$tag TRACEBACK after chats: $(grep -a -v 'Ignore import error' $L | grep -a -E 'Error|NotImplemented|out of memory|File "' | tail -n 14 | cut -c1-230 | tr '\n' '|')"; stop; sleep 20; continue; fi
  (cd $R && $PY scripts/bench/decode_ab.py --port $P --contexts ${JOB_CTX:-128,32768,131072} --runs 2 --maxtok 240 --label nano-$tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  flog "$tag accept: $(grep -a 'Decode batch' $L | grep -a -oE 'accept len: [0-9.]+' | awk '{s+=$3; n++} END{if(n) printf "mean %.2f over %d lines", s/n, n; else print "no accept lines"}')"
  flog "$tag VRAM after: $(vram); log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
  stop; sleep 30
done
echo "MISTRAL5 SGLANG MTP DONE"
