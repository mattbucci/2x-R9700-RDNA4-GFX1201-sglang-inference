#!/usr/bin/env bash
# Baseline for the Mistral 5 Nano SGLang port (issue #82): the ROCm branch of Mistral's vLLM fork (validated by its
# author on 2x R9700), built in env vllm-mistral5-rocm (ROCm 10.0 pip SDK, torch 2.13, Triton 3.8), launch settings as
# in that branch's pull request (TP=2, 32K context, images off, MTP 3 unless JOB_MTP=0). Measures boot, VRAM, three
# coherence prompts, decode and cold prefill. A reference run: vLLM is not the serving engine of this repository.
export FLEET_OUT=${JOB_OUT:-logs/mistral5-vllm-baseline}; source ${JOB_F:-work}/fleet_boot.sh
E=$HOME/miniforge3/envs/vllm-mistral5-rocm/bin; M=models/NemoChonk-Nano-95B-A7B-Preview; P=23335
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$d $(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB  "; done; }
stop(){ [ -n "${SPID:-}" ] && kill -TERM -- -$SPID 2>/dev/null; sleep 10; [ -n "${SPID:-}" ] && kill -KILL -- -$SPID 2>/dev/null; fleet_free; }
trap stop EXIT
fleet_pages; fleet_down
for mtp in ${JOB_MTP:-3 0}; do
  tag=vllm-mtp$mtp; L=$FO/$tag.server.log
  spec=(); [ "$mtp" != 0 ] && spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $mtp}")
  flog "boot $tag"
  if [ "$DRY" = 1 ]; then flog "DRY: vllm serve $M tp2 ${spec[*]}"; continue; fi
  ( exec 9>&-; cd work/nemochonk && exec env -u LD_LIBRARY_PATH -u PYTHONPATH HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=cache/triton-vllm-mistral5 \
      VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True PATH=$E:$PATH \
      setsid $E/vllm serve $M --served-model-name nemochonk-nano --port $P --tokenizer-mode mistral --config-format mistral --load-format mistral \
      --tensor-parallel-size 2 "${spec[@]}" --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
      --max-model-len 32768 --max-num-batched-tokens 1024 --max-num-seqs 4 --max-logprobs 0 --kv-cache-memory-bytes 1048576000 \
      --limit-mm-per-prompt '{"image": 0}' \
      --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}' > $L 2>&1 < /dev/null ) &
  SPID=$!; t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt ${JOB_BOOT_S:-3000} ]; do
    kill -0 $SPID 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$P/health)" = 200 ] && { ok=1; break; }
    sleep 10
  done
  flog "$tag boot ok=$ok after $(( $(date +%s) - t0 )) s; VRAM $(vram)"
  if [ $ok != 1 ]; then flog "$tag BOOT FAIL: $(grep -a -E 'Error|Traceback|NotImplemented|out of memory|fault' $L | tail -n 6 | cut -c1-260 | tr '\n' '|')"; kill -TERM -- -$SPID 2>/dev/null; sleep 20; kill -KILL -- -$SPID 2>/dev/null; fleet_down; continue; fi
  i=0
  for q in "List the prime numbers below 60, then give their sum." "Write a Python function that merges two sorted lists without using sort, with a short test." "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. What does the ball cost? Explain briefly."; do
    i=$((i+1))
    /usr/bin/python3 -I -c 'import json,sys; print(json.dumps({"model":"nemochonk-nano","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":600,"temperature":1.0,"top_p":1.0,"min_p":0.005,"reasoning_effort":"low"}))' "$q" > $FO/$tag-chat$i.req.json
    curl -s -m 300 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d @$FO/$tag-chat$i.req.json > $FO/$tag-chat$i.json
    flog "$tag chat$i: $(/usr/bin/python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); c=r["choices"][0]; print(r.get("usage"), c.get("finish_reason"), repr((c["message"].get("content") or "")[:220]))' $FO/$tag-chat$i.json 2>&1 | cut -c1-420)"
  done
  (cd $R && $PY scripts/bench/decode_ab.py --port $P --contexts 128,8192,24576 --runs 3 --maxtok 200 --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1)
  flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-90 | tr '\n' '|') $(tail -n 2 $FO/$tag-decode.log | cut -c1-200 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/prefill_ttft.py --port $P --contexts 8192,24576 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
  flog "$tag cold prefill rc=$?: $(grep -a -E 'prefill|tok/s' $FO/$tag-ttft.log | cut -c1-110 | tr '\n' '|')"
  flog "$tag VRAM after: $(vram); log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
  kill -TERM -- -$SPID 2>/dev/null; sleep 20; kill -KILL -- -$SPID 2>/dev/null; SPID=; fleet_down
done
echo "MISTRAL5 VLLM BASELINE DONE"
