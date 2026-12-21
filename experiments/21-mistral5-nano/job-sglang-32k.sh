#!/usr/bin/env bash
# Mistral 5 Nano on SGLang (issue #82), bring-up on gfx1201 from the port branch (worktree wt-ml5 = v1.0.1 series +
# the upstream model/gfx950 enablement diff + RDNA4 paths). Step 1: packed MXFP4 expert kernel against a PyTorch
# reference. Step 2: boot TP=2, eager, 8K context, BF16 KV, no MTP; three chat probes; decode at 128 / 6K.
export FLEET_OUT=${JOB_OUT:-logs/mistral5-sglang-32k}; source ${JOB_F:-work}/fleet_boot.sh
W=work/nemochonk; VPY=$HOME/miniforge3/envs/sglang-triton36-v101/bin/python; P=23334
stop(){ [ -n "${SPID:-}" ] && kill -TERM -- -$SPID 2>/dev/null; sleep 8; [ -n "${SPID:-}" ] && kill -KILL -- -$SPID 2>/dev/null; fleet_free; }
trap stop EXIT
vram(){ for d in 0000:03:00.0 0000:07:00.0; do echo -n "$(( $(cat /sys/bus/pci/devices/$d/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 )) MiB "; done; }
fleet_pages; fleet_down
[ "$DRY" = 1 ] && { flog "DRY"; echo "MISTRAL5 SGLANG BRINGUP DONE"; exit 0; }
export TRITON_CACHE_DIR=cache/triton/cache
if [ "${JOB_SKIP_KERNEL:-1}" != 1 ]; then
  (cd $W/work2 && HIP_VISIBLE_DEVICES=0 timeout 900 $VPY -I test_expert_kernel.py > $FO/kernel-test.log 2>&1); flog "expert kernel rc=$?: $(grep -a -E 'T=|M=1|KERNEL TEST|Error' $FO/kernel-test.log | tail -n 7 | cut -c1-150 | tr '\n' '|')"
fi
L=$FO/server.log
( exec 9>&-; cd $W/work2 && exec env SGLANG_MISTRAL5_TEXT_ONLY=${JOB_TEXT_ONLY:-1} PYTHONPATH=$W/wt-ml5/python setsid $VPY -m sglang.launch_server $(cat $W/work2/nano32k.args) ${JOB_EXTRA_ARGS:-} > $L 2>&1 < /dev/null ) &
SPID=$!; t0=$(date +%s); ok=0
while [ $(( $(date +%s) - t0 )) -lt ${JOB_BOOT_S:-1800} ]; do
  kill -0 $SPID 2>/dev/null || break
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$P/health)" = 200 ] && { ok=1; break; }
  sleep 5
done
flog "boot ok=$ok after $(( $(date +%s) - t0 )) s; VRAM $(vram)"
flog "resolved: $(grep -a -o -E "launch defaults: \{[^}]*\}" $L | tail -n 1 | cut -c1-400) $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $L)"
if [ $ok != 1 ]; then flog "BOOT FAIL: $(grep -a -v 'Ignore import error' $L | grep -a -E 'Error|Traceback|NotImplemented|out of memory|fault|File "' | tail -n 14 | cut -c1-230 | tr '\n' '|')"; echo "MISTRAL5 SGLANG BRINGUP STOPPED"; exit 1; fi
i=0
for q in "What is 17 + 25? Answer with the number only." "List the prime numbers below 60, then give their sum." "Write a Python function that merges two sorted lists without using sort, with a short test."; do
  i=$((i+1))
  /usr/bin/python3 -I -c 'import json,sys; print(json.dumps({"model":"nemochonk-nano","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":400,"temperature":0}))' "$q" > $FO/chat$i.req.json
  curl -s -m 600 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d @$FO/chat$i.req.json > $FO/chat$i.json
  flog "chat$i: $(/usr/bin/python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); c=r["choices"][0]; m=c["message"]; print(r.get("usage",{}).get("completion_tokens"), c.get("finish_reason"), "reasoning:", repr((m.get("reasoning_content") or "")[:120]), "content:", repr((m.get("content") or "")[:260]))' $FO/chat$i.json 2>&1 | cut -c1-520) $(head -c 300 $FO/chat$i.json | grep -a -o '"message":"[^"]*"' | cut -c1-250)"
done
(cd $R && $PY scripts/bench/decode_ab.py --port $P --contexts ${JOB_CTX:-128,8192,24576} --runs 3 --maxtok 120 --label sglang-nano --out $FO/decode.json > $FO/decode.log 2>&1)
flog "decode rc=$?: $(grep -a MEDIAN $FO/decode.log | cut -c1-110 | tr '\n' '|')"
(cd $R && $PY scripts/eval/validate_capabilities.py --port $P > $FO/caps.log 2>&1); flog "caps rc=$?: $(tail -n 12 $FO/caps.log | cut -c1-160 | tr "\n" "|")"
(cd $R && $PY scripts/bench/prefill_ttft.py --port $P --runs 1 --label sglang-nano > $FO/prefill.log 2>&1); flog "prefill rc=$?: $(tail -n 8 $FO/prefill.log | cut -c1-160 | tr "\n" "|")"
flog "VRAM after: $(vram); log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
echo "MISTRAL5 SGLANG BRINGUP DONE"
