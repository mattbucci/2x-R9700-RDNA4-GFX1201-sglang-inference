#!/usr/bin/env bash
# Mistral 5 Nano on SGLang (issue #82): is a greedy request repeatable once the MoE router sorts its experts with
# a stable sort (torch.topk(sorted=False) returned them in a changing order)? FP8 KV, memory fraction 0.95, the
# PyTorch block chains (fused kernels off). Arms (tag:graph or eager:trace 0/1:rccl 0/1:stable router 0/1): per arm
# the per-position
# logprob probe on a 29-token prompt and on a prompt of several prefill chunks; the trace arm also writes per-stage
# bit checksums of every forward (SGLANG_SHORTCUT_TRACE) and compares the repeated requests stage by stage.
export FLEET_OUT=${JOB_OUT:-logs/mistral5-sglang-stable-router-repeat}; source ${JOB_F:-work}/fleet_boot.sh
W=work/nemochonk; VPY=$HOME/miniforge3/envs/sglang-triton36-v101/bin/python; P=23334
TREE=${JOB_TREE:-work/snap/f2a0cae595}
stop(){ [ -n "${SPID:-}" ] && kill -TERM -- -$SPID 2>/dev/null; sleep 8; [ -n "${SPID:-}" ] && kill -KILL -- -$SPID 2>/dev/null; SPID=; fleet_free; }
trap stop EXIT
fleet_pages; fleet_down
[ -d $TREE/python/sglang ] || { flog "no tree $TREE"; exit 1; }
[ "$DRY" = 1 ] && { flog "DRY tree $TREE"; echo "MISTRAL5 REPEAT BISECT DONE"; exit 0; }
export TRITON_CACHE_DIR=cache/triton/cache
for arm in ${JOB_ARMS:-stable-graph:graph:0:0:1 topk-graph:graph:0:0:0 stable-eager-trace:eager:1:0:1 stable-mtp3-graph:graph:0:0:1:3}; do
  IFS=: read -r tag gk trace rccl stable steps <<< "$arm"; L=$FO/$tag.server.log
  spec=""; mf=${JOB_MF:-0.95}; [ "${steps:-0}" != 0 ] && { spec="--speculative-algorithm NEXTN --speculative-num-steps $steps --speculative-eagle-topk 1 --speculative-num-draft-tokens $((steps+1))"; mf=0.955; }
  ar=""; [ "${rccl:-0}" = 1 ] && ar="--disable-custom-all-reduce"
  gf="--disable-prefill-cuda-graph --cuda-graph-max-bs-decode 1"; [ "$gk" = eager ] && gf="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
  sed "s/KVDTYPE/${JOB_KV:-fp8_e4m3}/; s/MEMFRAC/$mf/; s/GRAPHFLAGS/$gf/" $W/work2/nano262k-tpl2.args > $FO/$tag.args
  # A new trace directory per run: nothing of an earlier run is removed or reused.
  TD=$FO/$tag-trace-$(date +%H%M%S); tenv=""; [ "$trace" = 1 ] && { mkdir -p $TD/short $TD/chunks; tenv="SGLANG_SHORTCUT_TRACE=$TD/t"; }
  ( exec 9>&-; cd $W/work2 && NANO_TREE=$TREE source $W/work2/nano_env.sh && exec env SGLANG_MISTRAL5_TEXT_ONLY=1 SGLANG_SHORTCUT_FUSED_BLOCK_OPS=${JOB_FUSED:-0} SGLANG_SHORTCUT_STABLE_ROUTER_TIES=${stable:-1} $tenv ${JOB_ENV:-} PYTHONPATH=$TREE/python setsid $VPY -m sglang.launch_server $(cat $FO/$tag.args) $ar $spec ${JOB_EXTRA_ARGS:-} > $L 2>&1 < /dev/null ) &
  SPID=$!; t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt ${JOB_BOOT_S:-900} ]; do
    kill -0 $SPID 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' -m 10 http://127.0.0.1:$P/health)" = 200 ] && { ok=1; break; }
    sleep 5
  done
  flog "$tag boot ok=$ok after $(( $(date +%s) - t0 )) s; $(grep -a -oE 'max_total_num_tokens=[0-9]+' $L | sort -u | tr '\n' ' ') $(grep -a -oE 'available_gpu_mem=[0-9.]+ GB' $L | tail -n 1); fused line: $(grep -a -c 'wide-residual fused kernels' $L); stable-router lines: $(grep -a -c 'shortcut MoE router: stable sort' $L); all-reduce path: $(grep -a -oE 'All-reduce call path: [^(]*' $L | sort | uniq -c | tr '\n' ' ')"
  if [ $ok != 1 ]; then flog "$tag BOOT FAIL: $(grep -a -v 'Ignore import error' $L | grep -a -E 'Error|Traceback|NotImplemented|out of memory|fault|File "' | tail -n 16 | cut -c1-230 | tr '\n' '|')"; stop; sleep 20; continue; fi
  # The server keeps its trace files open in append mode: truncate and copy them, never remove or rename.
  [ "$trace" = 1 ] && { for f in $TD/t.[0-9]*.jsonl; do [ -f "$f" ] && : > "$f"; done; reps=4; mt=8; } || { reps=${JOB_REPEATS:-8}; mt=24; }
  /usr/bin/python3 -I $W/work2/logprob_repeat_probe.py --port $P --repeats $reps --max-tokens $mt --label nano-$tag-short --out $FO/$tag-short.json > $FO/$tag-short.log 2>&1
  flog "$tag short prompt rc=$?: $(cut -c1-600 $FO/$tag-short.log | tr '\n' '|')"
  if [ "$trace" = 1 ]; then
    for f in $TD/t.[0-9]*.jsonl; do [ -f "$f" ] && cp "$f" $TD/short/ && : > "$f"; done
    /usr/bin/python3 -I $W/work2/trace_diff.py $TD/short/*.jsonl > $FO/$tag-trace-short.diff 2>&1; flog "$tag trace, short prompt: $(cut -c1-700 $FO/$tag-trace-short.diff | tr '\n' '|')"
  fi
  /usr/bin/python3 -I $W/work2/logprob_repeat_probe.py --port $P --repeats $(( reps > 6 ? 6 : reps )) --max-tokens $(( mt > 12 ? 12 : mt )) --pad-words 1500 --label nano-$tag-chunks --out $FO/$tag-chunks.json > $FO/$tag-chunks.log 2>&1
  flog "$tag multi-chunk prompt rc=$?: $(cut -c1-600 $FO/$tag-chunks.log | tr '\n' '|')"
  if [ "$trace" = 1 ]; then
    for f in $TD/t.[0-9]*.jsonl; do [ -f "$f" ] && cp "$f" $TD/chunks/; done
    /usr/bin/python3 -I $W/work2/trace_diff.py $TD/chunks/*.jsonl > $FO/$tag-trace-chunks.diff 2>&1; flog "$tag trace, multi-chunk prompt: $(cut -c1-700 $FO/$tag-trace-chunks.diff | tr '\n' '|')"
  fi
  [ "$trace" = 1 ] || { /usr/bin/python3 -I $W/work2/greedy_repeat_probe.py --port $P --repeats 6 --label nano-$tag --out $FO/$tag-repeat.json > $FO/$tag-repeat.log 2>&1; flog "$tag text repeat rc=$?: $(cut -c1-330 $FO/$tag-repeat.log | tr '\n' '|')"; }
  flog "$tag log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
  stop; sleep 30
done
echo "MISTRAL5 STABLE ROUTER REPEAT DONE"
