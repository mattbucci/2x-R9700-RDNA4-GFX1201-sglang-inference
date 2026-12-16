#!/usr/bin/env bash
# Issue 53: decode graphs on the presets that still launch eager. Per preset three boots in the order graph, eager,
# graph (FORCE_CUDA_GRAPH=1 is the graph arm, DISABLE_CUDA_GRAPH=1 the eager one); each boot runs the capability
# probes, decode_ab at three or four depths (thinking off, ignore_eos, 3 runs) and one 2,000-token greedy generation.
# The AWQ checkpoints of qwen36-27b and qwen3vl-32b are no longer on disk: those two run their FP8 checkpoints.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue53-graph-ab}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-~/AI/models}
trap fleet_free EXIT
fleet_pages
run(){
  local preset=$1 ctxs=$2 arm tag e rc; shift 2
  for arm in g1 e2 g3; do
    tag=$preset-$arm; e=DISABLE_CUDA_GRAPH=1; [[ $arm == g* ]] && e=FORCE_CUDA_GRAPH=1
    fleet_up $preset $tag $e "$@"; rc=$?
    [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE53 GRAPH AB STOPPED"; exit 2; }
    [ $rc != 0 ] && continue
    flog "$tag graph flags on the command line: [$(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/cmdline | grep -- '-cuda-graph' | tr '\n' ' ')]"
    (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 4 | cut -c1-140 | tr '\n' '|')"
    (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $ctxs --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
    $PY -I $F/long_gen.py 23334 $FO/$tag-longgen.json > $FO/$tag-longgen.log 2>&1; flog "$tag long generation rc=$?: $(tail -n 1 $FO/$tag-longgen.log | cut -c1-220)"
    flog "$tag decode batches logged: cuda graph True $(grep -a -c 'cuda graph: True' $FO/$tag.server.log), False $(grep -a -c 'cuda graph: False' $FO/$tag.server.log)"
    flog "$tag server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c 'Traceback' $FO/$tag.server.log)"
  done
}
run gemma4-12b 128,8192,32768
run qwen36-27b 128,8192,32768,197000 MODEL=$M/Qwen3.6-27B-FP8
run qwen3vl-32b 128,8192,24000 MODEL=$M/Qwen3-VL-32B-FP8
fleet_down
/usr/bin/python3 -I $F/graph_ab_summary.py $FO $FO/summary.json gemma4-12b qwen36-27b qwen3vl-32b 2>&1 | cut -c1-300
echo "ISSUE53 GRAPH AB DONE"
