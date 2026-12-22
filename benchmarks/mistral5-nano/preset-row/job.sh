#!/usr/bin/env bash
# README row and chart data of the `nano` preset (Mistral 5 Nano, no MTP, images, 262K) as shipped by the main
# launcher on the v1.0.1 tree: capabilities, the canonical sweep settings (decode_ab, 5 runs, 80 tokens) into
# benchmarks/mistral5-nano/results.json, cold prefill at 32K and 131K, fault counts. The launcher is a frozen copy.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/readme-row-mistral5-nano-arfix}; export FLEET_R=${JOB_R:-/data/fleet-work/promo-snap/m7}
source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
trap fleet_free EXIT
fleet_pages
OUT_REPO=${JOB_REPO:-/data/r9700-rebase-v100}
V="ENV_NAME=sglang-triton36-v101 SGLANG_DIR=/data/sgl-v101 PYTHONPATH=/data/sgl-v101/python"
TAG="v1.0.1+patches"; P=nano; tag=rebench-$P
fleet_up $P $tag $V; rc=$?
[ $rc != 0 ] && { flog "no boot rc=$rc: $(tail -n 4 $FO/$tag.server.log | cut -c1-200 | tr '\n' '|')"; echo "README ROW STOPPED"; exit 2; }
[ "$DRY" = 1 ] && { echo "README ROW DONE"; exit 0; }
L=$FO/$tag.server.log; pid=$(cat $FO/$tag.pid)
flog "all-reduce: $(grep -a -h -oE "All-reduce call path: [^(]*" $L | sort | uniq -c | tr "\n" "|")"
flog "$P served: $(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -E '^(PYTHONPATH|CONDA_DEFAULT_ENV|SGLANG_SHORTCUT_FUSED_READ|SGLANG_MISTRAL5_VISION_STREAM|GPU_MAX_HW_QUEUES)=' | tr '\n' ' ') $(grep -a -oE 'max_total_num_tokens=[0-9]+' $L | sort -u | tr '\n' ' ') $(grep -a -m1 -o -E "'context_length': [0-9]+" $L) $(grep -a -m1 -o -E "'speculative_algorithm': [^,]*" $L) $(grep -a -m1 -oE '\[RDNA4\] wide-residual fused kernels:.{0,60}' $L)"
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1)
flog "$P caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 3 | cut -c1-140 | tr '\n' '|')"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,32768,131072,221184 --runs 5 --maxtok 80 \
   --label "Mistral 5 Nano 95B-A7B (packed MXFP4 experts, hybrid MoE, vision)" --tag "$TAG" --note "canonical sweep settings, preset as shipped, no MTP" \
   --results-json $OUT_REPO/benchmarks/mistral5-nano/results.json --out $FO/$tag.json > $FO/$tag.log 2>&1); rc=$?
flog "$P decode rc=$rc: $(grep -a MEDIAN $FO/$tag.log | cut -c1-70 | tr '\n' '|')"
(cd $R && $PY scripts/bench/prefill_ttft.py --port 23334 --contexts 32768,131072 --runs 1 --label $tag --out $FO/$tag-ttft.json > $FO/$tag-ttft.log 2>&1)
flog "$P cold prefill rc=$?: $(grep -a -E 'tok/s' $FO/$tag-ttft.log | cut -c1-90 | tr '\n' '|')"
flog "$P server log: faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L), tracebacks $(grep -a -c Traceback $L), oom $(grep -a -c -i 'out of memory' $L)"
fleet_down
echo "README ROW DONE"
