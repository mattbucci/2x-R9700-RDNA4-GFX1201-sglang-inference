#!/usr/bin/env bash
# Issue 51, first gate: the MTP head inside the Qwen3.6 FP8 checkpoints as the draft, through upstream's NEXTN path
# (Qwen3_5ForCausalLMMTP in v1.0.0; top-k 1, verify steps + 1 tokens, the qwen4 preset's shape). Per preset six boots
# in the order mtp2, plain, mtp1, mtp3, plain, mtp2: capabilities, decode_ab at four depths (thinking off, ignore_eos,
# 3 runs), one 2,000-token greedy generation (text identity against plain), and on the draft arms the accept probe.
# A preset whose first draft boot fails is skipped after its error is recorded.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue51-qwen36-mtp}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}
trap fleet_free EXIT
fleet_pages
probes(){  # <tag> <contexts> <draft arm: 1 or 0>
  local tag=$1
  flog "$tag pool: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | $(grep -a -m1 -oE 'max_running_requests is capped to [0-9]+[^.]*' $FO/$tag.server.log | cut -c1-130) | spec flags [$(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/cmdline 2>/dev/null | grep -A1 -- '--speculative' | grep -v '^--$' | tr '\n' ' ')]"
  (cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --save $FO/$tag-cap.json > $FO/$tag-cap.log 2>&1); flog "$tag caps rc=$?: $(grep -a -E 'passed|\[FAIL\]' $FO/$tag-cap.log | tail -n 4 | cut -c1-140 | tr '\n' '|')"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $2 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  $PY -I $F/long_gen.py 23334 $FO/$tag-longgen.json > $FO/$tag-longgen.log 2>&1; flog "$tag long generation rc=$?: $(tail -n 1 $FO/$tag-longgen.log | cut -c1-220)"
  if [ $3 = 1 ]; then
    (cd $R && $PY scripts/bench/spec_accept_probe.py --port 23334 --haystack benchmarks/quality/haystack-platypus.txt --doc-chars 24000 --docs-per-size 2 --label $tag --out $FO/$tag-accept.json > $FO/$tag-accept.log 2>&1); flog "$tag accept probe rc=$?: $(grep -a POOLED $FO/$tag-accept.log | cut -c1-160)"
  fi
  flog "$tag server log: accept len mean $(grep -a -oE 'accept len: [0-9.]+' $FO/$tag.server.log | awk '{s+=$3; n++} END {if (n) printf "%.2f over %d lines", s/n, n; else printf "none"}'); cuda graph True $(grep -a -c 'cuda graph: True' $FO/$tag.server.log), False $(grep -a -c 'cuda graph: False' $FO/$tag.server.log); serving-time compiles $(grep -a -c 'to compile after serving started' $FO/$tag.server.log); faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log)"
}
run(){  # <preset> <contexts> <MODEL=...>
  local preset=$1 ctxs=$2 model=$3 arm tag n rc first=1
  for arm in mtp2 plain mtp1 mtp3 plainb mtp2b; do
    tag=$preset-$arm
    if [[ $arm == mtp* ]]; then
      n=${arm:3:1}
      fleet_up $preset $tag $model "EXTRA_ARGS=--speculative-algorithm NEXTN --speculative-num-steps $n --speculative-eagle-topk 1 --speculative-num-draft-tokens $((n + 1))"; rc=$?
    else
      fleet_up $preset $tag $model; rc=$?
    fi
    [ $rc = 2 ] && { flog "GPU fault on $tag: stopping the job"; echo "ISSUE51 QWEN36 MTP STOPPED"; exit 2; }
    if [ $rc != 0 ]; then
      grep -a -B2 -A28 -m1 'Traceback' $FO/$tag.server.log | cut -c1-300 > $FO/$tag.fail.txt
      flog "$tag did not boot: $(grep -a -E '^[A-Za-z_.]*(Error|Exception)' $FO/$tag.server.log | tail -n 2 | cut -c1-260 | tr '\n' '|')"
      [ $first = 1 ] && { flog "$preset: the first draft boot failed, skipping the preset"; return 0; }
      continue
    fi
    first=0
    probes $tag $ctxs $([[ $arm == mtp* ]] && echo 1 || echo 0)
  done
}
run qwen36-27b 128,8192,58000,120000 MODEL=$M/Qwen3.6-27B-FP8
run qwen36-moe 128,8192,58000,120000 MODEL=$M/Qwen3.6-35B-A3B-FP8
fleet_down
echo "ISSUE51 QWEN36 MTP DONE"
