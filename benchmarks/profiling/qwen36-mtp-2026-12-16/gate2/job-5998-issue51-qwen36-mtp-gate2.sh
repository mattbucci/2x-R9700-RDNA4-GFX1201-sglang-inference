#!/usr/bin/env bash
# Issue 51, second gate. The first gate: the checkpoint's own MTP head drafts through upstream's NEXTN path on both
# Qwen3.6 FP8 presets. qwen36-moe: 40.0 / 39.5 / 38.5 / 37.4 tok/s plain against 75.6 / 69 / 54 / 42 at 2 steps and
# 84 / 69 / 60 / 46 at 3 (24 / 7.3K / 52K / 107K input tokens), pool 1.54M -> 1.13M tokens. qwen36-27b: 17.0 -> 32.3
# tok/s, but the pool falls from 279,787 to 48,307 tokens at the preset's memory fraction, because the budget is
# charged 2.67 GB of draft weights of which 2.2 GB is freed after the pools are sized.
# This gate, qwen36-moe (boots mtp3 plain mtp2 mtp2 plain mtp3): decode at 197K and 250K input tokens, the turn-shape
# probe at 48K (cache hits and cold prefill with the draft), a natural-haystack needle grid, free device memory, and
# on the first boot of each arm HumanEval + 164 ARC questions, greedy, thinking off.
# qwen36-27b (boots mtp2 at memory fraction 0.91, plain, mtp2 at 0.91): pool, decode at four depths, the turn probe,
# free device memory.
export FLEET_OUT=${JOB_OUT:-/data/logs/fleet/issue51-qwen36-mtp-gate2}; source ${JOB_F:-/data/fleet-work}/fleet_boot.sh
M=${JOB_MODELS:-$HOME/AI/models}; QD=/data/logs/loopcd/data
trap fleet_free EXIT
fleet_pages
spec(){ echo "--speculative-algorithm NEXTN --speculative-num-steps $1 --speculative-eagle-topk 1 --speculative-num-draft-tokens $(($1 + 1))"; }
headroom(){  # <tag> <stage>
  [ "$DRY" = 1 ] && { flog "$1 free device memory ($2): DRY"; return 0; }
  local out rc; out=$(bash $R/scripts/check_headroom.sh 2>&1); rc=$?
  flog "$1 free device memory ($2): $(echo "$out" | tr '\n' ' ' | cut -c1-260) rc=$rc"
}
common(){  # <tag> <contexts>
  local tag=$1
  flog "$tag pool: $(grep -a -m1 -oE 'max_total_num_tokens=[0-9]+' $FO/$tag.server.log) | $(grep -a -m1 -oE 'chunked_prefill_size=[0-9]+' $FO/$tag.server.log) | $(grep -a -m1 -oE 'available_gpu_mem=[0-9.]+ GB' $FO/$tag.server.log) | flags [$(tr '\0' '\n' < /proc/$(cat $FO/$tag.pid)/cmdline 2>/dev/null | grep -A1 -E -- '--speculative|--mem-fraction-static|--mamba-radix-cache-strategy' | grep -v '^--$' | tr '\n' ' ')]"
  (cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $2 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $FO/$tag-decode.json > $FO/$tag-decode.log 2>&1); flog "$tag decode rc=$?: $(grep -a MEDIAN $FO/$tag-decode.log | cut -c1-70 | tr '\n' '|')"
  headroom $tag "after decode"
  (cd $R && $PY scripts/bench/branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --arms append,append:768,branch,branch:768,repeat --label $tag-48k --out $FO/$tag-48k.json > $FO/$tag-48k.log 2>&1); flog "$tag-48k probe rc=$?"
  while IFS= read -r line; do flog "$tag-48k | $line"; done < <(cut -c1-330 $FO/$tag-48k.log 2>/dev/null | tail -n 5)
}
tail_log(){  # <tag>
  local tag=$1
  flog "$tag server log: accept len mean $(grep -a -oE 'accept len: [0-9.]+' $FO/$tag.server.log | awk '{s+=$3; n++} END {if (n) printf "%.2f over %d lines", s/n, n; else printf "none"}'); serving-time compiles $(grep -a -c 'to compile after serving started' $FO/$tag.server.log); faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $FO/$tag.server.log), tracebacks $(grep -a -c Traceback $FO/$tag.server.log)"
}
up(){  # <preset> <tag> <model> <extra args or empty>
  if [ -n "$4" ]; then fleet_up $1 $2 $3 "EXTRA_ARGS=--enable-cache-report $4"; else fleet_up $1 $2 $3 "EXTRA_ARGS=--enable-cache-report"; fi
  local rc=$?
  [ $rc = 2 ] && { flog "GPU fault on $2: stopping the job"; echo "ISSUE51 GATE2 STOPPED"; exit 2; }
  if [ $rc != 0 ]; then flog "$2 did not boot: $(grep -a -E '^[A-Za-z_.]*(Error|Exception)' $FO/$2.server.log | tail -n 2 | cut -c1-260 | tr '\n' '|')"; fi
  return $rc
}
seen=""
i=0
for arm in mtp3 plain mtp2 mtp2 plain mtp3; do
  i=$((i+1)); tag=moe-$arm-b$i; x=""; [[ $arm == mtp* ]] && x="$(spec ${arm:3:1})"
  up qwen36-moe $tag MODEL=$M/Qwen3.6-35B-A3B-FP8 "$x" || continue
  common $tag 197000,250000
  (cd $R && $PY scripts/eval/needle_haystack_probe.py --port 23334 --tag $tag-needle --haystack benchmarks/quality/haystack-platypus.txt --lengths 8000,58000,131000,197000 --depths 0.1,0.5,0.9 --flush > $FO/$tag-needle.log 2>&1); rc=$?
  [ -f $R/benchmarks/quality/$tag-needle.json ] && mv $R/benchmarks/quality/$tag-needle.json $FO/$tag-needle.json
  flog "$tag needle rc=$rc: $(/usr/bin/python3 -I $F/needle_score.py $FO/$tag-needle.json 2>&1 | cut -c1-420)"
  headroom $tag "after the needle grid"
  if [[ " $seen " != *" $arm "* ]]; then
    seen="$seen $arm"
    (cd $R && $PY scripts/eval/loopcd_quality_probe.py collect --port 23334 --label $tag --data $QD --out $FO/$tag-quality.json --efforts none --workers 1 --max-tokens 2048 --limit 164 > $FO/$tag-quality.log 2>&1); flog "$tag quality collect rc=$?: $(tail -n 2 $FO/$tag-quality.log | cut -c1-200 | tr '\n' '|')"
  fi
  tail_log $tag
done
i=0
for arm in mtp2 plain mtp2; do
  i=$((i+1)); tag=27b-$arm-b$i; x=""; [[ $arm == mtp* ]] && x="$(spec 2) --mem-fraction-static 0.91"
  up qwen36-27b $tag MODEL=$M/Qwen3.6-27B-FP8 "$x" || continue
  common $tag 128,8192,58000,120000
  tail_log $tag
done
fleet_down
if [ "$DRY" != 1 ]; then
  (cd $R && $HOME/miniforge3/envs/sglang-triton36-v100/bin/python scripts/eval/loopcd_quality_probe.py score $FO/moe-*-quality.json --data $QD > $FO/quality-score.log 2>&1); flog "quality score rc=$?: $(tail -n 4 $FO/quality-score.log | cut -c1-200 | tr '\n' '|')"
  for a in mtp2-b3 mtp3-b1; do
    (cd $R && $HOME/miniforge3/envs/sglang-triton36-v100/bin/python scripts/eval/loopcd_quality_probe.py compare $FO/moe-plain-b2-quality.json $FO/moe-$a-quality.json --out $FO/quality-plain-vs-$a.json > $FO/quality-plain-vs-$a.log 2>&1); flog "quality plain vs $a rc=$?: $(tail -n 6 $FO/quality-plain-vs-$a.log | cut -c1-220 | tr '\n' '|')"
  done
fi
echo "ISSUE51 GATE2 DONE"
