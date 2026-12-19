#!/usr/bin/env bash
# Issue 78, owner approved: the qwen4 preset serves the Dec 7 MTP head at 2 steps. swap_head.sh hard-linked the three
# verified Dec 7 shards into the served copy (the first head stays at Qwen4-35B-A3B-FP8-mtp-first), so the preset
# boots it with no model override. One boot of the preset as shipped from the live tree: identity (model path,
# 2 steps), capabilities, the 40 recorded omp turns of job 6400 (turn_accept.py: greedy 256 tokens + recorded
# sampling 1,024), paired against job 6400's old-head (b6) and Dec 7 head (b5) boots at 2 steps, and a closing
# 128-token decode. Pass: accepted tokens a cycle at the Dec 7 head's level, above the old head's.
# JOB_S: stub dir for a CPU dry run; JOB_MODELS: stub models dir.
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/mtp1207}
LG=${JOB_LOGS:-/data/logs/qwen4}; O=${JOB_O:-$LG/mtp1207}; P=${JOB_PROMPTS:-/data/logs/qwen4/tune/sweep1/prompts}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python; U=/usr/bin/python3
MD=${JOB_MODELS:-/data/models}; M=$MD/Qwen4-35B-A3B-FP8; tag=preset-gate; B=$LG/mtp1207-$tag
for s in 31 32 33; do f=model-000$s-of-00033.safetensors
  [ "$(stat -c %i $M/$f 2>/dev/null)" = "$(stat -c %i $MD/Qwen4-35B-A3B-mtp1207-FP8/$f 2>/dev/null)" ] || {
    echo "ISSUE78 GATE REFUSED: $M/$f is not the Dec 7 shard (run swap_head.sh first)"; exit 1; }
done
probes="grep -a -q \"'model_path': '$M'\" $B/server.log && grep -a -q \"'speculative_num_steps': 2\" $B/server.log || { echo 'IDENTITY GATE FAILED'; exit 1; }
(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --max-tokens-thinking 2048 --skip-video --save $O/$tag-cap.json > $O/$tag-cap.log 2>&1); echo \"caps rc=\$?: \$(grep -a -E 'passed' $O/$tag-cap.log | tail -n 1 | cut -c1-80)\"
$U -I $W/turn_accept.py 23334 $P $O/$tag-turns.json > $O/$tag-turns.log 2>&1; echo \"turns rc=\$?: \$(tail -n 1 $O/$tag-turns.log | cut -c1-260)\"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --think-off --label $tag-tail --out $O/$tag-tail.json > $O/$tag-tail.log 2>&1); echo \"tail rc=\$?: \$(grep -a MEDIAN $O/$tag-tail.log | cut -c1-60)\""
BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_TRIES=3 FAST_MS=40 SKIP_PROBES=1 \
  EXTRA_PROBES="$probes" bash $S/boot_probe.sh mtp1207-$tag
echo "[$tag] boot rc=$? | $(grep -a 'fast check' $B/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | accept len mean $(grep -a -oE 'accept len: [0-9.]+' $B/server.log 2>/dev/null | awk '{s+=$3; n++} END {if (n) printf "%.2f over %d lines", s/n, n}') | faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $B/server.log 2>/dev/null)"
tail -n 6 $B/extra.log 2>/dev/null | cut -c1-320 | sed "s/^/[$tag] /"
for ref in old2-b6 new2-b5; do
  echo "== $ref vs $tag"
  [ -s $O/$ref-turns.json ] && [ -s $O/$tag-turns.json ] && $U -I $W/turn_accept.py --compare $O/$ref-turns.json $O/$tag-turns.json --out $O/turns-$ref-vs-$tag.json 2>&1 | cut -c1-260
done
echo "ISSUE78 PRESET GATE DONE"
