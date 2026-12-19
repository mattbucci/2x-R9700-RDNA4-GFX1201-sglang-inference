#!/usr/bin/env bash
# Issue 78: Qwen4's FP8 release replaced its MTP head on Dec 7 (commit aeea6b31, shards 31 to 33). The local copy
# predates it: the sha256 of its three shards are the pre-Dec 7 LFS ids. A tensor diff of the three shards: all 1,565
# mtp.* tensors changed (median relative RMS 0.34 over the 797 weights, the draft layer's own 256 experts included)
# and every main-model tensor is byte-identical, so the target model is the same and this is a speed A/B.
# The new head: /data/models/Qwen4-35B-A3B-mtp1207-FP8 (links to the base copy + the three verified shards).
# Boots, preset as shipped from the live tree: old2 new2 new3 old3 new2 old2 (2 steps in both orders, 3 steps once).
# Each boot: the paired accept probe (greedy, thinking off, short tasks + documents of 30K, 220K and 450K characters;
# the second 2-step pair reads a second document set), decode at four depths, and 40 recorded omp turns (24K to 126K
# tokens, the #76 replay set) replayed as exact token ids, one greedy continuation of 256 tokens and one at the
# recorded sampling of 1,024 (turn_accept.py). Capabilities on the first boot of each head.
# JOB_S points at a stub directory for a CPU dry run.
S=${JOB_S:-/data/qwen4-work/scripts}; W=${JOB_W:-/data/qwen4-work/mtp1207}
LG=${JOB_LOGS:-/data/logs/qwen4}; O=$LG/mtp1207; P=${JOB_PROMPTS:-/data/logs/qwen4/tune/sweep1/prompts}; mkdir -p $O
R=/data/r9700-rebase-v100; PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python; U=/usr/bin/python3
OLD=/data/models/Qwen4-35B-A3B-FP8; NEW=/data/models/Qwen4-35B-A3B-mtp1207-FP8
i=0; seen=""
for arm in old2 new2 new3 old3 new2 old2; do
  i=$((i+1)); head=${arm:0:3}; steps=${arm:3:1}; tag=$arm-b$i; B=$LG/mtp1207-$tag
  case $head in old) model=$OLD ;; new) model=$NEW ;; esac
  off=0; [ $i -ge 5 ] && off=700000
  caps=":"
  if [[ " $seen " != *" $head "* ]]; then
    seen="$seen $head"
    caps="(cd $R && $PY scripts/eval/validate_capabilities.py --port 23334 --max-tokens-thinking 2048 --skip-video --save $O/$tag-cap.json > $O/$tag-cap.log 2>&1); echo \"caps rc=\$?: \$(grep -a -E 'passed' $O/$tag-cap.log | tail -n 1 | cut -c1-80)\""
  fi
  probes="grep -a -q \"'model_path': '$model'\" $B/server.log && grep -a -q \"'speculative_num_steps': $steps\" $B/server.log || { echo 'IDENTITY GATE FAILED'; exit 1; }
$caps
(cd $R && $PY scripts/bench/spec_accept_probe.py --port 23334 --haystack benchmarks/quality/haystack-platypus.txt --doc-chars 30000,220000,450000 --doc-offset $off --label $tag --out $O/$tag-accept.json > $O/$tag-accept.log 2>&1); echo \"accept probe rc=\$?: \$(grep -a POOLED $O/$tag-accept.log | cut -c1-200)\"
(cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128,8192,58000,120000 --runs 3 --maxtok 128 --think-off --ignore-eos --label $tag --out $O/$tag-decode.json > $O/$tag-decode.log 2>&1); echo \"decode rc=\$?: \$(grep -a MEDIAN $O/$tag-decode.log | cut -c1-70 | tr '\n' '|')\"
$U -I $W/turn_accept.py 23334 $P $O/$tag-turns.json > $O/$tag-turns.log 2>&1; echo \"turns rc=\$?: \$(tail -n 1 $O/$tag-turns.log | cut -c1-260)\""
  BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_TRIES=3 FAST_MS=40 SKIP_PROBES=1 \
    EXTRA_PROBES="$probes" bash $S/boot_probe.sh mtp1207-$tag MODEL=$model QWEN4_MTP_STEPS=$steps
  echo "[$tag] boot rc=$? | $(grep -a 'fast check' $B/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | $(grep -a -o -m1 -E 'max_total_num_tokens=[0-9]+' $B/server.log 2>/dev/null) | accept len mean $(grep -a -oE 'accept len: [0-9.]+' $B/server.log 2>/dev/null | awk '{s+=$3; n++} END {if (n) printf "%.2f over %d lines", s/n, n}') | faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $B/server.log 2>/dev/null)"
  tail -n 8 $B/extra.log 2>/dev/null | cut -c1-320 | sed "s/^/[$tag] /"
done
# control first: old head against new head at equal steps, both boot orders at 2 steps; then 2 against 3 steps on the new head
for pr in "old2-b1 new2-b2" "old2-b6 new2-b5" "old3-b4 new3-b3" "new2-b2 new3-b3" "new2-b5 new3-b3"; do
  set -- $pr
  echo "== $1 vs $2"
  [ -s $O/$1-accept.json ] && [ -s $O/$2-accept.json ] && [ "${1:3:1}" = "${2:3:1}" ] && (cd $R && $PY scripts/bench/spec_accept_probe.py --compare $O/$1-accept.json $O/$2-accept.json --out $O/accept-$1-vs-$2.json 2>&1 | tail -n 4 | cut -c1-260)
  [ -s $O/$1-turns.json ] && [ -s $O/$2-turns.json ] && $U -I $W/turn_accept.py --compare $O/$1-turns.json $O/$2-turns.json --out $O/turns-$1-vs-$2.json 2>&1 | cut -c1-260
done
echo "ISSUE78 MTP HEAD DONE"
