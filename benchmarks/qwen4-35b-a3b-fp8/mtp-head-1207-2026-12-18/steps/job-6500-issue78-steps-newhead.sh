#!/usr/bin/env bash
# Issue 78 follow-up: draft steps on Qwen4's Dec 7 MTP head under concurrency. Job 6400 measured one request at a
# time: the new head accepts 3.15 tokens at 3 steps against 2.6 at 2 (+4 % tokens a second), where the old head lost
# 7 % at 3 steps. The Dec 9 step choice (2) also weighed 6 and 8 concurrent streams, where 3 steps lost most.
# This repeats the Dec 9 step A/B (9998-qwen4-mtp-a-steps.sh) on the new head, with an old-head control at 2 steps:
# boots n3 n2 o2 o2 n2 n3 (rounds a and b in opposite orders), preset as shipped from the live tree. 4 steps cannot
# boot: the preset allows 1 to 3 and v1.0.0's QSA verifies at most 4 draft tokens.
# Per boot: single-stream decode by depth, the 48 recorded agent turns on 6 concurrent streams, the concurrency
# ladder twice, then a closing 128-token decode to catch a boot that fell into the slow state mid-run (#65).
# Outputs /data/logs/qwen4/mtpsteps1207 (new head) and .../old (old-head control). JOB_S: stub dir for a CPU dry run.
S=${JOB_S:-/data/qwen4-work/scripts}; W=/data/qwen4-work/loopcd; R=/data/r9700-rebase-v100
PY=$HOME/miniforge3/envs/sglang-triton36-v100/bin/python
LG=${JOB_LOGS:-/data/logs/qwen4}; O=${JOB_O:-$LG/mtpsteps1207}; mkdir -p $O $O/old
B=/data/logs/qwen4/loopcd/capture/bodies; K=/data/logs/qwen4/loopcd/replay-pick.json
OLD=/data/models/Qwen4-35B-A3B-FP8; NEW=/data/models/Qwen4-35B-A3B-mtp1207-FP8
arm(){ head=$1; s=$2; rnd=$3; ctx=$4
  name=s$s-$rnd; D=$O; model=$NEW
  [ $head = old ] && { D=$O/old; model=$OLD; }
  tag=mtpsteps1207-$head-$name; L=$LG/$tag/server.log
  probes="grep -a -q \"'model_path': '$model'\" $L && grep -a -q \"'speculative_num_steps': $s\" $L || { echo 'IDENTITY GATE FAILED'; exit 1; }"
  probes="$probes
cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts $ctx --runs 5 --think-off --label $name --out $D/$name-sweep.json > $D/$name-sweep.log 2>&1; echo \"sweep rc=\$?: \$(grep -a MEDIAN $D/$name-sweep.log | cut -c1-60 | tr '\n' '|')\""
  probes="$probes
$PY -I $W/turn_replay.py run 23334 $B $K $D/$name-replay.json --strengths none --label $name --workers 6 > $D/$name-replay.log 2>&1; echo \"replay rc=\$?\""
  for i in 1 2; do
    probes="$probes
cd $R && $PY scripts/bench/concurrent_decode.py 23334 1,2,4,6,8 --reasoning-effort none --label $name-conc$i --out $D/$name-conc$i.json > $D/$name-conc$i.log 2>&1; echo \"conc$i rc=\$?\""
  done
  probes="$probes
cd $R && $PY scripts/bench/decode_ab.py --port 23334 --contexts 128 --runs 3 --think-off --label $name-tail --out $D/$name-tail.json > $D/$name-tail.log 2>&1; echo \"tail rc=\$?: \$(grep -a MEDIAN $D/$name-tail.log | cut -c1-60)\""
  BARE_PRESET=1 DEV_PYTHONPATH=/data/sgl-v100/python REQUIRE_FAST=1 FAST_TRIES=3 FAST_MS=40 SKIP_PROBES=1 \
    EXTRA_PROBES="$probes" bash $S/boot_probe.sh $tag MODEL=$model QWEN4_MTP_STEPS=$s
  rc=$?
  echo "[$head $name] boot rc=$rc | $(grep -a 'fast check' $LG/$tag/driver.log 2>/dev/null | tail -n 1 | cut -c12-80) | accept $(grep -a -oE 'accept len: [0-9.]+' $L 2>/dev/null | awk '{s+=$3;n++} END {if(n) printf "%.2f over %d lines", s/n, n}') | faults $(grep -a -c -E 'GPU Hang|HW Exception|Memory access fault' $L 2>/dev/null)"
  tail -n 6 $LG/$tag/extra.log 2>/dev/null | cut -c1-300 | sed "s/^/[$head $name] /"
}
arm new 3 a 128,8192,221184
arm new 2 a 128,8192,221184
arm old 2 a 128,8192,221184
arm old 2 b 128,8192
arm new 2 b 128,8192
arm new 3 b 128,8192
echo "== new head"; /usr/bin/python3 -I $W/mtp_steps_summary.py $O s3-a s2-a s2-b s3-b 2>&1 | cut -c1-600
echo "== old head control"; /usr/bin/python3 -I $W/mtp_steps_summary.py $O/old s2-a s2-b 2>&1 | cut -c1-600
echo "ISSUE78 STEPS DONE"
