#!/usr/bin/env bash
# Forced KFD eviction rounds against the running Qwen4 server (issue #60). Round 0 measures as booted; odd rounds run a
# global compaction (echo 1 > compact_memory), even rounds MADV_COLLAPSE one PLE-table block per rank (reroll.py); each
# trigger is followed by 5 s settle and step_probe.py. Logs per-rank KFD evicted_ms before/after and the step p50.
# usage: evict_rounds.sh <outdir> [rounds=12]
set -u
OUT=$1; N=${2:-12}; S=/data/qwen4-work/scripts; PY=/home/letsrtfm/miniforge3/envs/sglang-triton36-v100/bin/python
mkdir -p $OUT
p50(){ /usr/bin/python3 -I -c "import json,sys; r=json.load(open(sys.argv[1])); print(max(x['gap_ms']['p50'] for x in r))" $1 2>/dev/null || echo 999; }
health(){ c=$(curl -s -o /dev/null -w '%{http_code}' -m 25 http://127.0.0.1:23334/health 2>/dev/null); echo "${c:-000}"; }
row(){ echo "$*" | tee -a $OUT/rounds.tsv; }
row "round trigger kfd_before kfd_after p50_ms note"
kb=$(/usr/bin/python3 -I $S/kfd_ev.py)
$PY -I /data/rebase-v100/promo/step_probe.py 23334 $OUT/r00.json > $OUT/r00.log 2>&1
row "0 none $kb $(/usr/bin/python3 -I $S/kfd_ev.py) $(p50 $OUT/r00.json) -"
for i in $(seq 1 $N); do
  [ "$(health)" = 200 ] || { row "$i abort health=$(health) - - - -"; exit 1; }
  r=$(printf %02d $i); kb=$(/usr/bin/python3 -I $S/kfd_ev.py)
  if [ $((i % 2)) = 1 ]; then
    trig=compact; t0=$(date +%s.%N); sudo -n sh -c 'echo 1 > /proc/sys/vm/compact_memory'; note="$(echo "$(date +%s.%N) - $t0" | bc | cut -c1-5)s"
  else
    trig=collapse; note=$(sudo -n /usr/bin/python3 -I $S/reroll.py 1 2>&1 | tee -a $OUT/reroll.log | awk '{printf "%s:%s:%s ", $2, $8, $10}' | tr ' ' ';')
  fi
  sleep 5
  ka=$(/usr/bin/python3 -I $S/kfd_ev.py)
  timeout 300 $PY -I /data/rebase-v100/promo/step_probe.py 23334 $OUT/r$r.json > $OUT/r$r.log 2>&1
  row "$i $trig $kb $ka $(p50 $OUT/r$r.json) ${note:--}"
done
