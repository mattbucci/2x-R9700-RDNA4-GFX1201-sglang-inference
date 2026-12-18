#!/usr/bin/env bash
# Join run cells into one cell for hard_compare.py / load_compare.py (a scratch runs directory of links).
# usage: combine_cells.sh <runs dir> <out runs dir> <name> <cell> [<cell> ...]   (cells without the qwen4-omp- prefix)
# Writes <out runs dir>/qwen4-omp-<name>: scores.jsonl (concatenated), logs/ and predictions.<i>_<n>.jsonl linked from
# every cell. Refuses an instance scored in two cells.
RUNS=${1:?runs}; OUT=${2:?out}; NAME=${3:?name}; shift 3
D=$OUT/qwen4-omp-$NAME; [ -e $D ] && { echo "exists: $D" >&2; exit 1; }
mkdir -p $D/logs; : > $D/scores.jsonl; n=0
total=0; for c in "$@"; do total=$((total + $(ls $RUNS/qwen4-omp-$c/predictions.*_*.jsonl | wc -l))); done
for c in "$@"; do
  S=$RUNS/qwen4-omp-$c; [ -s $S/scores.jsonl ] || { echo "no scores: $S" >&2; exit 1; }
  cat $S/scores.jsonl >> $D/scores.jsonl
  for f in $S/logs/*.log; do [ -e $D/logs/${f##*/} ] && { echo "instance in two cells: ${f##*/}" >&2; exit 1; }; ln -s $f $D/logs/; done
  for f in $S/predictions.*_*.jsonl; do ln -s $f $D/predictions.${n}_$total.jsonl; n=$((n+1)); done
done
dup=$(/usr/bin/python3 -I -c "
import json,sys,collections
c=collections.Counter(json.loads(l)['instance_id'] for l in open(sys.argv[1]) if l.strip())
print(sum(v>1 for v in c.values()), len(c))" $D/scores.jsonl)
set -- $dup; [ "$1" = 0 ] || { echo "instances scored twice: $1" >&2; exit 1; }
echo "$D: $2 scored instances, $(ls $D/logs | wc -l) logs, $n prediction files"
