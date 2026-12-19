#!/usr/bin/env bash
# Issue 74: is sympy-13146's gold failure (test_evalf_bugs, RecursionError in the assumptions system) decided by the
# PYTHONHASHSEED that sympy's bin/test draws at random? Runs the harness's own eval script with the gold patch, with
# the seed fixed, in the Hub image and in the 2026-09-18 local build, one container at a time on two cores.
# seed_check.sh <harness log dir with eval.sh and patch.diff> <out dir> <seed> [<seed> ...]
set -u
D=$1; O=$2; shift 2
I=sympy__sympy-13146; mkdir -p $O
for tag in latest local-build; do
  img=sweb.eval.x86_64.$I:$tag
  docker image inspect $img > /dev/null 2>&1 || { echo "no image $img"; continue; }
  for seed in "$@"; do
    f=$O/$tag-$seed.txt
    nice -n 10 docker run --rm --cpus 2 --name issue74-seed-$tag-$seed -v $D:/eval:ro -e PYTHONHASHSEED=$seed $img \
      bash -c 'cd /testbed && git apply /eval/patch.diff && bash /eval/eval.sh' > $f 2>&1
    echo "$tag seed $seed: $(grep -a -o 'PYTHONHASHSEED=[0-9]*' $f | head -n 1) | test_evalf_bugs $(grep -a -o -E '^test_evalf_bugs [a-zA-Z]+' $f | cut -d' ' -f2) | $(grep -a -E '^tests finished' $f | head -n 1)"
  done
done
