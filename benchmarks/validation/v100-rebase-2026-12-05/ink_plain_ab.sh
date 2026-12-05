#!/bin/bash
D=/data/rebase-v100/evals/drive_ab.sh; ROW="inkling2-plain|INKLING_SPEC=0 INKLING_LOOPCD=0|inkling2|--skip-video"
run(){ tag=$1; shift; mkdir -p /data/logs/rebase-v100/inkab/$tag
  ( while true; do rocm-smi --showclocks 2>/dev/null | grep -E "GPU\[[01]\].*sclk" | tr '\n' ' '; echo " $(date +%T)"; sleep 2; done ) > /data/logs/rebase-v100/inkab/$tag/sclk.txt 2>&1 &
  sp=$!; env "$@" AB_OUT=/data/logs/rebase-v100/inkab/$tag bash $D "$ROW"; kill $sp; }
OLD=(AB_REPO=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference AB_SGLANG_DIR=/data/sgl-v0523 AB_ENV=sglang-triton36-v0523)
run new1 X=1; run old1 "${OLD[@]}"; run new2 X=1; run old2 "${OLD[@]}"; run new3 X=1
echo INKAB DONE
