#!/bin/bash
# v0.5.23 vs v1.0.0 speed A/B on the same probe, order old-new-new-old.
D=/data/rebase-v100/evals/drive_ab.sh
ROWS=("north-mini||north-mini|--skip-vision --skip-video" "flint||flint|--skip-vision --skip-video" "inkling2|INKLING_LOOPCD=1|inkling2|--skip-video")
old(){ AB_REPO=/home/letsrtfm/AI/2x-R9700-RDNA4-GFX1201-sglang-inference AB_SGLANG_DIR=/data/sgl-v0523 AB_ENV=sglang-triton36-v0523 AB_OUT=/data/logs/rebase-v100/ab/$1 bash $D "${ROWS[@]}"; }
new(){ AB_OUT=/data/logs/rebase-v100/ab/$1 bash $D "${ROWS[@]}"; }
mkdir -p /data/logs/rebase-v100/ab/{old1,new1,new2,old2}
echo "### old1"; old old1; echo "### new1"; new new1; echo "### new2"; new new2; echo "### old2"; old old2
echo "### AB DONE"
