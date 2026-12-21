#!/usr/bin/env bash
# Mistral 5 Nano on SGLang (issue #82): the wide-residual read on the matrix instruction (tl.dot in k slots 1-3, then
# the module's RMSNorm) against the BLAS matmul it replaces. The kernel test found it bit-equal on 8.4e8 elements.
# One tree, stable router, fused write / ReLU2 / epilogue on in every arm.
#   noread  the PyTorch read (matmul)            SGLANG_SHORTCUT_FUSED_READ=0
#   matrix  the matrix-instruction read          default; the startup check must pass
#   fp32    the FP32-accumulator read+norm       SGLANG_SHORTCUT_FUSED_READ_FP32=1 (not bit-equal: reference)
# Part 1, identity: per arm the per-position logprob probe on a 28-token and a 3,029-token prompt and the
# three-prompt text probe; matrix must equal noread token by token. Part 2, speed, arms in both orders: decode at
# 27 and 29K input tokens, cold prefill at 58K and 117K.
F=${JOB_F:-work}; O=${JOB_OUT:-logs/mistral5-sglang-matrix-read-ab}; mkdir -p $O
T=${JOB_TREE:-work/snap/e8ac83b327}
B="SGLANG_SHORTCUT_ROUTER_KERNEL=0 SGLANG_SHORTCUT_FUSED_BLOCK_OPS=1"
env_of(){ case $1 in noread*) echo "$B SGLANG_SHORTCUT_FUSED_READ=0";; matrix*) echo "$B SGLANG_SHORTCUT_FUSED_READ=1";; fp32*) echo "$B SGLANG_SHORTCUT_FUSED_READ=1 SGLANG_SHORTCUT_FUSED_READ_FP32=1";; esac; }
line(){ echo "[$(date +%H:%M:%S)] $1 fused line: $(grep -a -m1 -oE '\[RDNA4\] wide-residual fused kernels.*' $O/$1.server.log | cut -c1-330)" >> $O/driver.log; }
for tag in ${JOB_IDENTITY_ARMS:-id-noread id-matrix id-fp32}; do
  JOB_TREE=$T JOB_OUT=$O JOB_ARMS="$tag:graph:0:0:1" JOB_FUSED=1 JOB_ENV="$(env_of ${tag#id-})" \
    bash $F/jobs/66906172ys2-mistral5-sglang-stable-router-repeat.sh > $O/$tag.job.out 2>&1 || echo "[$tag] arm script rc=$?" >> $O/driver.log
  [ "${FLEET_DRY:-0}" = 1 ] || line $tag
done
[ "${FLEET_DRY:-0}" = 1 ] || /usr/bin/python3 -I work/work2/arm_compare.py $O id-noread id-matrix id-fp32 2>&1 | cut -c1-420 | while IFS= read -r l; do echo "[$(date +%H:%M:%S)] compare: $l" >> $O/driver.log; done
for tag in ${JOB_AB_ARMS:-noread matrix matrix2 noread2 fp32}; do
  JOB_TREE=$T JOB_OUT=$O JOB_ARMS="$tag:fp8_e4m3:0.95:graph" JOB_ENV="$(env_of $tag)" JOB_CTX=128,32768 JOB_PREFILL=65536,131072 \
    bash $F/jobs/6689-mistral5-sglang-262k-triton-index-graph.sh || echo "[$tag] arm script rc=$?" >> $O/driver.log
  [ "${FLEET_DRY:-0}" = 1 ] || line $tag
done
echo "MISTRAL5 MATRIX READ AB DONE"
