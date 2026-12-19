"""Offline gfx1201 compile of the split-KV stages at a given row tile (issue 24: the 128-row tile stall).

usage: HIP_VISIBLE_DEVICES=-1 TRITON_CACHE_DIR=<empty dir> SGLANG_PY=<tree>/python python splitkv_tile_compile_check.py
       <prefix|combine> <rows> <head_dim> <group> <n_splits>
Prints compile seconds, VGPRs, spilled VGPRs and scratch bytes per lane."""
import sys, time, os
sys.path.insert(0, os.environ.get("SGLANG_PY", "/data/sgl-v100/python"))
import triton
from triton.backends.compiler import GPUTarget
import sglang.kernels.ops.attention.verify_splitkv as vs

stage, L, D, group, nsplits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
target = GPUTarget("hip", "gfx1201", 32)
opts = dict(num_warps=8 if stage == "combine" else 4, num_stages=1, waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2)
if stage == "prefix":
    fn = vs._verify_prefix_stage1
    sig = {"Q": "*bf16", "K_Buffer": "*fp8e4nv", "V_Buffer": "*fp8e4nv", "sm_scale": "fp32", "k_scale": "fp32",
           "v_scale": "fp32", "qo_indptr": "*i32", "kv_indptr": "*i32", "kv_indices": "*i64", "Att_Out": "*fp32",
           "Att_Lse": "*fp32"}
    for n in ("stride_qbs stride_qh stride_buf_kbs stride_buf_kh stride_buf_vbs stride_buf_vh stride_ob stride_oh "
              "stride_os stride_ol stride_lb stride_lh stride_ls").split():
        sig[n] = "i32"
    const = dict(kv_group_num=group, N_SPLITS=nsplits, L_EXT=L, HEAD_DIM=D, V_HEAD_DIM=D, BLOCK_DMODEL=D, BLOCK_DV=D,
                 BLOCK_N=32, MIN_BLOCK_KV=vs._MIN_BLOCK_KV, UPCAST_K=False, SLIDING_WINDOW_SIZE=-1)
    if "HW_CVT" in fn.arg_names:  # patch 173
        const["HW_CVT"] = True
else:
    fn = vs._verify_combine_stage2
    sig = {"Att_Out": "*fp32", "Att_Lse": "*fp32", "Q": "*bf16", "K_Extend": "*bf16", "V_Extend": "*bf16",
           "O_Out": "*bf16", "Sinks": "*fp32", "sm_scale": "fp32", "qo_indptr": "*i32"}
    for n in ("stride_ob stride_oh stride_os stride_ol stride_lb stride_lh stride_ls stride_qbs stride_qh stride_kebs "
              "stride_keh stride_vebs stride_veh stride_oobs stride_ooh").split():
        sig[n] = "i32"
    const = dict(kv_group_num=group, N_SPLITS=nsplits, L_EXT=L, HEAD_DIM=D, V_HEAD_DIM=D, BLOCK_DMODEL=D, BLOCK_DV=D,
                 HAS_SINK=True)
for k, v in const.items():
    sig[k] = "constexpr"
src = triton.compiler.ASTSource(fn, sig, const)
t = time.time()
k = triton.compile(src, target=target, options=opts)
asm = k.asm.get("amdgcn", "")
import re
vg = re.search(r"\.vgpr_count:\s+(\d+)", asm); sp = re.search(r"\.vgpr_spill_count:\s+(\d+)", asm)
sc = re.search(r"\.private_segment_fixed_size:\s+(\d+)", asm)
print(f"{stage} L={L} D={D}: compiled in {time.time() - t:.1f} s, vgpr {vg and vg.group(1)}, spill {sp and sp.group(1)}, scratch {sc and sc.group(1)}")
