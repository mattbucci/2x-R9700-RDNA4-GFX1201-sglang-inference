#!/usr/bin/env python3
"""Issue #37 preflight (one card, no server): the two kernel changes that make a hybrid prefix-cache hit repeat the
cold prefill bit for bit on qwen38.

1. The row-invariant bf16 GEMM for the DeltaNet in_proj_ba above the GEMV's 16 rows: every row of x[:M] @ w.T equals
   the same row of the 8192-row product at every M tested (rocBLAS changes its solution with M), and the error
   against an fp64 product is no larger than rocBLAS's, within 5 %.
2. The fp32 checkpoint of the GDN chunk kernel (track_state): the state it writes at chunk c equals, bit for bit,
   the final fp32 state of a second call that stops at chunk c, and differs from the bf16 per-chunk copy `h` it
   replaces, for every sequence of a varlen batch.

    python scripts/test/preflight_exact_cache_hit.py --tree /data/sgl-dev-p141/python --out /tmp/p.json
Prints PREFLIGHT ok | fail:<what> and writes the per-check detail to --out."""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="python tree that carries the kernels")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.tree)
    import torch
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.gemm.skinny_bf16_gemv_hip import rocm_rowinv_bf16_gemm

    dev = torch.device(f"cuda:{a.device}")
    torch.manual_seed(0)
    res, fails = {}, []

    # 1. row invariance of the in_proj_ba GEMM (N = 48 per rank on the split layout, 96 replicated)
    for N in (48, 96):
        w = (torch.randn(N, 5120, device=dev) * 0.02).to(torch.bfloat16)
        x = torch.randn(8192, 5120, device=dev).to(torch.bfloat16)
        ref = rocm_rowinv_bf16_gemm(x, w)
        rows = [8191, 7168, 5120, 2048, 2047, 1984, 1600, 1024, 513, 257, 100, 33, 17, 1]
        bad = [M for M in rows if not torch.equal(rocm_rowinv_bf16_gemm(x[:M], w), ref[:M])]
        f64 = x.double() @ w.double().T
        e_tile = ((ref.double() - f64).abs().max() / f64.abs().max()).item()
        e_blas = ((torch.nn.functional.linear(x, w).double() - f64).abs().max() / f64.abs().max()).item()
        res[f"gemm_N{N}"] = {"rows_not_invariant": bad, "rel_err_tile": e_tile, "rel_err_rocblas": e_blas}
        if bad:
            fails.append(f"gemm_N{N}_rows")
        if e_tile > e_blas * 1.05:
            fails.append(f"gemm_N{N}_error")

    # 2. fp32 checkpoint of the chunk kernel against a call that stops at the checkpoint
    H, K, V = 24, 128, 128
    lens = [1000, 4096 + 37, 640]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    T = int(cu[-1])
    q = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
    k = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
    v = torch.randn(1, T, H, V, device=dev).to(torch.bfloat16)
    g = torch.nn.functional.logsigmoid(torch.randn(1, T, H, device=dev)).to(torch.float32)
    beta = torch.rand(1, T, H, device=dev).to(torch.bfloat16)
    n = len(lens)
    chunk_idx = torch.tensor([lens[i] // 64 - (1 if lens[i] % 64 == 0 else 0) for i in range(n)],
                             device=dev, dtype=torch.int32)
    pool = torch.randn(n, H, V, K, device=dev, dtype=torch.float32) * 0.1
    init = pool.clone()
    idx = torch.arange(n, device=dev, dtype=torch.int32)
    track = torch.empty(n, H, V, K, device=dev, dtype=torch.float32)
    _, _, h = chunk_gated_delta_rule(q, k, v, g, beta, initial_state=pool, initial_state_indices=idx, cu_seqlens=cu,
                                     head_first=False, use_qk_l2norm_in_kernel=True, track_state=track,
                                     track_chunk_idx=chunk_idx)
    # reference: the same sequences cut at the start of their tracked chunk, final state of a fresh call
    cut = [int(c) * 64 for c in chunk_idx.tolist()]
    pieces = [(int(cu[i]), int(cu[i]) + cut[i]) for i in range(n)]
    sel = torch.cat([torch.arange(s, e, device=dev) for s, e in pieces])
    cu2 = torch.tensor([0] + list(torch.tensor(cut).cumsum(0)), device=dev, dtype=torch.int32)
    pool2 = init.clone()
    chunk_gated_delta_rule(q[:, sel], k[:, sel], v[:, sel], g[:, sel], beta[:, sel], initial_state=pool2,
                           initial_state_indices=idx, cu_seqlens=cu2, head_first=False, use_qk_l2norm_in_kernel=True)
    per_seq = []
    h = h.squeeze(0)
    h_off = [0] + list(torch.tensor([(L + 63) // 64 for L in lens]).cumsum(0).tolist())
    for i in range(n):
        exact = torch.equal(track[i], pool2[i])
        hb = h[h_off[i] + int(chunk_idx[i])].float()
        per_seq.append({"len": lens[i], "chunk": int(chunk_idx[i]), "snapshot_equals_cut_final": exact,
                        "bf16_copy_max_abs_diff": (hb - pool2[i]).abs().max().item()})
        if not exact:
            fails.append(f"snapshot_seq{i}")
    res["snapshot"] = per_seq
    verdict = "ok" if not fails else "fail:" + ",".join(fails)
    res["verdict"] = verdict
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("PREFLIGHT", verdict)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
