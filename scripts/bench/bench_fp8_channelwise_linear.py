#!/usr/bin/env python3
"""Per-channel FP8 linear on gfx1201: the served fallback against two fused alternatives.

The local FP8 builds (per-channel E4M3 weights, dynamic per-token E4M3 activations: gemma4-31b, qwen36-27b,
qwen3vl-32b, the Gemma 4 26B and Qwen3.6 MoE FP8 dirs) serve dense layers through apply_fp8_linear. On HIP
below gfx94x rowwise torch._scaled_mm is switched off, so the call ends in _apply_fallback_scaled_mm:
torch._scaled_mm with unit scales into an fp32 M x N buffer, then the per-token and per-channel scales in fp32
passes and a cast to bf16. Arms per (shape, M):

  served   apply_fp8_linear(..., use_per_token_if_dynamic=True, compressed_tensor_quant=True): the serving call,
           activation quantization included
  gemm     the fallback's torch._scaled_mm alone (unit scales, fp32 out), to split the GEMM from the epilogue
  triton   per_token_group_quant_fp8 + triton_scaled_mm (both scales in the epilogue, bf16 out)
  rowwise  per_token_group_quant_fp8 + torch._scaled_mm with a row and a column scale (bf16 out)
  fused    the served arithmetic in three launches: a Triton copy of the served per-token quantizer (bf16 scale
           and quotient, padded to 17 rows), the same unit-scale torch._scaled_mm, and one Triton epilogue
           (acc * x_scale * w_scale -> bf16); meant to be bit-identical to served

Accuracy: rel-L2 and max abs error of each arm's bf16 output against an fp32 product of the dequantized
operands (the activation quantized once by per_token_group_quant_fp8, the same codes for every arm; served and
fused quantize in bf16, so they carry an extra rounding here), the same against the unquantized activation
(`rel_l2_x`), and the served / triton and served / fused differences (`bitwise_equal`). With the fused arm, a
quant-check row per K compares the Triton quantizer's codes and scales with scaled_fp8_quant's on normal and
heavy-tailed rows.
Timing: torch events around `iters` launches after as many untimed ones, more than 256 MB of distinct weight
copies per pass (the 64 MB MALL cache cannot serve them), and for M <= --graph-max-m a HIP-graph replay of one
launch per copy, which is how the server runs decode. An arm that raises (rowwise under graph capture, for
example) records the error and the run goes on.

    PYTHONPATH=/data/sgl-v101/python python scripts/bench/bench_fp8_channelwise_linear.py --device 0 \
        --out benchmarks/profiling/<dir>/fp8-channelwise-dev0.json
    python scripts/bench/bench_fp8_channelwise_linear.py --list
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time

# Per-rank (TP=2) linear shapes, (name, N, K): N output features, K input features.
SHAPES = {
    # Gemma 4 31B: hidden 5376, 32 query heads; sliding layers 16 KV heads x 256, global layers 4 KV heads x 512
    # with K = V; MLP 21504.
    "gemma4-31b": [
        ("qkv-sliding", (32 * 256 + 2 * 16 * 256) // 2, 5376),
        ("qkv-global", (32 * 512 + 4 * 512) // 2, 5376),
        ("o-sliding", 5376, 32 * 256 // 2),
        ("o-global", 5376, 32 * 512 // 2),
        ("gate_up", 2 * 21504 // 2, 5376),
        ("down", 5376, 21504 // 2),
    ],
    # Qwen3.6-27B: hidden 5120, full attention 24 query heads x 256 (query doubled by the output gate), 4 KV heads;
    # DeltaNet out_proj 48 x 128 -> 5120 (its in_proj stays BF16); MLP 17408.
    "qwen36-27b": [
        ("qkv-full", (2 * 24 * 256 + 2 * 4 * 256) // 2, 5120),
        ("o-full", 5120, 24 * 256 // 2),
        ("deltanet-out", 5120, 48 * 128 // 2),
        ("gate_up", 2 * 17408 // 2, 5120),
        ("down", 5120, 17408 // 2),
    ],
}
ARMS = ("served", "gemm", "triton", "rowwise", "fused")
SERVED_PAD = 17  # apply_fp8_linear pads the activation to 17 rows on HIP (no cutlass), so hipBLASLt sees M >= 17

try:
    import triton
    import triton.language as tl
except ImportError:  # --list needs no triton
    triton = None

if triton is not None:

    @triton.jit
    def _quant_rows_served_exact(x_ptr, q_ptr, s_ptr, K, stride_x, stride_q, inv_fmax, eps, fmax,
                                 BLOCK: tl.constexpr):
        # The HIP native per-token quantizer, one program per row: absmax in bf16, scale = bf16(absmax * (1/fmax))
        # (ATen multiplies by the reciprocal of a CPU-scalar divisor), q = fp8(clamp(bf16(x / scale))).
        row = tl.program_id(0)
        xr = x_ptr + row * stride_x
        amax = tl.zeros([BLOCK], dtype=tl.float32)
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            v = tl.load(xr + offs, mask=offs < K, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.abs(v))
        a = tl.maximum(tl.max(amax, axis=0), eps)
        s = (a * inv_fmax).to(tl.bfloat16).to(tl.float32)
        tl.store(s_ptr + row, s)
        qr = q_ptr + row * stride_q
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            v = tl.load(xr + offs, mask=offs < K, other=0.0).to(tl.float32)
            y = tl.math.div_rn(v, s).to(tl.bfloat16).to(tl.float32)
            y = tl.minimum(tl.maximum(y, -fmax), fmax)
            tl.store(qr + offs, y.to(q_ptr.dtype.element_ty), mask=offs < K)

    @triton.jit
    def _scale_rows_cols(acc_ptr, xs_ptr, ws_ptr, out_ptr, N, stride_acc, stride_out, BLOCK_N: tl.constexpr):
        # The fallback's epilogue in one pass: bf16((acc * x_scale[m]) * w_scale[n]), the same fp32 products.
        m = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        acc = tl.load(acc_ptr + m * stride_acc + offs, mask=mask, other=0.0)
        xs = tl.load(xs_ptr + m)
        ws = tl.load(ws_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + m * stride_out + offs, ((acc * xs) * ws).to(out_ptr.dtype.element_ty), mask=mask)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--models", default=",".join(SHAPES))
    ap.add_argument("--m", default="1,2,4,8,16,32,128,512,1024,2048,4096")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--served-max-m", type=int, default=2048,
                    help="largest M for the served and gemm arms (serving hung at chunk 4096 on gemma4-31b)")
    ap.add_argument("--graph-max-m", type=int, default=16)
    ap.add_argument("--copy-bytes", type=float, default=320e6, help="distinct weight bytes per timed pass")
    ap.add_argument("--target-ms", type=float, default=150.0, help="GPU time per timed block")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-busy-vram-gb", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print the shapes and exit (no GPU)")
    ap.add_argument("--out")
    return ap.parse_args()


def main():
    a = parse_args()
    models = [m for m in a.models.split(",") if m]
    ms = [int(x) for x in a.m.split(",") if x]
    arms = [x for x in a.arms.split(",") if x]
    for m in models:
        if m not in SHAPES:
            sys.exit(f"unknown model {m}; have {sorted(SHAPES)}")
    for x in arms:
        if x not in ARMS:
            sys.exit(f"unknown arm {x}; have {ARMS}")
    if a.list:
        for m in models:
            for name, n, k in SHAPES[m]:
                print(f"{m:12s} {name:14s} N={n:6d} K={k:6d} weight {n * k / 1e6:7.1f} MB")
        return 0

    import torch
    from sglang.srt.layers.quantization.fp8_utils import (apply_fp8_linear, per_token_group_quant_fp8,
                                                           triton_scaled_mm)

    torch.cuda.set_device(a.device)
    dev = torch.device("cuda", a.device)
    free, total = torch.cuda.mem_get_info(dev)
    busy = (total - free) / 2**30
    if busy > a.max_busy_vram_gb:
        sys.exit(f"refusing: {busy:.1f} GiB already in use on device {a.device}")
    props = torch.cuda.get_device_properties(dev)
    fp8 = torch.float8_e4m3fn
    fmax = torch.finfo(fp8).max
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
    inv_fmax = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(fmax, dtype=torch.float32))
    eps_bf16 = float(torch.tensor(1e-12, dtype=torch.bfloat16))

    def quant_served_exact(x):
        m, k = x.shape
        q = torch.empty((max(SERVED_PAD, m), k), device=dev, dtype=fp8)
        s = torch.empty((max(SERVED_PAD, m), 1), device=dev, dtype=torch.float32)
        _quant_rows_served_exact[(m,)](x, q, s, k, x.stride(0), q.stride(0), inv_fmax, eps_bf16, fmax,
                                       BLOCK=2048, num_warps=8)
        return q, s

    def epilogue(acc, xs, ws, m):
        n = acc.shape[1]
        out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
        _scale_rows_cols[(m, triton.cdiv(n, 1024))](acc, xs, ws, out, n, acc.stride(0), out.stride(0),
                                                     BLOCK_N=1024, num_warps=4)
        return out

    def quant_check(k):
        """The Triton quantizer against scaled_fp8_quant (the served one) on normal and heavy-tailed rows."""
        res = []
        for kind in ("normal", "heavy"):
            for m in (1, 7, 64):
                x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32)
                if kind == "heavy":
                    x = x * torch.exp(1.5 * torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32))
                x = x.to(torch.bfloat16)
                q0, s0_ = scaled_fp8_quant(x, None, num_token_padding=SERVED_PAD, use_per_token_if_dynamic=True)
                q1, s1 = quant_served_exact(x)
                res.append({"kind": kind, "M": m, "K": k,
                            "codes_identical": float((q0[:m].view(torch.uint8) == q1[:m].view(torch.uint8))
                                                     .float().mean()),
                            "scales_identical": bool(torch.equal(s0_[:m], s1[:m])),
                            "subnormal_fraction": float((q0[:m].view(torch.uint8) & 0x78 == 0).float().mean())})
        return res

    def make_weight(n, k):
        w = torch.randn(n, k, generator=gen, device=dev, dtype=torch.float32) * 0.02
        scale = (w.abs().amax(dim=1, keepdim=True) / fmax).clamp(min=1e-12)       # [N, 1], per channel
        q = (w / scale).clamp(-fmax, fmax).to(fp8)                                   # [N, K]
        return q.t(), scale                                                          # served layout: [K, N] view

    def median(v):
        return statistics.median(v)

    def time_events(fn, ncopies):
        for i in range(ncopies):
            fn(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(0)
        torch.cuda.synchronize()
        one_us = max((time.perf_counter() - t0) * 1e6, 1.0)
        iters = max(5, min(400, int(a.target_ms * 1e3 / one_us)))
        us, host = [], []
        for _ in range(a.repeats):
            for i in range(iters):
                fn(i % ncopies)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            h0 = time.perf_counter()
            for i in range(iters):
                fn(i % ncopies)
            host.append((time.perf_counter() - h0) * 1e6 / iters)
            e1.record()
            e1.synchronize()
            us.append(e0.elapsed_time(e1) * 1e3 / iters)
        return {"us_events": round(median(us), 2), "host_enqueue_us": round(median(host), 2), "iters": iters,
                "host_bound": median(host) >= 0.8 * median(us)}

    def time_graph(fn, ncopies):
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(ncopies):
                fn(i)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(ncopies):
                fn(i)
        g.replay()
        torch.cuda.synchronize()
        replays = max(3, int(a.target_ms * 1e3 / max(1.0, 50.0 * ncopies)))
        us = []
        for _ in range(a.repeats):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(replays):
                g.replay()
            e1.record()
            e1.synchronize()
            us.append(e0.elapsed_time(e1) * 1e3 / (replays * ncopies))
        del g
        return round(median(us), 2)

    def err(out, ref):
        d = out.float() - ref
        return {"rel_l2": float(d.norm() / ref.norm().clamp(min=1e-30)), "max_abs": float(d.abs().max())}

    rows = []
    meta = {"device": props.name, "gcn_arch": getattr(props, "gcnArchName", ""), "torch": torch.__version__,
            "busy_vram_gb_at_start": round(busy, 2), "copy_bytes": a.copy_bytes, "repeats": a.repeats,
            "served_max_m": a.served_max_m, "graph_max_m": a.graph_max_m, "seed": a.seed}
    print(json.dumps(meta), flush=True)
    checked_k = set()
    for model in models:
        for name, n, k in SHAPES[model]:
            if "fused" in arms and k not in checked_k:
                checked_k.add(k)
                try:
                    checks = quant_check(k)
                except Exception as e:  # noqa: BLE001 - record and continue
                    checks = [{"K": k, "error": f"{type(e).__name__}: {str(e)[:300]}"}]
                    torch.cuda.synchronize()
                for r in checks:
                    rows.append({"model": model, "shape": name, "arm": "quant-check", **r})
                    print(json.dumps(rows[-1]), flush=True)
            ncopies = max(2, min(32, math.ceil(a.copy_bytes / (n * k))))
            weights = [make_weight(n, k) for _ in range(ncopies)]
            for m in ms:
                x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
                qx, sx = per_token_group_quant_fp8(x, group_size=k)                 # [M, K] fp8, [M, 1] fp32
                w0, s0 = weights[0]
                wdq = w0.float() * s0.t()
                ref = (qx.float() * sx.float()) @ wdq                               # fp32 [M, N]
                ref_x = x.float() @ wdq                                             # unquantized activation
                ident = torch.ones(1, dtype=torch.float32, device=dev)

                def _served(i, x=x):
                    return apply_fp8_linear(input=x, weight=weights[i][0], weight_scale=weights[i][1],
                                            input_scale=None, bias=None, use_per_token_if_dynamic=True,
                                            compressed_tensor_quant=True)

                def _gemm(i, qx=qx):
                    return torch._scaled_mm(qx, weights[i][0], scale_a=ident, scale_b=ident, out_dtype=torch.float32)

                def _triton(i, x=x):
                    q, s = per_token_group_quant_fp8(x, group_size=k)
                    return triton_scaled_mm(q, weights[i][0], s, weights[i][1], torch.bfloat16, None)

                def _rowwise(i, x=x):
                    q, s = per_token_group_quant_fp8(x, group_size=k)
                    return torch._scaled_mm(q, weights[i][0], scale_a=s.float().contiguous(),
                                            scale_b=weights[i][1].t().float().contiguous(), out_dtype=torch.bfloat16)

                def _fused(i, x=x, m=m):
                    q, s = quant_served_exact(x)
                    acc = torch._scaled_mm(q, weights[i][0], scale_a=ident, scale_b=ident, out_dtype=torch.float32)
                    return epilogue(acc, s, weights[i][1], m)

                fns = {"served": _served, "gemm": _gemm, "triton": _triton, "rowwise": _rowwise, "fused": _fused}
                outs = {}
                for arm in arms:
                    if arm in ("served", "gemm", "fused") and m > a.served_max_m:
                        continue
                    row = {"model": model, "shape": name, "N": n, "K": k, "M": m, "arm": arm, "copies": ncopies}
                    try:
                        out = fns[arm](0)
                        torch.cuda.synchronize()
                        if arm == "gemm":
                            out = (out * sx * s0.t()).to(torch.bfloat16)
                        else:
                            outs[arm] = out
                        row.update(err(out, ref))
                        e_x = err(out, ref_x)
                        row.update({"rel_l2_x": e_x["rel_l2"], "max_abs_x": e_x["max_abs"]})
                        row.update(time_events(fns[arm], ncopies))
                    except Exception as e:  # noqa: BLE001 - record and continue
                        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                        torch.cuda.synchronize()
                    if m <= a.graph_max_m and "error" not in row:
                        try:
                            row["us_graph"] = time_graph(fns[arm], ncopies)
                        except Exception as e:  # noqa: BLE001
                            row["graph_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                            torch.cuda.synchronize()
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                for other in ("triton", "fused"):
                    if "served" in outs and other in outs:
                        d = (outs["served"].float() - outs[other].float()).abs()
                        rows.append({"model": model, "shape": name, "N": n, "K": k, "M": m,
                                     "arm": f"served-vs-{other}", "max_abs": float(d.max()),
                                     "identical_fraction": float((d == 0).float().mean()),
                                     "bitwise_equal": bool(torch.equal(outs["served"].view(torch.int16),
                                                                       outs[other].view(torch.int16)))})
                        print(json.dumps(rows[-1]), flush=True)
                del x, qx, sx, ref, ref_x, wdq, outs
            del weights
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
