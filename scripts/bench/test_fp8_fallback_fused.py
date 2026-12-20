#!/usr/bin/env python3
"""Bit-identity and speed of the fused per-channel FP8 fallback (SGLANG_HIP_FP8_FALLBACK_FUSED) on HIP.

apply_fp8_linear for a per-channel FP8 weight and dynamic per-token activations ends, on gfx12, in the native
per-token quantizer (about eight ATen launches) and _apply_fallback_scaled_mm (a unit-scale fp32 GEMM, then two
fp32 multiplies, an optional bias add and a cast). The patch replaces the quantizer with one Triton launch and the
epilogue with another, same arithmetic. This script runs apply_fp8_linear from the tree on PYTHONPATH with the
switch off and on (module flags toggled in one process) and records, per served shape and M:

  bitwise   outputs equal bit for bit (normal rows, heavy-tailed rows, a bias case, a per-tensor weight scale)
  graph     the switch-on output replayed from a HIP graph equals the eager one
  us_off / us_on   torch-event time per call with more than 256 MB of distinct weight copies, and graph replay
                   time to --graph-max-m

    PYTHONPATH=<tree>/python python scripts/bench/test_fp8_fallback_fused.py --device 0 --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_fp8_channelwise_linear import SHAPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--models", default=",".join(SHAPES))
    ap.add_argument("--m", default="1,2,4,8,16,17,32,64,128,512,1024,2048")
    ap.add_argument("--graph-max-m", type=int, default=32)
    ap.add_argument("--copy-bytes", type=float, default=320e6)
    ap.add_argument("--target-ms", type=float, default=100.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-busy-vram-gb", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    import torch
    import sglang.kernels.ops.quantization.fp8_kernel as fk
    import sglang.srt.layers.quantization.fp8_utils as fu

    for mod in (fk, fu):
        if not hasattr(mod, "_HIP_FP8_FALLBACK_FUSED"):
            sys.exit(f"{mod.__file__} has no _HIP_FP8_FALLBACK_FUSED: the tree on PYTHONPATH lacks the patch")

    def set_fused(on):
        fk._HIP_FP8_FALLBACK_FUSED = on
        fu._HIP_FP8_FALLBACK_FUSED = on

    torch.cuda.set_device(a.device)
    dev = torch.device("cuda", a.device)
    free, total = torch.cuda.mem_get_info(dev)
    busy = (total - free) / 2**30
    if busy > a.max_busy_vram_gb:
        sys.exit(f"refusing: {busy:.1f} GiB already in use on device {a.device}")
    fp8 = torch.float8_e4m3fn
    fmax = torch.finfo(fp8).max
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    def make_weight(n, k, per_tensor=False):
        w = torch.randn(n, k, generator=gen, device=dev, dtype=torch.float32) * 0.02
        if per_tensor:
            scale = (w.abs().amax() / fmax).clamp(min=1e-12).reshape(1)
        else:
            scale = (w.abs().amax(dim=1, keepdim=True) / fmax).clamp(min=1e-12)
        q = (w / scale.reshape(-1, 1) if not per_tensor else w / scale).clamp(-fmax, fmax).to(fp8)
        return q.t(), scale

    def call(x, w, s, bias=None):
        return fu.apply_fp8_linear(input=x, weight=w, weight_scale=s, input_scale=None, bias=bias,
                                   use_per_token_if_dynamic=True, compressed_tensor_quant=True)

    def bits_equal(p, q):
        return p.shape == q.shape and bool(torch.equal(p.view(torch.int16), q.view(torch.int16)))

    def time_events(fn, ncopies):
        for i in range(ncopies):
            fn(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(0)
        torch.cuda.synchronize()
        iters = max(5, min(400, int(a.target_ms * 1e3 / max((time.perf_counter() - t0) * 1e6, 1.0))))
        us = []
        for _ in range(a.repeats):
            for i in range(iters):
                fn(i % ncopies)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for i in range(iters):
                fn(i % ncopies)
            e1.record()
            e1.synchronize()
            us.append(e0.elapsed_time(e1) * 1e3 / iters)
        return round(statistics.median(us), 2)

    def capture(fn, ncopies):
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(ncopies):
                fn(i)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        outs = []
        with torch.cuda.graph(g):
            for i in range(ncopies):
                outs.append(fn(i))
        g.replay()
        torch.cuda.synchronize()
        return g, outs

    def time_graph(g, ncopies):
        replays = max(3, int(a.target_ms * 1e3 / max(1.0, 50.0 * ncopies)))
        us = []
        for _ in range(a.repeats):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(replays):
                g.replay()
            e1.record()
            e1.synchronize()
            us.append(e0.elapsed_time(e1) * 1e3 / (replays * ncopies))
        return round(statistics.median(us), 2)

    rows = []
    meta = {"tree": os.path.dirname(os.path.dirname(fu.__file__)), "device": torch.cuda.get_device_name(dev),
            "torch": torch.__version__, "is_hip": bool(fu._is_hip), "busy_vram_gb_at_start": round(busy, 2)}
    print(json.dumps(meta), flush=True)
    ms = [int(v) for v in a.m.split(",") if v]
    for model in [m for m in a.models.split(",") if m]:
        for name, n, k in SHAPES[model]:
            ncopies = max(2, min(32, math.ceil(a.copy_bytes / (n * k))))
            weights = [make_weight(n, k) for _ in range(ncopies)]
            for m in ms:
                row = {"model": model, "shape": name, "N": n, "K": k, "M": m}
                try:
                    x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32)
                    xh = (x * torch.exp(1.5 * torch.randn(m, k, generator=gen, device=dev,
                                                          dtype=torch.float32))).to(torch.bfloat16)
                    x = x.to(torch.bfloat16)
                    w0, s0 = weights[0]
                    checks = {}
                    for label, xx, ww, ss, bias in (
                            ("normal", x, w0, s0, None), ("heavy", xh, w0, s0, None),
                            ("bias", x, w0, s0, torch.randn(n, generator=gen, device=dev).to(torch.bfloat16))):
                        set_fused(False)
                        o0 = call(xx, ww, ss, bias)
                        set_fused(True)
                        o1 = call(xx, ww, ss, bias)
                        torch.cuda.synchronize()
                        checks[label] = bits_equal(o0, o1)
                    row["bitwise"] = checks
                    set_fused(True)
                    row["us_on"] = time_events(lambda i, x=x: call(x, *weights[i]), ncopies)
                    set_fused(False)
                    row["us_off"] = time_events(lambda i, x=x: call(x, *weights[i]), ncopies)
                    if m <= a.graph_max_m:
                        for on in (True, False):
                            set_fused(on)
                            g, outs = capture(lambda i, x=x: call(x, *weights[i]), ncopies)
                            if on:
                                eager = call(x, *weights[0])
                                torch.cuda.synchronize()
                                row["graph_equal"] = bits_equal(outs[0], eager)
                            row["us_graph_on" if on else "us_graph_off"] = time_graph(g, ncopies)
                            del g, outs
                    row["speedup"] = round(row["us_off"] / row["us_on"], 3)
                except Exception as e:  # noqa: BLE001 - record and continue
                    row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    torch.cuda.synchronize()
                set_fused(True)
                rows.append(row)
                print(json.dumps(row), flush=True)
            del weights
            torch.cuda.empty_cache()
        # A per-tensor weight scale through the same fallback (one shape, a few M).
        name, n, k = SHAPES[model][0]
        wt, st = make_weight(n, k, per_tensor=True)
        for m in (1, 17, 300):
            x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
            row = {"model": model, "shape": name + "-per-tensor-w", "N": n, "K": k, "M": m}
            try:
                set_fused(False)
                o0 = call(x, wt, st)
                set_fused(True)
                o1 = call(x, wt, st)
                torch.cuda.synchronize()
                row["bitwise"] = {"normal": bits_equal(o0, o1)}
            except Exception as e:  # noqa: BLE001
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rows.append(row)
            print(json.dumps(row), flush=True)
    bad = [r for r in rows if "error" in r or not all(r.get("bitwise", {}).values())
           or r.get("graph_equal") is False]
    summary = {"rows": len(rows), "not_bit_identical_or_error": len(bad)}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "summary": summary, "rows": rows}, f, indent=1)
            f.write("\n")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
