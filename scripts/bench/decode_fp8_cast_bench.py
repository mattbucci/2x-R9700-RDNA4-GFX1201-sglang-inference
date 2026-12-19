#!/usr/bin/env python3
"""Issue 18 follow-up: does the software fp8 -> bf16 cast of V limit single-request decode attention at depth?

The grouped Triton decode kernel (`_fwd_grouped_kernel_stage1`) runs the QK product in fp8 and casts each V tile to
bf16 for the P.V dot; Triton 3.6 emits that cast as integer sequences on gfx1201. At 175K tokens north-mini's
decode attention reads its cache at roughly 57 % of the card's bandwidth. This bench times one decode step's
attention (stage 1 + the split reduction) at each preset's per-rank shape, batch 1, on one card:

  base      fp8 pools, the kernel as served
  hwcvt     fp8 pools, V cast with v_cvt_f32_fp8 through inline asm (`SGLANG_DECODE_HWCVT_DEV=1`); must be bit-identical
  bf16pool  bf16 pools of the same shape (no cast, twice the bytes), for scale

for each split count, with the split cap equal to it (the server picks its cap, 64, at depth; SGLANG_KV_SPLITS_OVERRIDE
raises the cap). Pool copies rotate past the 64 MB MALL. Reports
the median time and the effective cache-read bandwidth (K + V bytes of the prefix / time).

usage: decode_fp8_cast_bench.py --module <decode dev copy> --out <json> [--shapes ...] [--depths ...] [--splits ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys

SHAPES = "north-mini:16:2:128,nemotron-omni:16:1:128,qwen36-27b:12:2:256,qwen36-moe:8:1:256,laguna-fp8:24:4:128"
DEPTHS = "65536,174080"
SPLITS = "16,32,64"


def load(path):
    spec = importlib.util.spec_from_file_location("decode_attention_dev", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["decode_attention_dev"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--depths", default=DEPTHS)
    ap.add_argument("--splits", default=SPLITS)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    import torch

    mod = load(a.module)
    receipt = {"what": "grouped Triton decode attention, fp8 V cast in software vs gfx12 instruction (issue 18)",
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "module": a.module, "rows": []}
    for spec in a.shapes.split(","):
        name, hq, hkv, d = spec.split(":")
        hq, hkv, d = int(hq), int(hkv), int(d)
        for depth in (int(x) for x in a.depths.split(",")):
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "depth": depth, "arms": {}}
            try:
                g = torch.Generator(device="cuda").manual_seed(depth + hq)
                q = torch.randn(1, hq, d, device="cuda", generator=g).to(torch.bfloat16)
                per_copy = 2 * depth * hkv * d  # fp8 bytes, K + V
                ncopies = max(2, min(8, math.ceil(a.mall_mb * 2**20 / per_copy)))
                base_k = (torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5)
                base_v = (torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5)
                pools = {"fp8": [], "bf16": []}
                for c in range(ncopies):
                    k8 = base_k.roll(c, 0).to(torch.float8_e4m3fn)
                    v8 = base_v.roll(c, 0).to(torch.float8_e4m3fn)
                    pools["fp8"].append((k8, v8))
                    pools["bf16"].append((k8.to(torch.bfloat16), v8.to(torch.bfloat16)))
                del base_k, base_v
                kv_indptr = torch.tensor([0, depth], device="cuda", dtype=torch.int32)
                kv_indices = torch.arange(depth, device="cuda", dtype=torch.int64)
                bufs = {}  # per split count: the server sizes them by its cap (SGLANG_KV_SPLITS_OVERRIDE)
                nsp = torch.empty(1, device="cuda", dtype=torch.int32)
                nsp_host = [0]
                arms = {"base": ("fp8", "0"), "hwcvt": ("fp8", "1"), "bf16pool": ("bf16", "0")}

                def step(arm, c, out):
                    kind, hw = arms[arm]
                    os.environ["SGLANG_DECODE_HWCVT_DEV"] = hw
                    kb, vb = pools[kind][c]
                    logits, lse = bufs[int(nsp_host[0])]
                    mod.decode_attention_fwd(q, kb, vb, out, kv_indptr, kv_indices, logits, lse, nsp, logits.shape[2],
                                             1.0 / math.sqrt(d), 1.0, 1.0)

                for s_ in (int(x) for x in a.splits.split(",")):
                    nsp.fill_(s_)
                    nsp_host[0] = s_
                    bufs[s_] = (torch.empty(1, hq, s_, d, device="cuda", dtype=torch.float32),
                                torch.empty(1, hq, s_, device="cuda", dtype=torch.float32))
                    outs = {arm: torch.empty(1, hq, d, device="cuda", dtype=torch.bfloat16) for arm in arms}
                    for arm in arms:
                        step(arm, 0, outs[arm])
                    torch.cuda.synchronize()
                    same = torch.equal(outs["hwcvt"].view(torch.int16), outs["base"].view(torch.int16))
                    times = {arm: [] for arm in arms}
                    ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for r in range(a.rounds):
                        for c in range(ncopies):
                            for arm in (list(arms) if (r + c) % 2 == 0 else list(reversed(list(arms)))):
                                ev[0].record()
                                step(arm, c, outs[arm])
                                ev[1].record()
                                ev[1].synchronize()
                                times[arm].append(ev[0].elapsed_time(ev[1]))
                    res = {}
                    for arm in arms:
                        med = statistics.median(times[arm])
                        nbytes = 2 * depth * hkv * d * (1 if arms[arm][0] == "fp8" else 2)
                        res[arm] = {"median_us": round(med * 1000, 1), "gb_s": round(nbytes / (med / 1000) / 1e9, 1)}
                    res["hwcvt_bit_identical"] = same
                    res["hwcvt_x_base"] = round(res["hwcvt"]["median_us"] / res["base"]["median_us"], 4)
                    row["arms"][f"splits{s_}"] = res
                    print(f"{name} depth {depth} splits {s_}: base {res['base']['median_us']} us "
                          f"({res['base']['gb_s']} GB/s) | hwcvt {res['hwcvt']['median_us']} us x{res['hwcvt_x_base']} "
                          f"identical={same} | bf16pool {res['bf16pool']['median_us']} us ({res['bf16pool']['gb_s']} GB/s)",
                          flush=True)
                pools = bufs = None  # free before the next shape
                torch.cuda.empty_cache()
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(f"{name} depth {depth}: {row['error']}", flush=True)
                torch.cuda.empty_cache()
            receipt["rows"].append(row)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    os.environ.pop("SGLANG_DECODE_HWCVT_DEV", None)
    print("DECODE FP8 CAST BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
