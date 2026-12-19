#!/usr/bin/env python3
"""Issue 18 follow-up: tile sweep of the grouped Triton decode kernel on an fp8 cache at depth.

One decode step's attention (stage 1 + the split reduction), batch 1, at each preset's per-rank shape, with the
served split cap (64 splits). On fp8 pools the kernel reads 290-515 GB/s where bf16 pools of twice the bytes reach
450-580 (job 6613), so the fp8 tile may be latency-bound rather than bandwidth-bound. Configs are
BLOCK,num_warps,waves_per_eu through the dev copy's `SGLANG_DECODE_TILE_DEV` hook (served on gfx1201: 32,4,1).
Reports the median time, the effective cache-read bandwidth and the max abs difference against the served tile
(a different BLOCK reorders the fp32 accumulation). Pool copies rotate past the 64 MB MALL.

usage: decode_tile_sweep_bench.py --module <decode dev copy> --out <json> [--shapes ...] [--depths ...] [--configs ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys

SHAPES = "north-mini:16:2:128,nemotron-omni:16:1:128,flint:16:2:128,qwen36-27b:12:2:256,qwen36-moe:8:1:256"
DEPTHS = "65536,174080,245760"
CONFIGS = "32,4,1;64,4,1;64,8,1;128,8,1;32,2,1;32,8,1;32,4,2;64,4,2;16,4,1"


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
    ap.add_argument("--configs", default=CONFIGS)
    ap.add_argument("--splits", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    import torch

    mod = load(a.module)
    configs = [c.strip() for c in a.configs.split(";") if c.strip()]
    receipt = {"what": "grouped Triton decode kernel tile sweep on fp8 pools (issue 18)", "splits": a.splits,
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    for spec in a.shapes.split(","):
        name, hq, hkv, d = spec.split(":")
        hq, hkv, d = int(hq), int(hkv), int(d)
        for depth in (int(x) for x in a.depths.split(",")):
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "depth": depth, "configs": {}}
            try:
                g = torch.Generator(device="cuda").manual_seed(depth + hq)
                q = torch.randn(1, hq, d, device="cuda", generator=g).to(torch.bfloat16)
                per_copy = 2 * depth * hkv * d
                ncopies = max(2, min(8, math.ceil(a.mall_mb * 2**20 / per_copy)))
                bk = torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5
                bv = torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5
                pools = [(bk.roll(c, 0).to(torch.float8_e4m3fn), bv.roll(c, 0).to(torch.float8_e4m3fn))
                         for c in range(ncopies)]
                bk = bv = None
                kv_indptr = torch.tensor([0, depth], device="cuda", dtype=torch.int32)
                kv_indices = torch.arange(depth, device="cuda", dtype=torch.int64)
                logits = torch.empty(1, hq, a.splits, d, device="cuda", dtype=torch.float32)
                lse = torch.empty(1, hq, a.splits, device="cuda", dtype=torch.float32)
                nsp = torch.full((1,), a.splits, device="cuda", dtype=torch.int32)
                outs = {c: torch.empty(1, hq, d, device="cuda", dtype=torch.bfloat16) for c in configs}

                def step(cfg, c):
                    os.environ["SGLANG_DECODE_TILE_DEV"] = cfg
                    kb, vb = pools[c]
                    mod.decode_attention_fwd(q, kb, vb, outs[cfg], kv_indptr, kv_indices, logits, lse, nsp, a.splits,
                                             1.0 / math.sqrt(d), 1.0, 1.0)

                ok = []
                for cfg in configs:
                    try:
                        step(cfg, 0)
                        torch.cuda.synchronize()
                        ok.append(cfg)
                    except Exception as exc:  # a tile that does not fit is a result, not a crash
                        row["configs"][cfg] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
                times = {cfg: [] for cfg in ok}
                ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(a.rounds):
                    for c in range(ncopies):
                        order = ok if (r + c) % 2 == 0 else list(reversed(ok))
                        for cfg in order:
                            ev[0].record()
                            step(cfg, c)
                            ev[1].record()
                            ev[1].synchronize()
                            times[cfg].append(ev[0].elapsed_time(ev[1]))
                ref = outs[configs[0]].float() if configs[0] in ok else None
                for cfg in ok:
                    med = statistics.median(times[cfg])
                    res = {"median_us": round(med * 1000, 1), "gb_s": round(per_copy / (med / 1000) / 1e9, 1)}
                    if ref is not None:
                        res["max_abs_diff_vs_first"] = (outs[cfg].float() - ref).abs().max().item()
                    row["configs"][cfg] = res
                base = row["configs"].get(configs[0], {}).get("median_us")
                print(f"{name} depth {depth}: " + " | ".join(
                    f"{cfg} {row['configs'][cfg].get('median_us', 'ERR')} us"
                    + (f" x{row['configs'][cfg]['median_us'] / base:.3f}" if base and 'median_us' in row['configs'][cfg] else "")
                    for cfg in configs), flush=True)
                pools = None
                torch.cuda.empty_cache()
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(f"{name} depth {depth}: {row['error']}", flush=True)
                torch.cuda.empty_cache()
            receipt["rows"].append(row)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    os.environ.pop("SGLANG_DECODE_TILE_DEV", None)
    print("DECODE TILE SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
