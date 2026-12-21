#!/usr/bin/env python3
"""Grouped Triton decode attention at depth: one block per KV split against upstream's split loop.

SGLang v1.0.1 caps the grouped stage-1 grid at max(32, cores / (batch x head tiles)) programs per request and head
tile once the split budget exceeds 32, and walks the remaining splits inside each program. This stack runs a
64-split budget on gfx1201 (64 CUs), so a model with two or more head tiles per rank launches half the blocks at
batch 1. This bench times one decode step's attention (stage 1 and the split reduction), batch 1, on an fp8 pool at
each preset's per-rank shape, with the two policies interleaved in one process:

  loop     SGLANG_RDNA4_DECODE_SPLIT_LOOP=1   upstream's loop (v1.0.1 as shipped)
  noloop   SGLANG_RDNA4_DECODE_SPLIT_LOOP=0   one block per split (v1.0.0's grid)
  asis     the environment untouched: for a tree without the switch (v1.0.0)

An arm may carry its own split budget, as in `noloop@128` (default `--splits`): a different budget reorders the
fp32 merge, so its output differs from the first arm's by rounding.

`--batches` adds requests per step (the served split count falls as the batch grows, so the loop's second pass is
empty at a large batch). Pool copies rotate past the 64 MB MALL. Reports the median time per arm, the ratio to the first arm and the
largest absolute difference of the outputs (the two policies compute every split the same way).

usage: decode_split_loop_bench.py --module <tree>/python/sglang/kernels/ops/attention/decode_attention.py
           --out <json> [--arms loop,noloop] [--shapes name:q_heads:kv_heads:head_dim,...] [--depths ...]
           [--batches 1,2,4,8]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys

SHAPES = "north-mini:16:2:128,gemma4-12b:8:4:256,flint:16:2:128,qwen36-27b:12:2:256,nemotron-omni:16:1:128,qwen36-moe:8:1:256"
DEPTHS = "128,4096,29357,65536,196608"
SWITCH = "SGLANG_RDNA4_DECODE_SPLIT_LOOP"
ARM_ENV = {"loop": "1", "noloop": "0", "asis": None}


def served_splits(depth: int, q_heads: int, kv_heads: int, cores: int, budget: int, batch: int = 1) -> int:
    """get_num_kv_splits_triton for a batch of equal sequences: the split count the server gives this depth."""
    ext_cores = int(cores * max(math.log2(depth / 64.0), 1.0))
    group = q_heads // kv_heads
    token_grid = batch * (q_heads if group == 1 else math.ceil(q_heads / min(16, group)))
    splits = min(math.ceil(ext_cores / token_grid), budget)
    return max(1, math.ceil(depth / math.ceil(depth / splits)))


def load(path):
    spec = importlib.util.spec_from_file_location("decode_attention_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["decode_attention_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="loop,noloop")
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--depths", default=DEPTHS)
    ap.add_argument("--splits", type=int, default=64)
    ap.add_argument("--batches", default="1", help="requests per step, each with its own `depth` tokens of cache")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    budget = {}
    for arm in arms:
        policy, _, own = arm.partition("@")
        if policy not in ARM_ENV:
            sys.exit(f"unknown arm {arm!r}")
        budget[arm] = int(own) if own else a.splits
    import torch

    mod = load(a.module)
    cores = torch.cuda.get_device_properties(0).multi_processor_count
    receipt = {"what": "grouped Triton decode attention, split loop against one block per split, batch 1, fp8 pool",
               "module": a.module, "arms": arms, "splits": a.splits, "cores": cores,
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    print(f"device {receipt['device']}, {cores} cores, {a.splits}-split budget, arms {arms}", flush=True)

    def set_arm(arm):
        value = ARM_ENV[arm.partition("@")[0]]
        if value is not None:
            os.environ[SWITCH] = value

    for spec in a.shapes.split(","):
        name, hq, hkv, d = spec.split(":")
        hq, hkv, d = int(hq), int(hkv), int(d)
        for depth, nb in ((int(x), int(b)) for x in a.depths.split(",") for b in a.batches.split(",")):
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "depth": depth, "batch": nb,
                   "arms": {}}
            try:
                g = torch.Generator(device="cuda").manual_seed(depth + hq)
                q = torch.randn(nb, hq, d, device="cuda", generator=g).to(torch.bfloat16)
                total = nb * depth
                per_copy = 2 * total * hkv * d
                ncopies = max(2, min(8, math.ceil(a.mall_mb * 2**20 / per_copy)))
                bk = torch.randn(total, hkv, d, device="cuda", generator=g) * 0.5
                bv = torch.randn(total, hkv, d, device="cuda", generator=g) * 0.5
                pools = [(bk.roll(c, 0).to(torch.float8_e4m3fn), bv.roll(c, 0).to(torch.float8_e4m3fn))
                         for c in range(ncopies)]
                bk = bv = None
                kv_indptr = torch.arange(0, total + 1, depth, device="cuda", dtype=torch.int32)
                kv_indices = torch.arange(total, device="cuda", dtype=torch.int64)
                logits = {arm: torch.empty(nb, hq, budget[arm], d, device="cuda", dtype=torch.float32)
                          for arm in arms}
                lse = {arm: torch.empty(nb, hq, budget[arm], device="cuda", dtype=torch.float32) for arm in arms}
                served = {arm: served_splits(depth, hq, hkv, cores, budget[arm], nb) for arm in arms}
                nsp = {arm: torch.full((nb,), served[arm], device="cuda", dtype=torch.int32) for arm in arms}
                outs = {arm: torch.empty(nb, hq, d, device="cuda", dtype=torch.bfloat16) for arm in arms}

                def step(arm, c):
                    set_arm(arm)
                    kb, vb = pools[c]
                    mod.decode_attention_fwd(q, kb, vb, outs[arm], kv_indptr, kv_indices, logits[arm], lse[arm],
                                             nsp[arm], budget[arm], 1.0 / math.sqrt(d), 1.0, 1.0)

                for arm in arms:
                    step(arm, 0)
                    torch.cuda.synchronize()
                times = {arm: [] for arm in arms}
                ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(a.rounds):
                    for c in range(ncopies):
                        order = arms if (r + c) % 2 == 0 else list(reversed(arms))
                        for arm in order:
                            ev[0].record()
                            step(arm, c)
                            ev[1].record()
                            ev[1].synchronize()
                            times[arm].append(ev[0].elapsed_time(ev[1]))
                # Same pool copy for the output comparison.
                for arm in arms:
                    step(arm, 0)
                torch.cuda.synchronize()
                ref = outs[arms[0]].float()
                row["served_splits"] = served
                row["tokens_per_step"] = total
                for arm in arms:
                    med = statistics.median(times[arm])
                    row["arms"][arm] = {"median_us": round(med * 1000, 1), "splits": served[arm],
                                        "gb_s": round(per_copy / (med / 1000) / 1e9, 1),
                                        "max_abs_diff_vs_first": (outs[arm].float() - ref).abs().max().item()}
                base = row["arms"][arms[0]]["median_us"]
                print(f"{name} q{hq} kv{hkv} d{d} depth {depth} batch {nb}: " + " | ".join(
                    f"{arm} ({served[arm]} splits) {row['arms'][arm]['median_us']} us"
                    f" x{row['arms'][arm]['median_us'] / base:.3f}"
                    f" diff {row['arms'][arm]['max_abs_diff_vs_first']:.3g}" for arm in arms), flush=True)
                pools = None
                torch.cuda.empty_cache()
            except Exception as exc:  # a shape that does not run is a result, not a crash
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(f"{name} depth {depth} batch {nb}: {row['error']}", flush=True)
                torch.cuda.empty_cache()
            receipt["rows"].append(row)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    grids = sorted(str(k) for k in getattr(mod, "_LOGGED_STAGE1_GRIDS", ()))
    receipt["stage1_grids"] = grids
    with open(a.out, "w") as f:
        json.dump(receipt, f, indent=1)
    print("stage-1 grids (grid, split stride):", "; ".join(grids) or "not recorded by this tree", flush=True)
    print("DECODE SPLIT LOOP BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
