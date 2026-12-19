#!/usr/bin/env python3
"""Issue 18 follow-up: the split-KV verify / short-turn kernels cast their probabilities to fp8 in software.

Patch 172 moved the extend kernel's fp8 casts to the gfx12 instructions. The two split-KV prefix stages,
`verify_splitkv._verify_prefix_stage1` (the turn route for <= 256 new tokens on flint / qwen36, and the per-head
verify) and `verify_gqa_rdna4._verify_gqa_prefix_stage1` (qwen38's DSpark target verify, every decode cycle), still
cast the probabilities with Triton's integer sequences for the P.V dot on an fp8 cache (and K too where the QK dot
upcasts). This bench times each served call (prefix stage + combine) with and without the same hardware casts
(`SGLANG_VERIFY_HWCVT_DEV=1` in the dev copies under /data/fleet-work/issue18/), checks the outputs are
bit-identical, and reports the time ratio. One card, batch 1, pool copies rotate past the 64 MB MALL.

Case spec: name:kernel:q_heads:kv_heads:head_dim:rows:upcast_k   (kernel = splitkv | gqa, per-rank heads)

usage: verify_fp8_cast_bench.py --dev-dir /data/fleet-work/issue18 --out <json> [--cases ...] [--depths ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys

CASES = ("qwen38-verify8:gqa:12:2:256:8:0,qwen38-verify16:gqa:12:2:256:16:0,"
         "qwen38-verify8-perhead:splitkv:12:2:256:8:0,"
         "flint-turn64:splitkv:16:2:128:64:0,flint-turn16:splitkv:16:2:128:16:0,"
         "qwen36-27b-turn64:splitkv:12:2:256:64:0,qwen36-moe-turn64:splitkv:8:1:256:64:0")
DEPTHS = "65536,196608"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--depths", default=DEPTHS)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    import torch

    sk = load("verify_splitkv_dev", os.path.join(a.dev_dir, "verify_splitkv_dev.py"))
    gq = load("verify_gqa_rdna4_dev", os.path.join(a.dev_dir, "verify_gqa_rdna4_dev.py"))
    fns = {"splitkv": sk.verify_splitkv_fwd, "gqa": gq.verify_gqa_fwd}
    receipt = {"what": "split-KV verify / turn prefix stages, fp8 casts in software vs gfx12 instructions (issue 18)",
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    for spec in a.cases.split(","):
        name, kern, hq, hkv, d, rows, upk = spec.split(":")
        hq, hkv, d, rows, upk = int(hq), int(hkv), int(d), int(rows), upk == "1"
        for depth in (int(x) for x in a.depths.split(",")):
            row = {"case": name, "kernel": kern, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "rows": rows,
                   "upcast_k": upk, "depth": depth}
            try:
                g = torch.Generator(device="cuda").manual_seed(depth + hq + rows)
                per_copy = 2 * depth * hkv * d
                ncopies = max(2, min(8, math.ceil(a.mall_mb * 2**20 / per_copy)))
                bk = torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5
                bv = torch.randn(depth, hkv, d, device="cuda", generator=g) * 0.5
                pools = [(bk.roll(c, 0).to(torch.float8_e4m3fn), bv.roll(c, 0).to(torch.float8_e4m3fn))
                         for c in range(ncopies)]
                bk = bv = None
                q = (torch.randn(rows, hq, d, device="cuda", generator=g)).to(torch.bfloat16)
                ke = (torch.randn(rows, hkv, d, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
                ve = (torch.randn(rows, hkv, d, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
                qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
                kv_indptr = torch.tensor([0, depth], device="cuda", dtype=torch.int32)
                kv_indices = torch.randperm(depth, device="cuda", generator=g).to(torch.int64)
                sm = 1.0 / math.sqrt(d)
                outs = {arm: torch.empty(rows, hq, d, device="cuda", dtype=torch.bfloat16) for arm in ("base", "hwcvt")}

                def call(arm, c):
                    os.environ["SGLANG_VERIFY_HWCVT_DEV"] = "1" if arm == "hwcvt" else "0"
                    kb, vb = pools[c]
                    ran = fns[kern](q, ke, ve, outs[arm], kb, vb, qo_indptr, kv_indptr, kv_indices, None, True, None,
                                    rows, 1.0, 1.0, sm, logit_cap=0.0, max_bs=1, upcast_k=upk)
                    if not ran:
                        raise RuntimeError(f"{kern} declined the case")

                for arm in ("base", "hwcvt"):
                    call(arm, 0)
                torch.cuda.synchronize()
                same = torch.equal(outs["base"].view(torch.int16), outs["hwcvt"].view(torch.int16))
                maxdiff = (outs["base"].float() - outs["hwcvt"].float()).abs().max().item()
                times = {"base": [], "hwcvt": []}
                ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(a.rounds):
                    for c in range(ncopies):
                        for arm in (("base", "hwcvt") if (r + c) % 2 == 0 else ("hwcvt", "base")):
                            ev[0].record()
                            call(arm, c)
                            ev[1].record()
                            ev[1].synchronize()
                            times[arm].append(ev[0].elapsed_time(ev[1]))
                for arm in times:
                    row[f"{arm}_median_us"] = round(statistics.median(times[arm]) * 1000, 1)
                row["hwcvt_x_base"] = round(row["hwcvt_median_us"] / row["base_median_us"], 4)
                row["bit_identical"] = same
                row["max_abs_diff"] = maxdiff
                print(f"{name} depth {depth}: base {row['base_median_us']} us | hwcvt {row['hwcvt_median_us']} us "
                      f"x{row['hwcvt_x_base']} identical={same}", flush=True)
                pools = None
                torch.cuda.empty_cache()
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(f"{name} depth {depth}: {row['error']}", flush=True)
                torch.cuda.empty_cache()
            receipt["rows"].append(row)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    os.environ.pop("SGLANG_VERIFY_HWCVT_DEV", None)
    print("VERIFY FP8 CAST BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
