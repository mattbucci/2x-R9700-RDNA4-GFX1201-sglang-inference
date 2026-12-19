#!/usr/bin/env python3
"""Issues 24 and 18: base-2 softmax and K/V load pipelining in the Triton extend kernel, at each preset's shape.

The Triton extend kernel (`extend_attention_fwd`) is what every preset but `qwen38` runs for a turn of more than
256 new tokens behind a cached prefix, and what the presets without the split-KV turn route run for every turn.
Two switches the kernel already carries are off on RDNA4: `USE_EXP2` (LOG2E folded into the QK scale, `exp2` in
the online softmax) is gated to gfx95 shapes, and `num_stages` is 1 outside them. This bench times both on one
card against the kernel as served, over the same operands, and checks the outputs against the served arm.

The kernel under test is a copy of the live `extend_attention.py` with two environment hooks
(`SGLANG_EXTEND_EXP2_DEV=1`, `SGLANG_EXTEND_STAGES_DEV=N`); the live tree is not touched. The copy is loaded twice,
with `SGLANG_EXTEND_FP8_QK` off and on, because the module reads that switch at import and the presets differ.

Shapes are per rank at TP=2: name:q_heads:kv_heads:head_dim:fp8qk[:kv], kv fp8 (e4m3, the fleet default) or bf16,
the chunk's own K/V bf16, causal, one sequence, contiguous prefix slots. A case QxP is Q new rows behind a P-token
prefix. Copies of the pools rotate so one timed pass reads more than the 64 MB MALL cache. Arms run interleaved
(one launch of each arm per round) so drift lands on every arm alike.

usage: extend_exp2_stages_bench.py --module <dev copy> --out <json> [--shapes ...] [--cases ...] [--arms ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
import time

SHAPES = ("laguna:24:4:128:0:bf16,flint:16:2:128:1,north-mini:16:2:128:0,nemotron-omni:16:1:128:1,"
          "qwen36-27b:12:2:256:1,qwen36-moe:8:1:256:1")
CASES = "512x65536,2048x65536,8192x65536,512x196608,2048x196608,8192x196608"
ARMS = {
    "base": {},
    "exp2": {"SGLANG_EXTEND_EXP2_DEV": "1"},
    "st2": {"SGLANG_EXTEND_STAGES_DEV": "2"},
    "exp2st2": {"SGLANG_EXTEND_EXP2_DEV": "1", "SGLANG_EXTEND_STAGES_DEV": "2"},
}
HOOKS = ("SGLANG_EXTEND_EXP2_DEV", "SGLANG_EXTEND_STAGES_DEV")


def load(path, fp8qk):
    os.environ["SGLANG_EXTEND_FP8_QK"] = "1" if fp8qk else "0"
    name = f"extend_attention_dev_qk{int(fp8qk)}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    assert mod._EXTEND_FP8_QK == bool(fp8qk), "fp8 QK switch not taken at import"
    return mod


def set_arm(arm):
    for k in HOOKS:
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm])


def make_case(torch, hq, hkv, d, q_len, prefix, ncopies, seed, kv="fp8"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"

    def rn(*shape):
        return torch.randn(*shape, device=dev, dtype=torch.float32, generator=g)

    q = rn(q_len, hq, d).to(torch.bfloat16)
    ke = rn(q_len, hkv, d).to(torch.bfloat16)
    ve = rn(q_len, hkv, d).to(torch.bfloat16)
    pools = []
    for _ in range(ncopies):
        pool_dtype = torch.float8_e4m3fn if kv == "fp8" else torch.bfloat16
        k = (rn(prefix + q_len, hkv, d) * 0.5).to(pool_dtype)
        v = (rn(prefix + q_len, hkv, d) * 0.5).to(pool_dtype)
        pools.append((k, v))
    idx = {
        "qo_indptr": torch.tensor([0, q_len], device=dev, dtype=torch.int32),
        "kv_indptr": torch.tensor([0, prefix], device=dev, dtype=torch.int32),
        "kv_indices": torch.arange(prefix, device=dev, dtype=torch.int64),
    }
    return q, ke, ve, pools, idx


def launch(mod, q, ke, ve, out, pool, idx, q_len):
    mod.extend_attention_fwd(
        q, ke, ve, out, pool[0], pool[1], idx["qo_indptr"], idx["kv_indptr"], idx["kv_indices"],
        None, True, None, q_len, 1.0, 1.0,
    )


def compare(torch, got, ref):
    g = got.float().flatten()
    r = ref.float().flatten()
    cos = torch.nn.functional.cosine_similarity(g, r, dim=0).item()
    return {"max_abs": (g - r).abs().max().item(), "mean_abs": (g - r).abs().mean().item(), "cosine": cos,
            "finite": bool(torch.isfinite(g).all().item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    import torch

    arms = a.arms.split(",")
    assert arms[0] == "base" and all(x in ARMS for x in arms)
    mods = {}
    receipt = {"what": "Triton extend kernel: exp2 softmax and num_stages arms against the served kernel (issues 24, 18)",
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "module": a.module,
               "arms": {k: ARMS[k] for k in arms}, "rows": []}
    for spec in a.shapes.split(","):
        parts = spec.split(":")
        name, hq, hkv, d, qk8 = parts[:5]
        kv = parts[5] if len(parts) > 5 else "fp8"
        assert kv in ("fp8", "bf16")
        hq, hkv, d, qk8 = int(hq), int(hkv), int(d), int(qk8)
        if qk8 not in mods:
            mods[qk8] = load(a.module, qk8)
        mod = mods[qk8]
        for cs in a.cases.split(","):
            q_len, prefix = (int(x) for x in cs.split("x"))
            per_copy = 2 * (prefix + q_len) * hkv * d * (1 if kv == "fp8" else 2)
            ncopies = max(1, min(8, math.ceil(a.mall_mb * 2**20 / per_copy)))
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "fp8qk": qk8,
                   "kv": kv, "q_len": q_len, "prefix": prefix, "copies": ncopies, "arms": {}}
            try:
                q, ke, ve, pools, idx = make_case(torch, hq, hkv, d, q_len, prefix, ncopies, seed=q_len + prefix, kv=kv)
                outs = {arm: torch.empty(q_len, hq, d, device="cuda", dtype=torch.bfloat16) for arm in arms}
                t0 = time.time()
                for arm in arms:  # compile + warm, and the comparison outputs on copy 0
                    set_arm(arm)
                    launch(mod, q, ke, ve, outs[arm], pools[0], idx, q_len)
                torch.cuda.synchronize()
                row["compile_s"] = round(time.time() - t0, 1)
                for arm in arms:
                    row["arms"][arm] = {"check": compare(torch, outs[arm], outs["base"])}
                times = {arm: [] for arm in arms}
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in arms]
                for r in range(a.rounds):
                    for c in range(ncopies):
                        order = arms if (r + c) % 2 == 0 else list(reversed(arms))
                        for arm in order:
                            set_arm(arm)
                            s, e = ev[arms.index(arm)]
                            s.record()
                            launch(mod, q, ke, ve, outs[arm], pools[c], idx, q_len)
                            e.record()
                            e.synchronize()
                            times[arm].append(s.elapsed_time(e))
                base_med = statistics.median(times["base"])
                for arm in arms:
                    t = sorted(times[arm])
                    med = statistics.median(t)
                    row["arms"][arm].update({
                        "median_ms": round(med, 4), "p10_ms": round(t[len(t) // 10], 4),
                        "p90_ms": round(t[(9 * len(t)) // 10], 4), "n": len(t),
                        "x_base": round(med / base_med, 4),
                    })
                pairs = 2.0 * q_len * hq * (prefix + q_len / 2.0)
                row["base_gpairs_s"] = round(pairs / 2 / (base_med / 1000) / 1e9, 3)
                del q, ke, ve, pools, outs
                torch.cuda.empty_cache()
            except Exception as exc:  # one failing shape must not lose the rest of the receipt
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                torch.cuda.empty_cache()
            set_arm("base")
            receipt["rows"].append(row)
            line = " ".join(f"{k} {v.get('median_ms', '-')}ms x{v.get('x_base', '-')} cos {v['check']['cosine']:.6f}"
                            if "check" in v else k for k, v in row["arms"].items())
            print(f"{name}/{kv} {q_len}x{prefix}: {row.get('error', line)}", flush=True)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    print("EXTEND EXP2 STAGES BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
