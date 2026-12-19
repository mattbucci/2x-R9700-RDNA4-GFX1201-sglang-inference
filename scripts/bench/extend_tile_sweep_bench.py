#!/usr/bin/env python3
"""Issue 18: the Triton extend kernel's tile at head dim 512 (Gemma 4's global layers) on gfx1201.

On HIP the extend kernel takes BLOCK_M 64, BLOCK_N 64, 4 warps at every head dim; at 512 a 64-row bf16 query tile
alone is 64 KB, the card's whole LDS. Gemma 4 12B prefills 176K tokens at ~570 tok/s against ~1,010 for
Qwen3.6-27B. This times one extend call of a global layer (fp8 cache, the live kernel as served: patch 172's casts,
the preset's QK path) per tile through the module's `_EXTEND_TILE_OVERRIDE` (SGLANG_EXTEND_TILE), for chunk sizes
1,024 / 4,096 / 8,192 behind a prefix, and reports the median time, the attention TFLOP/s, a projected cost per
prompt token (time / chunk rows), and the max abs difference against the served tile (BLOCK_N reorders the
softmax accumulation; BLOCK_M alone should not). Shapes are per rank at TP=2: name:q_heads:kv_heads:head_dim:fp8qk.

usage: extend_tile_sweep_bench.py --out <json> [--shapes ...] [--cases QxP,...] [--tiles BM,BN,W;...]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

SHAPES = "gemma4-12b-global:8:1:512:0,gemma4-31b-global:16:2:512:0"
CASES = "1024x88064,4096x88064,8192x88064,1024x172032,4096x172032"
TILES = "64,64,4;32,64,4;32,32,4;16,64,4;16,32,4;64,32,4;32,64,8;64,64,8;32,128,4;16,128,4"
DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--tiles", default=TILES)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    import torch

    tiles = [tuple(int(x) for x in t.split(",")) for t in a.tiles.split(";") if t.strip()]
    receipt = {"what": "extend kernel tile sweep per shape (issue 18)", "device": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "tiles": [list(t) for t in tiles], "rows": []}
    mods = {}
    for spec in a.shapes.split(","):
        name, hq, hkv, d, qk8 = spec.split(":")
        hq, hkv, d, qk8 = int(hq), int(hkv), int(d), int(qk8)
        if qk8 not in mods:
            os.environ["SGLANG_EXTEND_FP8_QK"] = str(qk8)
            for k in [k for k in sys.modules if k.startswith("sglang.kernels.ops.attention.extend_attention")]:
                del sys.modules[k]
            import importlib
            mods[qk8] = importlib.import_module("sglang.kernels.ops.attention.extend_attention")
            assert mods[qk8]._EXTEND_FP8_QK == bool(qk8)
        mod = mods[qk8]
        receipt.setdefault("module", {"file": mod.__file__, "hwcvt": bool(getattr(mod, "_EXTEND_HWCVT", False))})
        for case in a.cases.split(","):
            q_len, prefix = (int(x) for x in case.split("x"))
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "fp8qk": qk8, "q_len": q_len,
                   "prefix": prefix, "tiles": {}}
            try:
                g = torch.Generator(device=DEV).manual_seed(q_len + prefix)
                q = torch.randn(q_len, hq, d, device=DEV, generator=g).to(torch.bfloat16)
                ke = torch.randn(q_len, hkv, d, device=DEV, generator=g).to(torch.bfloat16)
                ve = torch.randn(q_len, hkv, d, device=DEV, generator=g).to(torch.bfloat16)
                pools = []
                for c in range(2):  # each copy > the 64 MB MALL at these prefixes
                    k = (torch.randn(2 * prefix + q_len, hkv, d, device=DEV, generator=g) * 0.5).to(torch.float8_e4m3fn)
                    v = (torch.randn(2 * prefix + q_len, hkv, d, device=DEV, generator=g) * 0.5).to(torch.float8_e4m3fn)
                    pools.append((k, v))
                qo = torch.tensor([0, q_len], device=DEV, dtype=torch.int32)
                kvp = torch.tensor([0, prefix], device=DEV, dtype=torch.int32)
                kvi = torch.arange(prefix + q_len, 2 * prefix + q_len, device=DEV, dtype=torch.int64)
                outs = {}

                def call(t, c):
                    mod._EXTEND_TILE_OVERRIDE = t
                    o = outs.setdefault(t, torch.empty(q_len, hq, d, device=DEV, dtype=torch.bfloat16))
                    mod.extend_attention_fwd(q, ke, ve, o, pools[c][0], pools[c][1], qo, kvp, kvi,
                                             None, True, None, q_len, 1.0, 1.0)

                ok = []
                for t in tiles:
                    try:
                        call(t, 0)
                        torch.cuda.synchronize()
                        ok.append(t)
                    except Exception as exc:  # a tile that does not fit is a result
                        row["tiles"][",".join(map(str, t))] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
                        torch.cuda.synchronize()
                times = {t: [] for t in ok}
                ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(a.rounds):
                    for c in range(2):
                        for t in (ok if (r + c) % 2 == 0 else list(reversed(ok))):
                            ev[0].record()
                            call(t, c)
                            ev[1].record()
                            ev[1].synchronize()
                            times[t].append(ev[0].elapsed_time(ev[1]))
                flops = 4.0 * hq * d * q_len * (prefix + (q_len + 1) / 2)
                ref = outs.get(tiles[0]) if tiles[0] in ok else None
                for t in ok:
                    med = statistics.median(times[t])
                    res = {"median_ms": round(med, 3), "tflops": round(flops / (med / 1000) / 1e12, 2),
                           "us_per_prompt_token": round(med * 1000 / q_len, 2)}
                    if ref is not None:
                        res["max_abs_diff_vs_first"] = (outs[t].float() - ref.float()).abs().max().item()
                    row["tiles"][",".join(map(str, t))] = res
                base = row["tiles"].get(",".join(map(str, tiles[0])), {}).get("median_ms")
                print(f"{name} {q_len}x{prefix}: " + " | ".join(
                    f"{k} {v['median_ms']} ms {v['tflops']} TF" + (f" x{v['median_ms'] / base:.3f}" if base else "")
                    if "median_ms" in v else f"{k} ERR" for k, v in row["tiles"].items()), flush=True)
                pools = None
                torch.cuda.empty_cache()
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(f"{name} {q_len}x{prefix}: {row['error']}", flush=True)
                torch.cuda.empty_cache()
            receipt["rows"].append(row)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    print("EXTEND TILE SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
