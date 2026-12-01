#!/usr/bin/env python3
"""LoopCD-Hidden against its formula, from the layer dumps of one forward (patch 153).

    SGLANG_INKLING2_DUMP_DIR=<dir> SGLANG_RDNA4_INKLING_LOOPCD=1 SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden \\
        SGLANG_INKLING2_DUMP_TOKENS=<rows> scripts/launch.sh inkling2   # the first forward of <rows> rows writes <dir>/*.pt
    python scripts/test/inkling2_loopcd_hidden_dump_check.py <dir> --strength 0.25 [--stock <dir of a LoopCD-off boot>]

The coda's input must be h_R + w (h_R - h_1) in FP32, rounded to bf16 (h_R itself on the rows of a thinking block), with h_R and h_1 the outputs of the loop
core's last layer on the final and the first pass. With --stock, every dump ahead of the contrast must equal the
stock server's bit for bit (same first forward), and the coda's must differ.
"""
import argparse
import pathlib
import re
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=pathlib.Path)
ap.add_argument("--strength", type=float, default=0.25)
ap.add_argument("--stock", type=pathlib.Path)
a = ap.parse_args()
load = lambda d, n: torch.load(d / f"{n}.pt", map_location="cpu")
tags = sorted(p.stem for p in a.dir.glob("layer*_p*.pt"))
core = [(int(m[1]), int(m[2])) for t in tags if (m := re.fullmatch(r"layer(\d+)_p(\d+)", t)) and int(m[2]) > 0]
last_layer, passes = max(l for l, _ in core), max(p for _, p in core) + 1
first, final = load(a.dir, f"layer{last_layer:02d}_p0"), load(a.dir, f"layer{last_layer:02d}_p{passes - 1}")
got = load(a.dir, "loopcd_hidden")
want = (final + a.strength * (final - first)).to(torch.bfloat16).float()
plain = final.to(torch.bfloat16).float()
guided = (got == want).all(-1)
unguided = (got == plain).all(-1) & ~guided
bad = int((~guided & ~unguided).sum())
moved = (got - final).abs().max().item()
print(f"core ends at layer {last_layer}, {passes} passes, {got.shape[0]} rows")
print(f"coda input == h_R + {a.strength} (h_R - h_1) on {int(guided.sum())} rows, == h_R on {int(unguided.sum())} rows "
      f"(thinking blocks), neither on {bad}  (max |change| against h_R {moved:.4f})")
ok = bad == 0 and int(guided.sum()) > 0 and moved > 0
if a.stock:
    before = [t for t in tags if int(t[5:7]) <= last_layer] + ["embed"]
    after = [t for t in tags if int(t[5:7]) > last_layer] + ["final"]
    same = [t for t in before if torch.equal(load(a.dir, t), load(a.stock, t))]
    differ = [t for t in after if not torch.equal(load(a.dir, t), load(a.stock, t))]
    print(f"ahead of the contrast: {len(same)} of {len(before)} dumps equal the stock server's")
    print(f"coda and readout: {len(differ)} of {len(after)} dumps differ from the stock server's")
    ok = ok and len(same) == len(before) and len(differ) == len(after)
print("verdict:", "ok" if ok else "fail")
sys.exit(0 if ok else 1)
