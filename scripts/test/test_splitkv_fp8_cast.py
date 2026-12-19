#!/usr/bin/env python3
"""GPU test: the gfx12 fp8 casts in the split-KV prefix stages (SGLANG_SPLITKV_HWCVT, patch 173) leave the output
bit for bit as Triton's own casts, on an fp8 cache.

Kernels: `verify_splitkv_fwd` (the per-head stage: the <= 256-token turn route and the verify fallback) and
`verify_gqa_fwd` (the GQA-packed stage of qwen38's DSpark target verify). Cases: head_dim 128 and 256, verify-sized
(8 / 16 rows) and turn-sized (64 rows) tiles, the fp8 QK dot (upcast_k off) and the bf16 upcast (upcast_k on), Flint's
learned sinks, two sequences in one call, a scattered prefix. The switch is a module global read at launch, so each
arm flips it on the module that launches the kernel.

    HIP_VISIBLE_DEVICES=0 PYTHONPATH=<tree>/python python scripts/test/test_splitkv_fp8_cast.py
"""
from __future__ import annotations

import math
import sys

import torch

import sglang.kernels.ops.attention.verify_gqa_rdna4 as vg
import sglang.kernels.ops.attention.verify_splitkv as vs

# name, kernel, q heads, kv heads, head dim, rows, upcast_k, sinks
CASES = [
    ("splitkv-d256-r8", "splitkv", 12, 2, 256, 8, False, False),
    ("splitkv-d256-r8-upk", "splitkv", 12, 2, 256, 8, True, False),
    ("splitkv-d128-r64", "splitkv", 16, 2, 128, 64, False, False),
    ("splitkv-d128-r64-upk", "splitkv", 16, 2, 128, 64, True, False),
    ("splitkv-d128-r16-sinks", "splitkv", 16, 2, 128, 16, False, True),
    ("splitkv-d256-r64-1kv", "splitkv", 8, 1, 256, 64, False, False),
    ("gqa-d256-r8", "gqa", 12, 2, 256, 8, False, False),
    ("gqa-d256-r8-upk", "gqa", 12, 2, 256, 8, True, False),
    ("gqa-d256-r16", "gqa", 12, 2, 256, 16, False, False),
]
PREFIXES = (4100, 9000)  # two sequences per call


def run(kernel, hq, hkv, d, rows, upk, sinks, hw, seed):
    vs._SPLITKV_HWCVT = hw
    vg._SPLITKV_HWCVT = hw
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    bs = len(PREFIXES)
    slots = 3 * sum(PREFIXES)
    pool_k = (rn(slots, hkv, d) * 0.6).to(torch.float8_e4m3fn)
    pool_v = (rn(slots, hkv, d) * 0.6).to(torch.float8_e4m3fn)
    kv_indices = torch.randperm(slots, device="cuda", generator=g)[: sum(PREFIXES)].to(torch.int64)
    kv_indptr = torch.tensor([0, PREFIXES[0], sum(PREFIXES)], device="cuda", dtype=torch.int32)
    qo_indptr = torch.arange(0, (bs + 1) * rows, rows, device="cuda", dtype=torch.int32)
    q = rn(bs * rows, hq, d).to(torch.bfloat16)
    ke = (rn(bs * rows, hkv, d) * 0.6).to(torch.bfloat16)
    ve = (rn(bs * rows, hkv, d) * 0.6).to(torch.bfloat16)
    sk = (rn(hq) * 0.5).float() if sinks else None
    out = torch.zeros(bs * rows, hq, d, device="cuda", dtype=torch.bfloat16)
    fn = vs.verify_splitkv_fwd if kernel == "splitkv" else vg.verify_gqa_fwd
    ran = fn(q, ke, ve, out, pool_k, pool_v, qo_indptr, kv_indptr, kv_indices, None, True, None, rows, 1.0, 1.0,
             1.0 / math.sqrt(d), logit_cap=0.0, sinks=sk, max_bs=bs, upcast_k=upk)
    torch.cuda.synchronize()
    return ran, out


def main():
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx120"), "needs a gfx120x card"
    print(f"served default: SGLANG_SPLITKV_HWCVT -> {vs._SPLITKV_HWCVT}")
    failures = 0
    for i, (name, kernel, hq, hkv, d, rows, upk, sinks) in enumerate(CASES):
        ran0, base = run(kernel, hq, hkv, d, rows, upk, sinks, False, 1000 + i)
        ran1, hw = run(kernel, hq, hkv, d, rows, upk, sinks, True, 1000 + i)
        if not (ran0 and ran1):
            failures += 1
            print(f"FAIL {name:24s} the kernel declined the case (ran {ran0}/{ran1})")
            continue
        same = torch.equal(base.view(torch.int16), hw.view(torch.int16))
        finite = bool(torch.isfinite(hw.float()).all())
        ok = same and finite
        failures += not ok
        diff = (base.float() - hw.float()).abs().max().item()
        print(f"{'PASS' if ok else 'FAIL'} {name:24s} {'bit-identical' if same else f'max diff {diff:.3g}'}"
              f"{'' if finite else ' NON-FINITE'}")
    print(f"{failures} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
