#!/usr/bin/env python3
"""Patch 175 (#18) GPU test: the extend kernel's head-dim-512 tile on gfx120x and SGLANG_EXTEND_TILE_BY_DIM.

1. The tile table: head dim 512 takes 16,64,4 on gfx120x; 256 and 128 keep 64,64,4.
2. The 16-row default is bit-identical to the old 64,64,4 tile at head dim 512 (same 64-key blocks, so the same
   reduction order): two ragged sequences behind scattered prefixes, fp8 and bf16 caches, one and two KV heads.
3. A per-head-dim entry wins over the default, and SGLANG_EXTEND_TILE wins over both.

usage: PYTHONPATH=<tree>/python python scripts/test/test_extend_tile_by_dim.py   (one card)
"""
from __future__ import annotations

import sys

import torch

DEV = "cuda"


def main() -> int:
    import sglang.kernels.ops.attention.extend_attention as mod

    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())

    gfx120 = torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx120")
    check("module is the patched tree", hasattr(mod, "_EXTEND_TILE_BY_DIM"), mod.__file__)
    check("gfx120x detected", mod._is_gfx120x == gfx120, str(mod._is_gfx120x))
    saved = (mod._EXTEND_TILE_OVERRIDE, dict(mod._EXTEND_TILE_BY_DIM))
    mod._EXTEND_TILE_OVERRIDE = None
    mod._EXTEND_TILE_BY_DIM.clear()
    tile = lambda d: mod._get_block_sizes_for_extend_attention(d, d)[3:]  # noqa: E731
    check("head dim 512 tile", tile(512) == ((16, 64, 4) if gfx120 else tile(512)), str(tile(512)))
    check("head dim 256 tile", tile(256) == (64, 64, 4), str(tile(256)))
    check("head dim 128 tile", tile(128) == (64, 64, 4), str(tile(128)))
    mod._EXTEND_TILE_BY_DIM[512] = (16, 16, 4)
    check("per-head-dim entry wins", tile(512) == (16, 16, 4) and tile(256) == (64, 64, 4), str(tile(512)))
    mod._EXTEND_TILE_OVERRIDE = (32, 32, 4)
    check("SGLANG_EXTEND_TILE wins", tile(512) == (32, 32, 4) and tile(256) == (32, 32, 4), str(tile(512)))
    mod._EXTEND_TILE_OVERRIDE = None
    mod._EXTEND_TILE_BY_DIM.clear()

    g = torch.Generator(device=DEV).manual_seed(175)
    for hq, hkv in ((8, 1), (16, 2)):
        for cache in (torch.float8_e4m3fn, torch.bfloat16):
            d = 512
            q_lens, prefixes = (777, 1024), (3001, 4096)
            n_q, n_p = sum(q_lens), sum(prefixes)
            q = torch.randn(n_q, hq, d, device=DEV, generator=g).to(torch.bfloat16)
            ke = torch.randn(n_q, hkv, d, device=DEV, generator=g).to(torch.bfloat16)
            ve = torch.randn(n_q, hkv, d, device=DEV, generator=g).to(torch.bfloat16)
            pool = 3 * n_p
            k = (torch.randn(pool, hkv, d, device=DEV, generator=g) * 0.5).to(cache)
            v = (torch.randn(pool, hkv, d, device=DEV, generator=g) * 0.5).to(cache)
            qo = torch.tensor([0, q_lens[0], n_q], device=DEV, dtype=torch.int32)
            kvp = torch.tensor([0, prefixes[0], n_p], device=DEV, dtype=torch.int32)
            kvi = torch.randperm(pool, device=DEV, generator=g)[:n_p].to(torch.int64)
            outs = []
            for override in (None, (64, 64, 4)):
                mod._EXTEND_TILE_OVERRIDE = override
                o = torch.empty(n_q, hq, d, device=DEV, dtype=torch.bfloat16)
                mod.extend_attention_fwd(q, ke, ve, o, k, v, qo, kvp, kvi, None, True, None, max(q_lens), 1.0, 1.0)
                outs.append(o)
            torch.cuda.synchronize()
            diff = (outs[0].float() - outs[1].float()).abs().max().item()
            finite = bool(torch.isfinite(outs[0]).all())
            check(f"d512 {hq}/{hkv} {str(cache).split('.')[-1]}: default tile == 64,64,4",
                  torch.equal(outs[0], outs[1]) and finite, f"max abs diff {diff:.3g}")
    mod._EXTEND_TILE_OVERRIDE, by_dim = saved
    mod._EXTEND_TILE_BY_DIM.update(by_dim)
    print(f"{'ALL PASS' if fails == 0 else f'{fails} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
