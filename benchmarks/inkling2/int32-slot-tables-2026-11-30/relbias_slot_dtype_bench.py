"""Time the Inkling 2 rel-bias kernel with int64 against int32 slot tables at the served DSpark shapes
(verify: 8 new tokens over a P-token prefix, global layer; draft: bidirectional block, global and windowed)."""
import json, sys, time, torch
from sglang.kernels.ops.attention.inkling2_rel_bias import rel_bias_attention
dev = "cuda"; H, HKV, D, E = 12, 4, 128, 2048
out = {"rows": []}
kvdt = torch.bfloat16
for P in (8192, 70000, 245000):
    n = 8; slots = P + n + 64
    kb = torch.randn(slots, HKV, D, device=dev, dtype=kvdt); vb = torch.randn_like(kb)
    perm = torch.randperm(slots, device=dev)
    q = torch.randn(n, H, D, device=dev, dtype=torch.bfloat16)
    bias = torch.randn(n, H, E, device=dev, dtype=torch.bfloat16)
    t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    for shape in ("verify-global", "draft-global", "draft-window"):
        res = {}
        outs = {}
        for name, dt in (("int64", torch.int64), ("int32", torch.int32), ("int64b", torch.int64), ("int32b", torch.int32)):
            kvi = perm[:P].to(dt).contiguous(); nl = perm[P:P + n].to(dt).contiguous()
            if shape == "verify-global":
                call = lambda: rel_bias_attention(q, kb, vb, bias, kvi, t([0]), t([n]), t([0]), t([P + n]), None, scale=D ** -0.5,
                                                  window=0, num_splits=48, row_tile=16, new_loc=nl, uniform_q_len=n)
            elif shape == "draft-global":
                call = lambda: rel_bias_attention(q, kb, vb, None, kvi, t([0]), t([n]), t([0]), t([P + n]), None, scale=D ** -0.5,
                                                  window=0, num_splits=48, row_tile=16, kv_first=t([0]), new_loc=nl, uniform_q_len=n, bidir=True)
            else:
                W = 1025; kw = kvi[P - W:].contiguous()
                call = lambda: rel_bias_attention(q, kb, vb, None, kw, t([0]), t([n]), t([-(P - W)]), t([P + n]), None, scale=D ** -0.5,
                                                  window=W, num_splits=8, row_tile=16, kv_first=t([P - W]), new_loc=nl, uniform_q_len=n, bidir=True)
            for _ in range(30): o = call()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(300): o = call()
            torch.cuda.synchronize(); res[name] = (time.perf_counter() - t0) / 300 * 1e3
            outs[name] = o[0].float()
        same = bool(torch.equal(outs["int64"], outs["int32"]))
        row = {"prefix": P, "shape": shape, "ms": {k: round(v, 4) for k, v in res.items()}, "bit_identical": same}
        out["rows"].append(row); print(row, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
