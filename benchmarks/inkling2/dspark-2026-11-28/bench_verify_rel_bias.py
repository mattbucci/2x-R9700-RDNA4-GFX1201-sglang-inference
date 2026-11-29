import sys, torch, triton
sys.path.insert(0, "/data/sgl-dev-ink/python")
from sglang.kernels.ops.attention.inkling2_rel_bias import rel_bias_attention
dev = "cuda"; H, HKV, D, E, n = 12, 4, 128, 1024, 8
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
for prefix in (8789, 70126, 245904):
    L = prefix + n
    kb = torch.randn(L + 8, HKV, D, device=dev, dtype=torch.bfloat16); vb = torch.randn_like(kb)
    q = torch.randn(n, H, D, device=dev, dtype=torch.bfloat16); bias = torch.randn(n, H, E, device=dev, dtype=torch.bfloat16)
    idx = torch.arange(L, device=dev, dtype=torch.int32)
    for win in (0, 1024):
        res = {}
        # decode rows (patch 144's shape): row i is a sequence of length prefix + i + 1
        rows_len = t([prefix + i + 1 for i in range(n)])
        dec = lambda: rel_bias_attention(q, kb, vb, bias, idx, t(list(range(n))), t([1] * n), t([0] * n), rows_len, [1] * n,
                                         scale=D ** -0.5, window=win, decode=True)
        o_ref, _ = dec(); res["decode-rows"] = triton.testing.do_bench(dec, rep=100)
        for tile in (16, 32, 64):
            for splits in (8, 16, 48, 96):
                f = lambda: rel_bias_attention(q, kb, vb, bias, idx, t([0]), t([n]), t([0]), t([L]), None, scale=D ** -0.5, window=win,
                                               row_tile=tile, num_splits=splits, uniform_q_len=n)
                o, _ = f()
                err = ((o.float() - o_ref.float()).abs().max() / o_ref.float().abs().max()).item()
                res[f"tile{tile}/s{splits}"] = (triton.testing.do_bench(f, rep=100), err)
        best = min((v[0], k) for k, v in res.items() if k != "decode-rows")
        print(f"prefix={prefix:6} window={win:4}  decode-rows {res['decode-rows']:.3f} ms  best {best[1]} {best[0]:.3f} ms  ({res['decode-rows']/best[0]:.2f}x)")
        print("   " + "  ".join(f"{k}={v[0]:.3f}" for k, v in res.items() if k != "decode-rows"), " maxrel", max(v[1] for k, v in res.items() if k != "decode-rows"))
    del kb, vb
