"""Inkling 2 prefill chunk attention, one rank's shapes: the Triton extend kernel with the relative-bias score_mod
and per-token sinks (what serves prefill today) vs the grouped rel-bias split-KV kernel (patch 145) + sink epilogue."""
import sys, torch, triton
sys.path.insert(0, "/data/sgl-v0523/python")
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod
from sglang.kernels.ops.attention.inkling2_rel_bias import rel_bias_attention
dev = "cuda"; H, HKV, D, E, new = 12, 4, 128, 1024, 4096
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
torch.manual_seed(0)
for prefix in (28672, 126976, 245904):
    for win in (0, 1024):
        L = prefix + new
        kb = torch.randn(L + 8, HKV, D, device=dev, dtype=torch.bfloat16); vb = torch.randn_like(kb)
        q = torch.randn(new, H, D, device=dev, dtype=torch.bfloat16)
        bias = torch.randn(new, H, E, device=dev, dtype=torch.bfloat16)
        sinks = torch.randn(new, H, device=dev, dtype=torch.float32)
        ke, ve = kb[prefix:L].contiguous(), vb[prefix:L].contiguous()
        o = torch.empty_like(q)
        kv_idx = torch.arange(prefix, device=dev, dtype=torch.int32)
        one = torch.ones(1, device=dev, dtype=torch.float32)
        # serving clips a windowed layer's prefix rail to the last window-1 tokens and passes its start offset
        rail = torch.arange(prefix - (win - 1), prefix, device=dev, dtype=torch.int32) if win else kv_idx
        offs = t([prefix - (win - 1)]) if win else None
        def ext():
            extend_attention_fwd(q, ke, ve, o, kb, vb, t([0, new]), t([0, rail.numel()]), rail, None, True, None, new, 1.0, 1.0,
                                 sm_scale=D ** -0.5, sliding_window_size=(win - 1) if win else -1, sinks=sinks, window_kv_offsets=offs,
                                 score_mod=relative_bias_score_mod, aux_tensors=[bias], extend_seq_lens_cpu=[new])
            return o
        new_loc = torch.arange(prefix, L, device=dev, dtype=torch.int64)
        res = {}
        for tile in (16, 64):
            def rb(tile=tile):
                out, lse = rel_bias_attention(q, kb, vb, bias, kv_idx, t([0]), t([new]), t([0]), t([L]), [new],
                                              scale=D ** -0.5, window=win, row_tile=tile, new_loc=new_loc)
                return (out.float() * torch.sigmoid(lse - sinks).unsqueeze(-1)).to(torch.bfloat16)
            res[tile] = rb
        a = ext().float().clone()
        errs = {k: ((f().float() - a).abs().max() / a.abs().max()).item() for k, f in res.items()}
        te = triton.testing.do_bench(ext, rep=100)
        tr = {k: triton.testing.do_bench(f, rep=100) for k, f in res.items()}
        best = min(tr, key=tr.get)
        print(f"prefix={prefix:6} window={win:4}  extend {te:7.1f} ms   rel-bias tile16 {tr[16]:7.1f}  tile64 {tr[64]:7.1f} ms"
              f"  best {te / tr[best]:.2f}x  maxrel tile16 {errs[16]:.1e} tile64 {errs[64]:.1e}", flush=True)
        del kb, vb
