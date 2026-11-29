#!/usr/bin/env python3
# Ported from the 2x RTX 3090 rig (patches/inkling2-main/tests/test_bidir.py) for kernels/ops/attention/inkling2_rel_bias.py
# (patch 145). One GPU, no server: PYTHONPATH=/data/sgl-v0523/python python scripts/test/inkling2_rel_bias_bidir.py  ->  WORST <err> PASS
# Bidirectional block attention (the DSpark draft) vs an fp32 reference: every block row sees the cached prefix
# and the whole block; a window starts WINDOW + 1 positions before the block (FA4's block-anchored window).
# bf16 on CUDA; under TRITON_INTERPRET=1 (CPU) the interpreter is only valid in fp32, so the test switches dtype.
import os, torch
dev = "cuda" if os.environ.get("TRITON_INTERPRET") != "1" else "cpu"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
from sglang.kernels.ops.attention.inkling2_rel_bias import rel_bias_attention
torch.manual_seed(0)
H, HKV, D = 12, 4, 64
def ref(q, k, v, lo, scale):
    G = H // HKV
    kk = k[lo:].float().repeat_interleave(G, 1); vv = v[lo:].float().repeat_interleave(G, 1)
    s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * scale
    return torch.einsum("hnl,lhd->nhd", torch.softmax(s, -1), vv), torch.logsumexp(s, -1).T
worst = 0.0
for window, prefix, new, fixed in ((0, 300, 8, True), (40, 300, 8, True), (40, 20, 8, True), (0, 300, 8, False), (40, 300, 8, False)):
    L = prefix + new; slots = L + 32
    kb = torch.randn(slots, HKV, D, dtype=dt, device=dev); vb = torch.randn_like(kb)
    perm = torch.randperm(slots).to(torch.int32).to(dev)
    first = max(0, prefix - window) if window else 0  # the backend's window rail: the last `window` prefix tokens
    rail = perm[first:prefix]; newloc = perm[prefix:L]
    q = torch.randn(new, H, D, dtype=dt, device=dev)
    t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    o, lse = rel_bias_attention(q, kb, vb, None, rail, t([0]), t([new]), t([0]) - t([first]), t([L]), [new], scale=D ** -0.5,
                                window=window, kv_first=t([first]), new_loc=newloc, fixed_blocks=fixed, bidir=True,
                                out_dtype=torch.float32)
    # anchored start = prefix - window - 1, clipped by what the rail holds
    lo = max(first, prefix - window - 1) if window else 0
    kk = kb[perm[:L].long()]; vv = vb[perm[:L].long()]
    ro, rl = ref(q, kk, vv, lo, D ** -0.5)
    e = ((o.float() - ro).abs().max() / ro.abs().max()).item(); worst = max(worst, e)
    print(f"window={window:3} prefix={prefix:3} new={new} fixed={fixed}: err {e:.2e}  lse err {(lse - rl).abs().max().item():.1e}")
print("WORST", worst, "PASS" if worst < 2e-2 else "FAIL")
