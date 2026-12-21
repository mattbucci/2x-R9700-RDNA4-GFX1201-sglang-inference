# Packed MXFP4 expert kernel (gfx1201 W4A16) against the PyTorch dequantized reference, at Nano's per-rank shapes.
import sys, time
sys.path.insert(0, 'sglang/python')
import torch
from sglang.kernels.ops.moe.mistral5_mxfp4_emul import fused_mxfp4_experts, reference_mxfp4_experts
dev = 'cuda:0'; torch.manual_seed(0)
E, H, I, TOPK = 512, 768, 2048, 10
ok = True
w1 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=dev)
s1 = torch.randint(118, 124, (E, I, H // 32), dtype=torch.uint8, device=dev)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
s2 = torch.randint(116, 122, (E, H, I // 32), dtype=torch.uint8, device=dev)
for T in (1, 4, 33):
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(T)]).to(torch.int32)
    wts = torch.rand(T, TOPK, device=dev, dtype=torch.float32)
    out = fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, 16.0)
    ref = reference_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, 16.0)
    d = (out.float() - ref.float()).abs()
    rel = (d.max() / ref.float().abs().max()).item()
    fin = bool(torch.isfinite(out).all())
    print(f"T={T}: finite={fin} max_abs={d.max().item():.4g} ref_max={ref.float().abs().max().item():.4g} rel={rel:.3g}")
    ok &= fin and rel < 2e-2
x = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
ids = torch.randperm(E, device=dev)[:TOPK].view(1, -1).to(torch.int32); wts = torch.rand(1, TOPK, device=dev)
for _ in range(5): fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, 16.0)
torch.cuda.synchronize(); t = time.time()
for _ in range(100): fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, 16.0)
torch.cuda.synchronize(); print(f"M=1 call: {(time.time()-t)*10:.3f} ms")
print("KERNEL TEST", "PASS" if ok else "FAIL")
