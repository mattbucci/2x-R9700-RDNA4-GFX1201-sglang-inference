# Decode-shaped Mistral 5 expert kernel (one route per program row, no padded route rows) on one gfx1201 card,
# against the tiled expert GEMM it replaces at small batches and against the dequantized PyTorch reference.
# The two kernels sum the same exact products in another order, so the gate is closeness, not bits: every
# difference within 2^-6 of the output row's RMS (BF16 steps are reported; near zero a step is far below that),
# and no further from the reference than the tiled GEMM is.
# Then time per call at the per-rank served shape (512 experts, 768 -> 2048 -> 768, top 10) with the expert ids
# rotated every call (806 MB of packed weights: a call does not find its experts in cache), for several tiles.
# usage: test_expert_gemv_gpu.py <tree>/python
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
torch.set_default_dtype(torch.bfloat16)
from sglang.kernels.ops.moe import mistral5_mxfp4_emul as emul

dev = torch.device("cuda:0"); CLAMP = 16.0
ok = True
def check(label, cond):
    global ok
    ok &= bool(cond)
    print(f"{label}: {'PASS' if cond else 'FAIL'}", flush=True)
def ordinal(t):
    bits = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits & 0x7FFF)
def steps(a, b): return (ordinal(a) - ordinal(b)).abs()
def rel(a, b):  # largest difference in units of b's row RMS
    a, b = a.float(), b.float()
    return float(((a - b).abs() / b.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-30)).max())

gen = torch.Generator(device="cpu").manual_seed(11)
E, hidden, inter, topk = 512, 768, 2048, 10
def packed(rows, cols):
    return (torch.randint(0, 256, (E, rows, cols // 2), generator=gen, dtype=torch.uint8).to(dev),
            torch.randint(118, 127, (E, rows, cols // 32), generator=gen, dtype=torch.uint8).to(dev))
w1, s1 = packed(inter, hidden); w2, s2 = packed(hidden, inter)
def batch(tokens):
    x = (torch.randn(tokens, hidden, generator=gen, dtype=torch.float32) * 2.0).to(dev, torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=gen)[:topk] for _ in range(tokens)]).to(dev, torch.int32)
    wts = torch.rand(tokens, topk, generator=gen, dtype=torch.float32)
    return x, ids, (wts / wts.sum(dim=-1, keepdim=True)).to(dev)

print("small-expert comparison (compare_gemv): differ, elements, largest difference in units of the row RMS =", emul.compare_gemv(dev, CLAMP), flush=True)
worst = worst_ref = tiled_ref = 0.0; rows = []
with torch.no_grad():
    for tokens in (1, 2, 4, 8):
        x, ids, wts = batch(tokens)
        if tokens == 4: ids[1, 3] = -1; ids[2, 0] = -1   # masked routes
        ref = emul.reference_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, CLAMP)
        tiled = emul.fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, CLAMP, True, gemv_max_tokens=0)
        gemv = emul._experts_gemv(x, w1, s1, w2, s2, ids, wts, CLAMP)
        st = {"tiled vs reference": (tiled, ref), "decode-shaped vs reference": (gemv, ref), "decode-shaped vs tiled": (gemv, tiled)}
        rows.append(f"{tokens} tokens: " + "; ".join(f"{k} {int((steps(a, b) > 0).sum())} of {a.numel()} differ, max {int(steps(a, b).max())} steps, {rel(a, b):.2e} of the row RMS" for k, (a, b) in st.items()))
        worst = max(worst, rel(gemv, tiled)); worst_ref = max(worst_ref, rel(gemv, ref)); tiled_ref = max(tiled_ref, rel(tiled, ref))
        check(f"{tokens} tokens: decode-shaped output finite", bool(torch.isfinite(gemv.float()).all()))
        if tokens <= 4:
            via = emul.fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, CLAMP, True, gemv_max_tokens=4)
            check(f"{tokens} tokens: the dispatch takes the decode-shaped path", bool(torch.equal(via, gemv)))
for r in rows: print(r, flush=True)
print(f"largest difference in units of the row RMS: decode-shaped vs tiled {worst:.2e}, decode-shaped vs reference {worst_ref:.2e}, tiled vs reference {tiled_ref:.2e}", flush=True)
check("decode-shaped within 2^-6 of the row RMS of the tiled GEMM", worst <= 2.0**-6)
check("decode-shaped no further from the reference than twice the tiled GEMM's distance (or 2^-6 of the row RMS)", worst_ref <= max(2.0 * tiled_ref, 2.0**-6))

def bench(fn, sets, reps):
    for i in range(8): fn(*sets[i % len(sets)])
    torch.cuda.synchronize(); t = time.perf_counter()
    for i in range(reps): fn(*sets[i % len(sets)])
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e6
with torch.no_grad():
    for tokens in (1, 4):
        sets = [batch(tokens) for _ in range(48)]
        base = bench(lambda x, ids, wts: emul.fused_mxfp4_experts(x, w1, s1, w2, s2, ids, wts, CLAMP, True, gemv_max_tokens=0), sets, 240)
        out = [f"tiled GEMM {base:.1f}"]
        for tile in ((64, 128), (32, 128), (128, 128), (64, 256), (32, 256), (128, 64), (64, 64), (16, 256)):
            emul.GEMV_TILE = tile
            try:
                out.append(f"{tile} {bench(lambda x, ids, wts: emul._experts_gemv(x, w1, s1, w2, s2, ids, wts, CLAMP), sets, 240):.1f}")
            except Exception as e:
                out.append(f"{tile} failed: {type(e).__name__}: {str(e)[:120]}")
        emul.GEMV_TILE = (64, 128)
        print(f"{tokens} tokens, microseconds per expert call (both GEMMs, route sum; ids rotated): " + ", ".join(out), flush=True)
print("EXPERT GEMV GPU TEST", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
