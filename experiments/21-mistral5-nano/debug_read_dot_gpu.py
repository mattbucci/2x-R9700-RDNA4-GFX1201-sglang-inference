# The dot read differed from the BF16 matmul on 1 of 53,379,072 adversarial elements (0 of 841 million random).
# Find such elements again (more adversarial data, every kernel layout), and for each dump: inputs, the matmul,
# the model, each layout's result, the FP32 accumulator of all 16 lanes of the instruction, and repeats.
# usage: debug_read_dot_gpu.py <tree>/python <out.json>
import json, re, sys
sys.path.insert(0, sys.argv[1])
import torch
torch.set_default_dtype(torch.bfloat16)
import triton
import triton.language as tl
from sglang.kernels.ops.elementwise import shortcut_residual as sr

dev = torch.device("cuda:0"); H, S = 3072, 3
src = open(__file__.replace("debug_read_dot_gpu.py", "test_read_dot_gpu.py")).read()
exec(re.search(r"def parts\(t\):.*?(?=\nnorm = RMSNorm)", src, re.S).group(0))            # parts, model
exec(re.search(r"def adversarial\(.*?(?=\nadv = )", src, re.S).group(0))                  # adversarial

@triton.jit
def _read_dot_kernel(x_ptr, f_ptr, out_ptr, n_cols, S: tl.constexpr, BLOCK_N: tl.constexpr, LAYOUT: tl.constexpr, KPOS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    cm = cols < n_cols
    ks = tl.arange(0, 16) - KPOS
    km = (ks >= 0) & (ks < S)
    f = tl.load(f_ptr + ks, mask=km, other=0.0)
    xs = tl.load(x_ptr + row * (S * n_cols) + ks[:, None] * n_cols + cols[None, :], mask=km[:, None] & cm[None, :], other=0.0)
    if LAYOUT == 0:
        y = tl.max(tl.dot(tl.broadcast_to(f[None, :], (16, 16)), xs), axis=0)
    else:
        y = tl.max(tl.dot(tl.trans(xs), tl.broadcast_to(f[:, None], (16, 16))), axis=1)
    tl.store(out_ptr + row * n_cols + cols, y.to(tl.bfloat16), mask=cm)

@triton.jit
def _lanes_kernel(x_ptr, f_ptr, out_ptr, n_cols, row, c0, S: tl.constexpr, BLOCK_N: tl.constexpr):
    # The FP32 accumulator of every lane: out [16, BLOCK_N] for one token row and one column block.
    cols = c0 + tl.arange(0, BLOCK_N)
    cm = cols < n_cols
    k = tl.arange(0, 16)
    km = k < S
    f = tl.load(f_ptr + k, mask=km, other=0.0)
    xs = tl.load(x_ptr + row * (S * n_cols) + k[:, None] * n_cols + cols[None, :], mask=km[:, None] & cm[None, :], other=0.0)
    acc = tl.dot(tl.broadcast_to(f[None, :], (16, 16)), xs)
    tl.store(out_ptr + k[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :], acc)

def dot_read(streams, factors, block_n=64, layout=0, kpos=0, warps=4):
    rows = streams.shape[0]; out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    _read_dot_kernel[(rows, triton.cdiv(H, block_n))](streams, factors, out, H, S=S, BLOCK_N=block_n, LAYOUT=layout, KPOS=kpos,
                                                      num_warps=warps, num_stages=1, matrix_instr_nonkdim=16)
    return out
def b16(t): return int(t.contiguous().view(torch.int16).to(torch.int32).item() & 0xFFFF)
def b32(t): return int(t.contiguous().view(torch.int32).to(torch.int64).item() & 0xFFFFFFFF)
VARIANTS = {"A=factors k0 64": dict(block_n=64, layout=0, kpos=0), "A=factors k0 256": dict(block_n=256, layout=0, kpos=0),
            "A=streams k0 64": dict(block_n=64, layout=1, kpos=0), "A=factors k13 64": dict(block_n=64, layout=0, kpos=13)}
bad = {n: 0 for n in VARIANTS}; elements = 0; cases = []; model_bad = fp32_bad = 0; special = {"nan": 0, "inf": 0}
with torch.no_grad():
    for seed in range(24):
        torch.manual_seed(100 + seed)
        factors = torch.sigmoid(torch.randn(S, device=dev) * 2.0).to(torch.bfloat16)
        for rows in (1, 61, 1024):
            for scale in (1e-3, 1.0, 37.0, 3e4):
                streams = adversarial(rows, factors, scale, 1000 * seed + rows)
                want = torch.matmul(factors, streams.view(rows, S, H)); elements += want.numel()
                special["nan"] += int(torch.isnan(want.float()).sum()); special["inf"] += int(torch.isinf(want.float()).sum())
                mdl = model(streams, factors); model_bad += int((mdl != want).sum()); fp32_bad += int((sr.wide_read(streams, factors, S) != want).sum())
                got = {n: dot_read(streams, factors, **kw) for n, kw in VARIANTS.items()}
                miss = torch.zeros_like(want, dtype=torch.bool)
                for n in VARIANTS: m = got[n] != want; bad[n] += int(m.sum()); miss |= m
                for r, c in miss.nonzero().tolist()[:8]:
                    lanes = torch.empty((16, 64), dtype=torch.float32, device=dev); c0 = c // 64 * 64
                    _lanes_kernel[(1,)](streams, factors, lanes, H, r, c0, S=S, BLOCK_N=64, num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
                    lane_bits = [b32(lanes[m, c - c0]) for m in range(16)]
                    again = [b16(dot_read(streams, factors)[r, c]) for _ in range(3)]
                    alone = b16(dot_read(streams[r:r + 1].contiguous(), factors)[0, c])
                    mm_again = [b16(torch.matmul(factors, streams.view(rows, S, H))[r, c]) for _ in range(3)]
                    cases.append({"seed": seed, "rows": rows, "scale": scale, "row": r, "col": c,
                                  "f": [b16(v) for v in factors], "x": [b16(v) for v in streams.view(rows, S, H)[r, :, c]],
                                  "matmul": b16(want[r, c]), "matmul_again": mm_again, "model": b16(mdl[r, c]),
                                  "dot": {n: b16(got[n][r, c]) for n in VARIANTS}, "dot_again": again, "dot_row_alone": alone,
                                  "lanes_fp32": lane_bits, "lanes_distinct": len(set(lane_bits)),
                                  "fp32_order0": b32(((streams.view(rows, S, H)[r, 0, c].float() * factors[0].float() + streams.view(rows, S, H)[r, 1, c].float() * factors[1].float()) + streams.view(rows, S, H)[r, 2, c].float() * factors[2].float()))})
print(f"{elements} adversarial elements; unequal to the matmul: dot read {bad}, model {model_bad}, FP32 kernel {fp32_bad}; matmul NaN/Inf {special}", flush=True)
json.dump({"elements": elements, "bad": bad, "model_bad": model_bad, "fp32_bad": fp32_bad, "cases": cases}, open(sys.argv[2], "w"))
for c in cases[:12]: print("  ", json.dumps(c), flush=True)
print("READ DOT DEBUG DONE", flush=True)
