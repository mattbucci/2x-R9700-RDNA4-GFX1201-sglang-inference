# Wide-residual read through the card's matrix instruction (tl.dot), against the BF16 matmul it would replace.
# One gfx1201 card, no server.
#   1. dot-read kernels (two operand layouts, product slots at k=0.. or k=13.., column blocks 64/256, and a
#      one-launch read+norm) vs torch.matmul(factors, streams): unequal elements over every case;
#   2. a model of the matmul in integer arithmetic (three exact products aligned to the largest operand-exponent
#      sum at 2^-24 of it, truncated toward minus infinity, summed, rounded to FP32 then BF16) vs the matmul;
#   3. time per call: PyTorch chain, FP32 fused kernel, dot read + RMSNorm launch, one-launch dot read+norm.
# usage: test_read_dot_gpu.py <tree>/python [seeds]
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
torch.set_default_dtype(torch.bfloat16)
import triton
import triton.language as tl
from sglang.kernels.ops.elementwise import shortcut_residual as sr
from sglang.srt.layers.layernorm import RMSNorm, triton_hip_rmsnorm_args

dev = torch.device("cuda:0"); H, S, EPS = 3072, 3, 1e-5
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ok = True
def check(label, cond):
    global ok
    ok &= bool(cond); print(f"{label}: {'PASS' if cond else 'FAIL'}", flush=True)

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
def _read_dot_norm_kernel(x_ptr, f_ptr, w_ptr, out_ptr, n_cols, eps, S: tl.constexpr, CH: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, 16)
    km = k < S
    f = tl.load(f_ptr + k, mask=km, other=0.0)
    a = tl.broadcast_to(f[None, :], (16, 16))
    for c0 in range(0, n_cols, CH):
        cols = c0 + tl.arange(0, CH)
        cm = cols < n_cols
        xs = tl.load(x_ptr + row * (S * n_cols) + k[:, None] * n_cols + cols[None, :], mask=km[:, None] & cm[None, :], other=0.0)
        tl.store(out_ptr + row * n_cols + cols, tl.max(tl.dot(a, xs), axis=0).to(tl.bfloat16), mask=cm)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(out_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * n_cols + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)

def dot_read(streams, factors, block_n=64, layout=0, kpos=0, warps=4):
    rows = streams.shape[0]; out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    _read_dot_kernel[(rows, triton.cdiv(H, block_n))](streams, factors, out, H, S=S, BLOCK_N=block_n, LAYOUT=layout, KPOS=kpos,
                                                      num_warps=warps, num_stages=1, matrix_instr_nonkdim=16)
    return out
def dot_read_norm(streams, factors, weight, ch=256, warps=8):
    rows = streams.shape[0]; out = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    _read_dot_norm_kernel[(rows,)](streams, factors, weight, out, H, EPS, S=S, CH=ch, BLOCK_N=triton.next_power_of_2(H),
                                   num_warps=warps, num_stages=1, matrix_instr_nonkdim=16)
    return out

def parts(t):
    b = t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e = (b >> 7) & 0xFF; frac = b & 0x7F
    m = torch.where(e > 0, frac + 128, frac); e = torch.where(e > 0, e, torch.ones_like(e)) - 127
    return torch.where((b >> 15) > 0, -m, m), e
def model(streams, factors):
    """The matmul as a fused adder (see the header)."""
    mx, ex = parts(streams.view(-1, S, H)); mf, ef = parts(factors)
    prod = mx * mf.view(1, S, 1); esum = ex + ef.view(1, S, 1)                   # value = prod * 2^(esum - 14)
    emax = torch.where(prod != 0, esum, torch.full_like(esum, -100000)).amax(dim=1, keepdim=True)
    d = (emax - esum).clamp(min=0, max=40)
    units = torch.where(d <= 10, prod << (10 - d).clamp(min=0), prod >> (d - 10).clamp(min=0))   # floor toward -inf
    total = units.sum(dim=1)
    val = torch.ldexp(total.double(), (emax.squeeze(1) - 24).clamp(min=-2000))
    return torch.where(total != 0, val, torch.zeros_like(val)).float().to(torch.bfloat16)

norm = RMSNorm(H, eps=EPS).to(dev); torch.manual_seed(1234)
norm.weight.data.copy_((torch.randn(H) * 0.5 + 1.0).to(dev, torch.bfloat16))
nargs = triton_hip_rmsnorm_args(norm)
print("norm is the one-launch Triton RMSNorm:", nargs is not None, flush=True)
VARIANTS = [("A=factors, k 0-2, 64 cols", dict(block_n=64, layout=0, kpos=0)), ("A=factors, k 0-2, 256 cols", dict(block_n=256, layout=0, kpos=0)),
            ("A=streams, k 0-2, 64 cols", dict(block_n=64, layout=1, kpos=0)), ("A=factors, k 13-15, 64 cols", dict(block_n=64, layout=0, kpos=13)),
            ("A=factors, k 5-7, 64 cols", dict(block_n=64, layout=0, kpos=5))]
bad = {n: 0 for n, _ in VARIANTS}; bad_norm = {256: 0, 512: 0}; bad_model = bad_model_numeric = 0; bad_fp32 = 0; elements = tensors = 0; errs = {}
with torch.no_grad():
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        factors = torch.sigmoid(torch.randn(S, device=dev) * 2.0).to(torch.bfloat16)
        for rows in (1, 7, 64, 513, 1024, 4096):
            for scale in (1e-3, 1.0, 37.0, 3e4):
                streams = (torch.randn(rows, S * H, device=dev, dtype=torch.float32) * scale).to(torch.bfloat16)
                want = torch.matmul(factors, streams.view(rows, S, H)); tensors += 1; elements += want.numel()
                for name, kw in VARIANTS:
                    try: bad[name] += int((dot_read(streams, factors, **kw) != want).sum())
                    except Exception as e: errs[name] = repr(e)[:300]; bad[name] += want.numel()
                bad_fp32 += int((sr.wide_read(streams, factors, S) != want).sum())
                got = model(streams, factors)
                bad_model += int((got.view(torch.int16) != want.contiguous().view(torch.int16)).sum()); bad_model_numeric += int((got != want).sum())
                if nargs is not None:
                    want_norm = norm(want)
                    for ch in bad_norm:
                        try: bad_norm[ch] += int((dot_read_norm(streams, factors, nargs[0], ch=ch) != want_norm).sum())
                        except Exception as e: errs[f"norm {ch}"] = repr(e)[:300]; bad_norm[ch] += want.numel()
print(f"{tensors} tensors, {elements} elements; unequal to torch.matmul:", flush=True)
for name, _ in VARIANTS: print(f"  dot read, {name}: {bad[name]}", flush=True)
for ch, n in bad_norm.items(): print(f"  one-launch dot read + norm ({ch}-column chunks) vs RMSNorm(matmul): {n}", flush=True)
print(f"  FP32 stream-order kernel: {bad_fp32}", flush=True)
print(f"  fused-adder model (integer arithmetic): {bad_model} by bits, {bad_model_numeric} by value", flush=True)
for k, v in errs.items(): print(f"  ERROR {k}: {v}", flush=True)
check("a dot read is bit-equal to the matmul on every element", min(bad.values()) == 0)
check("the one-launch dot read + norm is bit-equal to RMSNorm(matmul) on every element", min(bad_norm.values()) == 0)
check("the fused-adder model reproduces the matmul on every element", bad_model_numeric == 0)

# ---- adversarial: two products that nearly cancel and a small third one, where the adder's truncation shows ----
def adversarial(rows, factors, scale, gen_seed):
    g = torch.Generator(device="cpu").manual_seed(gen_seed)
    x0 = (torch.randn(rows, H, generator=g) * scale).to(dev, torch.bfloat16)
    x1 = (-(x0.float() * factors[0].float()) / factors[1].float()).to(torch.bfloat16)
    shift = torch.randint(2, 18, (rows, H), generator=g).to(dev)
    x2 = (torch.randn(rows, H, generator=g).to(dev) * scale * torch.exp2(-shift.float())).to(torch.bfloat16)
    return torch.cat([x0, x1, x2], dim=1).contiguous()
adv = {"elements": 0, "fp32 kernel": 0, "dot read": 0, "dot read+norm": 0, "model": 0}
with torch.no_grad():
    for seed in range(4):
        torch.manual_seed(100 + seed)
        factors = torch.sigmoid(torch.randn(S, device=dev) * 2.0).to(torch.bfloat16)
        for rows in (1, 61, 1024):
            for scale in (1e-3, 1.0, 37.0, 3e4):
                streams = adversarial(rows, factors, scale, 1000 * seed + rows)
                want = torch.matmul(factors, streams.view(rows, S, H)); adv["elements"] += want.numel()
                adv["fp32 kernel"] += int((sr.wide_read(streams, factors, S) != want).sum())
                adv["dot read"] += int((dot_read(streams, factors) != want).sum())
                adv["model"] += int((model(streams, factors) != want).sum())
                if nargs is not None: adv["dot read+norm"] += int((dot_read_norm(streams, factors, nargs[0]) != norm(want)).sum())
print("adversarial (two products nearly cancel, a small third), unequal to the matmul:", adv, flush=True)
check("adversarial data separates the reads: the FP32 kernel differs on more than 1 element in 10,000", adv["fp32 kernel"] * 10000 > adv["elements"])
check("the dot read and the model are bit-equal to the matmul on the adversarial data", adv["dot read"] == 0 and adv["dot read+norm"] == 0 and adv["model"] == 0)

def bench(fn, reps=200):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e6
torch.manual_seed(0)
factors = torch.sigmoid(torch.randn(S, device=dev) * 2.0).to(torch.bfloat16); logit = torch.randn(S, device=dev, dtype=torch.float32)
with torch.no_grad():
    for rows in (1, 4, 64, 1024):
        streams = torch.randn(rows, S * H, device=dev, dtype=torch.float32).to(torch.bfloat16); reps = 200 if rows <= 64 else 50
        def chain(): return norm(torch.matmul(torch.sigmoid(logit).to(torch.bfloat16), streams.view(rows, S, H)))
        line = f"{rows} rows, microseconds per call (eager): chain {bench(chain, reps):.1f}, FP32 fused {bench(lambda: sr.wide_read(streams, factors, S, norm_weight=nargs[0], eps=nargs[1]), reps):.1f}"
        for bn, w in ((64, 4), (256, 4), (256, 8), (1024, 8)):
            try: line += f", dot read {bn} cols/{w} warps + norm launch {bench(lambda: norm(dot_read(streams, factors, block_n=bn, warps=w)), reps):.1f}"
            except Exception as e: line += f", dot read {bn}/{w} ERROR {repr(e)[:80]}"
        for ch, w in ((256, 8), (512, 8), (256, 16)):
            try: line += f", one-launch dot read+norm {ch}/{w} {bench(lambda: dot_read_norm(streams, factors, nargs[0], ch=ch, warps=w), reps):.1f}"
            except Exception as e: line += f", one-launch {ch}/{w} ERROR {repr(e)[:80]}"
        print(line, flush=True)
print("READ DOT GPU TEST", "PASS" if ok else "FAIL", flush=True)
