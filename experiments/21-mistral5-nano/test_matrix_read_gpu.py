#!/usr/bin/env python3
"""Mistral 5 Nano (issue #82), one gfx1201 card, no server. The production wide-residual read on the matrix
instruction (shortcut_residual.wide_read(matrix=True), streams in k slots 1-3) against the BF16 matmul it replaces:
  random streams, streams whose first two products nearly cancel, and the tie family of tie_family_gpu.py
  (a large product on a BF16 rounding tie beside two small products of opposite sign) at 1 to 1,024 rows.
Columns: slots 1-3 (production), slots 0-2, slots 13-15, the FP32-accumulator kernel. Then timings with the norm.
usage: test_matrix_read_gpu.py <sglang python dir> [seeds, default 6]"""
import sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import tie_family_gpu as tf
from sglang.kernels.ops.elementwise import shortcut_residual as sr
from sglang.srt.layers.layernorm import RMSNorm

SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
dev = torch.device("cuda"); H = 3072; S = 3
COLS = ("slots 1-3", "slots 0-2", "slots 13-15", "fp32 kernel")
ok = True


def reads(streams, factors):
    return (sr.wide_read(streams, factors, S, matrix=True), sr.wide_read(streams, factors, S, matrix=True, matrix_slot0=0),
            sr.wide_read(streams, factors, S, matrix=True, matrix_slot0=13), sr.wide_read(streams, factors, S))


def count(tot, streams, factors):
    want = torch.matmul(factors, streams.view(-1, S, H))
    tot["elements"] += want.numel()
    for name, got in zip(COLS, reads(streams, factors)):
        tot[name] += int((got != want).sum())


def report(label, tot):
    global ok
    ok &= tot["slots 1-3"] == 0
    print(f"{label}: {tot['elements']} elements; unequal to the matmul: " + ", ".join(f"{c} {tot[c]}" for c in COLS), flush=True)


assert sr.MATRIX_READ_SLOT0 == 1
# 1. random streams, model-like factors
tot = dict.fromkeys(("elements",) + COLS, 0)
for seed in range(SEEDS):
    g = torch.Generator(device="cpu").manual_seed(1000 + seed)
    factors = torch.sigmoid(torch.randn(S, generator=g) * 2.0).to(dev, torch.bfloat16)
    for rows in (1, 4, 61, 256, 1024):
        for scale in (1e-3, 1.0, 37.0, 3e4):
            count(tot, (torch.randn(rows, S * H, generator=g) * scale).to(dev, torch.bfloat16), factors)
report("random", tot)

# 2. products 0 and 1 nearly cancel, the third is 2^-2..2^-17 of them
tot = dict.fromkeys(("elements",) + COLS, 0)
for seed in range(SEEDS * 2):
    g = torch.Generator(device="cpu").manual_seed(2000 + seed)
    factors = torch.sigmoid(torch.randn(S, generator=g) * 2.0).to(dev, torch.bfloat16)
    for rows in (1, 61, 1024):
        for scale in (1e-3, 1.0, 37.0, 3e4):
            first = (torch.randn(rows, H, generator=g) * scale).to(dev, torch.bfloat16)
            second = (-(first.float() * factors[0].float()) / factors[1].float()).to(torch.bfloat16)
            third = (torch.randn(rows, H, generator=g) * scale * torch.exp2(-torch.randint(2, 18, (rows, H), generator=g).float())).to(dev, torch.bfloat16)
            count(tot, torch.cat([first, second, third], dim=1).contiguous(), factors)
report("near-cancel", tot)

# 3. tie family at several row counts
tot = dict.fromkeys(("elements",) + COLS, 0); differ = 0
rng = np.random.default_rng(83)
factor_sets = [[15507, 16121, 16246]]
while len(factor_sets) < 6:
    m = rng.integers(128, 256, 3); e = rng.integers(-6, 0, 3)
    if all(tf.TIES[int(v)] for v in m): factor_sets.append([int(b) for b in tf.bf_bits(np.zeros(3, dtype=np.int64), e, m)])
for fb in factor_sets:
    factors = torch.from_numpy(np.array(fb, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).to(dev)
    for w in range(3):
        for rows in (1, 4, 61, 1024):
            built = tf.build(rng, fb, w, 3_000_000, rows)
            if built is None: continue
            xb = built[0]; sep, joint = tf.predict(fb, xb); differ += int((sep != joint).sum())
            arr = np.ascontiguousarray(xb.reshape(3, rows, H).transpose(1, 0, 2)).reshape(rows, 3 * H)
            count(tot, torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).to(dev), factors)
report(f"tie family ({differ} elements where the pairing shows)", tot)

# 4. timings (eager, us per call): matmul + RMSNorm chain, matrix read + RMSNorm, FP32 read+norm in one launch
norm = RMSNorm(H, eps=1e-6).to(dev)
norm.weight.data.copy_((torch.randn(H) * 0.5 + 1.0).to(dev, norm.weight.dtype))
from sglang.srt.layers.layernorm import triton_hip_rmsnorm_args
nargs = triton_hip_rmsnorm_args(norm)


def bench(fn, reps=200):
    for _ in range(20): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / reps * 1e6


g = torch.Generator(device="cpu").manual_seed(7)
factors = torch.sigmoid(torch.randn(S, generator=g) * 2.0).to(dev, torch.bfloat16)
for rows in (1, 4, 64, 1024):
    streams = torch.randn(rows, S * H, generator=g).to(dev, torch.bfloat16)
    chain = bench(lambda: norm(torch.matmul(factors, streams.view(rows, S, H))))
    matrix = bench(lambda: norm(sr.wide_read(streams, factors, S, matrix=True)))
    line = f"  {rows:5d} rows: chain {chain:8.1f}  matrix read + norm {matrix:8.1f}"
    if nargs is not None:
        fused = bench(lambda: sr.wide_read(streams, factors, S, norm_weight=nargs[0], eps=nargs[1]))
        line += f"  FP32 read+norm, one launch {fused:8.1f}"
        same = torch.equal(norm(sr.wide_read(streams, factors, S, matrix=True)), norm(torch.matmul(factors, streams.view(rows, S, H))))
        line += f"  read + norm equals the chain: {same}"; ok &= same
    print(line, flush=True)
print("MATRIX READ GPU TEST", "PASS" if ok else "FAIL")
