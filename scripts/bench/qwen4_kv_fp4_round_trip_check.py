"""Qwen4 K/V FP4 round trip on this GPU: the fused Triton kernel against the PyTorch reference chain.
Bit equality at served shapes (decode 1 row, prefill 1,024 and 4,096 rows; head_dim 128 and 256), on random,
scaled, zero, tiny and huge inputs, both devices; then the time of each path at 1 row."""
import sys, time, torch
sys.stdout.reconfigure(line_buffering=True)
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4

def fused(x, hd):
    return rope_tail_fake_quant_fp4(x.view(x.shape[0], x.shape[1] // hd, hd), None, 0, compressed_kv=True).view(x.shape)

def say(m):
    if TRACE: print("STEP", m, flush=True)

import os
TRACE = os.environ.get("TRACE") == "1"
bad = 0
for dev in range(torch.cuda.device_count()):
    d = f"cuda:{dev}"; torch.cuda.set_device(dev); g = torch.Generator(device=d).manual_seed(7 + dev)
    for hd in (128, 256):
        for rows in (1, 3, 1024, 4096):
            for heads in (1, 2, 4):
                for name, scale in (("unit", 1.0), ("small", 1e-3), ("big", 300.0), ("tiny", 1e-30), ("zero", 0.0)):
                    x = (torch.randn(rows, heads * hd, device=d, generator=g) * scale).to(torch.bfloat16)
                    if name == "unit" and rows > 1: x[1, :16] = 0
                    say(f"{d} hd={hd} rows={rows} heads={heads} {name}: ref"); ref = fake_quant_compressed_kv(x); torch.cuda.synchronize(d)
                    say(f"{d} hd={hd} rows={rows} heads={heads} {name}: fused"); out = fused(x, hd); torch.cuda.synchronize(d)
                    same = out.dtype == ref.dtype and out.shape == ref.shape and torch.equal(out.view(torch.int16), ref.view(torch.int16))
                    if not same:
                        bad += 1
                        diff = (out.float() - ref.float()).abs()
                        print(f"MISMATCH {d} hd={hd} rows={rows} heads={heads} {name}: {int((out.view(torch.int16) != ref.view(torch.int16)).sum())} of {x.numel()} differ, max abs {float(diff.max()):.3e}, dtypes {out.dtype} {ref.dtype}")
    for hd, heads in ((128, 2), (256, 1)):
        x = torch.randn(1, heads * hd, device=d, generator=g).to(torch.bfloat16)
        for fn, label in ((lambda: fake_quant_compressed_kv(x), "torch"), (lambda: fused(x, hd), "fused")):
            for _ in range(50): fn()
            torch.cuda.synchronize(d); t = time.perf_counter()
            for _ in range(2000): fn()
            torch.cuda.synchronize(d); print(f"{d} 1 row x {heads*hd}: {label} {(time.perf_counter()-t)/2000*1e6:.1f} us a call")
print("RESULT", "BIT-EQUAL" if bad == 0 else f"{bad} MISMATCHED CASES"); sys.exit(1 if bad else 0)
