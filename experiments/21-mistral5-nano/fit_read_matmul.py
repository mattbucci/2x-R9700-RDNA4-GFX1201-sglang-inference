# Offline fit of the BF16 read matmul's arithmetic from dump_read_matmul_gpu.py's cases (exact rational arithmetic).
# usage: fit_read_matmul.py <cases.json>
import json, struct, sys
from fractions import Fraction

def bf16(b): return Fraction(struct.unpack("<f", struct.pack("<I", b << 16))[0])
def f32(b): return Fraction(struct.unpack("<f", struct.pack("<I", b))[0])
def to_f32_bits(v):
    """Round an exact rational to FP32, nearest even (CPython rounds Fraction -> double correctly; double -> single
    through struct is nearest even; a double rounding needs a 53-bit tie, which sums of three 16-bit products
    within FP32's exponent range cannot produce)."""
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]
def f32_to_bf16(bits, mode="rne"):
    if mode == "rne": return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    if mode == "trunc": return (bits >> 16) & 0xFFFF
    if mode == "half_up": return ((bits + 0x8000) >> 16) & 0xFFFF      # ties away from zero in magnitude
    raise ValueError(mode)
def exact_to_bf16(v):
    """Round an exact rational to BF16 once, nearest even."""
    if v == 0: return 0
    sign = 0x8000 if v < 0 else 0; a = abs(v)
    lo = to_f32_bits(a) >> 16; best = None
    for cand in (lo - 1, lo, lo + 1, lo + 2):
        if cand < 0: continue
        d = abs(bf16(cand) - a)
        if best is None or d < best[0] or (d == best[0] and cand % 2 == 0 and best[1] % 2 == 1): best = (d, cand)
    return sign | best[1]

ORDERS = ((0, 1, 2), (1, 2, 0), (0, 2, 1))
data = json.load(open(sys.argv[1])); cases = data["cases"]
print("totals:", json.dumps(data["totals"]))
names = ["exact sum, one rounding"] + [f"FP32 order {o}, {m}" for m in ("rne", "trunc", "half_up") for o in ORDERS] + ["FP32 matmul's bits, rne", "FP32 matmul's bits, trunc", "FP32 matmul's bits, half_up"]
hits = {n: 0 for n in names}; sanity = 0; fp32_order = {}; pos = {"alone_same": 0, "moved_same": 0, "folded_same": 0}
which = []
for c in cases:
    f = [bf16(b) for b in c["f"]]; x = [bf16(b) for b in c["x"]]; p = [f[i] * x[i] for i in range(3)]
    want = c["matmul"]; got = {"exact sum, one rounding": exact_to_bf16(sum(p))}
    for o in ORDERS:
        a, b, cc = o
        s1 = f32(to_f32_bits(p[a] + p[b])); s2 = to_f32_bits(s1 + p[cc])
        for m in ("rne", "trunc", "half_up"): got[f"FP32 order {o}, {m}"] = f32_to_bf16(s2, m)
        if o == ORDERS[0]: sanity += (s2 == c["order_fp32"][0])
    for m in ("rne", "trunc", "half_up"): got[f"FP32 matmul's bits, {m}"] = f32_to_bf16(c["matmul_fp32"], m)
    for n in names: hits[n] += (got[n] == want)
    key = tuple(i for i in range(3) if c["matmul_fp32"] == c["order_fp32"][i]); fp32_order[key] = fp32_order.get(key, 0) + 1
    pos["alone_same"] += c["matmul_row_alone"] == want; pos["moved_same"] += c["matmul_row_moved"] == want; pos["folded_same"] += c["matmul_folded_mm"] == want
    which.append((c["rows"], c["row"], c["col"], c["col"] % 8, c["col"] % 32, [n for n in names[:10] if got[n] == want]))
print(f"cases {len(cases)}; my FP32 order-0 emulation equals the GPU's on {sanity}")
for n in names: print(f"  {n}: reproduces the BF16 matmul on {hits[n]} of {len(cases)}")
print("FP32 matmul's bits equal FP32 order(s) [index list]: cases", {str(k): v for k, v in fp32_order.items()})
print("position: same result for the row alone / moved one position / through the folded mm path:", pos)
for w in which[:40]: print("  rows %d row %d col %d (mod 8 %d, mod 32 %d): %s" % w)

# ---- fused multi-operand adder: products exact, aligned to the largest exponent at 2^-(23+g) of it, cut there
# (toward zero, toward minus infinity or to nearest), summed exactly, then rounded once to BF16 ("direct") or to
# FP32 and then BF16 ("via_fp32"). The exponent is the product's own ("product") or the sum of the operands'
# exponent fields ("operands", before the product is normalized).
import math
def _quant(v, unit, mode):
    q = v / unit
    return (math.trunc(q) if mode == "zero" else math.floor(q) if mode == "floor" else round(q)) * unit
def _eop(bits):
    e = (bits >> 7) & 0xFF
    return (e - 127) if e else -126
res = {}
for ref in ("product", "operands"):
    for g in range(-2, 9):
        for mode in ("zero", "floor", "rne"):
            for fin in ("direct", "via_fp32"):
                hit = 0
                for c in cases:
                    f = [bf16(b) for b in c["f"]]; x = [bf16(b) for b in c["x"]]; p = [f[i] * x[i] for i in range(3)]
                    es = [(math.floor(math.log2(abs(p[i]))) if ref == "product" else _eop(c["f"][i]) + _eop(c["x"][i])) for i in range(3) if p[i] != 0]
                    if not es: got = 0
                    else:
                        s = sum(_quant(q, Fraction(2) ** (max(es) - 23 - g), mode) for q in p)
                        got = exact_to_bf16(s) if fin == "direct" else f32_to_bf16(to_f32_bits(s), "rne")
                    hit += got == c["matmul"]
                res[(ref, g, mode, fin)] = hit
print("fused-adder models (exponent from, guard bits, cut, final rounding): cases reproduced")
for k, v in sorted(res.items(), key=lambda kv: -kv[1])[:8]: print(f"  {k}: {v} of {len(cases)}")
