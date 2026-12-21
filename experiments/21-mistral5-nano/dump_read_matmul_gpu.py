# What arithmetic does the BF16 matmul of the wide-residual read do on gfx1201? One card, no server.
# For every element where torch.matmul(factors, streams) differs from the FP32 stream-order sum, dump the six
# input bit patterns, the matmul's result, the three FP32 orders, and what the same matmul returns for that row
# alone, at another batch position, through the folded (mm) path and in FP32. The rule is then fitted offline.
# usage: dump_read_matmul_gpu.py <tree>/python <out.json>
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
from sglang.kernels.ops.elementwise import shortcut_residual as sr

dev = torch.device("cuda:0"); H, S = 3072, 3
def bits(t): return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def bits32(t): return t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
def orders(streams, factors):
    p = streams.view(-1, S, H).float() * factors.float().view(1, S, 1)   # exact in FP32
    return [((p[:, a] + p[:, b]) + p[:, c]) for a, b, c in sr.READ_ORDERS]
cases = []; totals = {"elements": 0, "differ_order0": 0, "kernel_order0_equals_torch_fp32": 0, "tensors": 0,
                      "fp32_matmul_rounded_equals_bf16_matmul": 0, "fp32_matmul_equals_order": [0, 0, 0],
                      "folded_mm_equals_bmm": 0, "fp32_matmul_differs_from_every_order_elements": 0}
with torch.no_grad():
    for seed in range(int(sys.argv[3]) if len(sys.argv) > 3 else 12):
        torch.manual_seed(seed)
        factors = torch.sigmoid(torch.randn(S, device=dev) * 2.0).to(torch.bfloat16)
        for rows in (1, 7, 64, 513, 1024, 4096):
            for scale in (1e-3, 1.0, 37.0, 3e4):
                streams = (torch.randn(rows, S * H, device=dev, dtype=torch.float32) * scale).to(torch.bfloat16)
                split = streams.view(rows, S, H)
                want = torch.matmul(factors, split)
                o32 = orders(streams, factors); o16 = [o.to(torch.bfloat16) for o in o32]
                kern = sr.wide_read(streams, factors, S)
                want32 = torch.matmul(factors.float(), split.float())                       # FP32 batched GEMM
                folded = torch.mv(split.transpose(1, 2).reshape(-1, S), factors).view(rows, H)  # the mm path
                totals["tensors"] += 1; totals["elements"] += want.numel()
                totals["kernel_order0_equals_torch_fp32"] += bool(torch.equal(kern, o16[0]))
                totals["fp32_matmul_rounded_equals_bf16_matmul"] += bool(torch.equal(want32.to(torch.bfloat16), want))
                for i in range(3): totals["fp32_matmul_equals_order"][i] += bool(torch.equal(want32, o32[i]))
                totals["fp32_matmul_differs_from_every_order_elements"] += int(((want32 != o32[0]) & (want32 != o32[1]) & (want32 != o32[2])).sum())
                totals["folded_mm_equals_bmm"] += bool(torch.equal(folded, want))
                miss = (want != o16[0]).nonzero()
                totals["differ_order0"] += miss.shape[0]
                for r, c in miss.tolist()[:40]:
                    alone = torch.matmul(factors, split[r:r + 1])[0, c]
                    moved = torch.matmul(factors, torch.roll(split, 1, dims=0))[(r + 1) % rows, c]
                    cases.append({
                        "seed": seed, "rows": rows, "scale": scale, "row": r, "col": c,
                        "f": bits(factors).tolist(), "x": bits(split[r, :, c]).tolist(),
                        "matmul": int(bits(want[r, c])), "matmul_row_alone": int(bits(alone)), "matmul_row_moved": int(bits(moved)),
                        "matmul_folded_mm": int(bits(folded[r, c])),
                        "matmul_fp32": int(bits32(want32[r, c])), "order_fp32": [int(bits32(o[r, c])) for o in o32],
                        "order_bf16": [int(bits(o[r, c])) for o in o16],
                    })
json.dump({"totals": totals, "cases": cases}, open(sys.argv[2], "w"))
print("totals:", json.dumps(totals), flush=True)
print(f"cases dumped: {len(cases)}", flush=True)
for c in cases[:6]: print("  ", json.dumps(c), flush=True)
print("READ MATMUL DUMP DONE", flush=True)
