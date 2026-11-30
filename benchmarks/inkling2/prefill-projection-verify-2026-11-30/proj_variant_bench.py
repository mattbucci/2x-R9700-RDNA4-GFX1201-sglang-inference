"""Time the k/v/q prefill projection variants at the served shape (one rank, one 8192-row chunk)."""
import json, sys, time, torch
import torch.nn.functional as F
dev = "cuda:0"; T, H, kv, nq = 8192, 2304, 512, 1536 + 16 * 12 + 64
torch.manual_seed(0)
NW = 12  # rotate weights so the cache is not hot
ws = [(torch.randn(2 * kv + nq, H, device=dev) * 0.02).to(torch.bfloat16) for _ in range(NW)]
wf = [w[: 2 * kv].float() for w in ws]
wh = [w[: 2 * kv].half() for w in ws]
xs = [torch.randn(3, T, H, device=dev).to(torch.bfloat16) for _ in range(3)]
bf = torch.bfloat16
def base(x, i):
    w = ws[i]; return torch.cat([F.linear(x[0], w[:kv]), F.linear(x[1], w[kv:2*kv]), F.linear(x[2], w[2*kv:])], -1)
def f32(x, i):
    w = ws[i]; return torch.cat([F.linear(x[0].float(), w[:kv].float()).to(bf), F.linear(x[1].float(), w[kv:2*kv].float()).to(bf), F.linear(x[2], w[2*kv:])], -1)
def f32c(x, i):
    w = ws[i]; f = wf[i]; return torch.cat([F.linear(x[0].float(), f[:kv]).to(bf), F.linear(x[1].float(), f[kv:]).to(bf), F.linear(x[2], w[2*kv:])], -1)
def f32b(x, i):
    w = ws[i]; f = wf[i]
    o = torch.bmm(x[:2].float(), f.view(2, kv, H).transpose(1, 2)).to(bf)
    return torch.cat([o[0], o[1], F.linear(x[2], w[2*kv:])], -1)
def f16c(x, i):
    w = ws[i]; f = wh[i]; return torch.cat([F.linear(x[0].half(), f[:kv]).to(bf), F.linear(x[1].half(), f[kv:]).to(bf), F.linear(x[2], w[2*kv:])], -1)
def bmm16(x, i):
    w = ws[i]
    o = torch.bmm(x[:2], w[:2*kv].view(2, kv, H).transpose(1, 2))
    return torch.cat([o[0], o[1], F.linear(x[2], w[2*kv:])], -1)
def dbl(x, i):
    w = ws[i]
    a = F.linear(x[0], w[:kv]); a2 = F.linear(x[0], w[:kv]); b = F.linear(x[1], w[kv:2*kv]); b2 = F.linear(x[1], w[kv:2*kv])
    ok = torch.equal(a, a2) and torch.equal(b, b2)
    return torch.cat([a, b, F.linear(x[2], w[2*kv:])], -1)
V = dict(base=base, f32=f32, f32c=f32c, f32b=f32b, f16c=f16c, bmm16=bmm16, dbl=dbl)
ref = base(xs[0], 0)
out = {}
for rnd in range(3):
    for name, fn in V.items():
        for _ in range(6): fn(xs[0], 0)
        torch.cuda.synchronize(); t = time.perf_counter(); n = 120
        for j in range(n): fn(xs[j % 3], j % NW)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t) / n * 1e3
        o = fn(xs[0], 0); d = (o.float() - ref.float())[:, : 2 * kv]
        out.setdefault(name, []).append(round(ms, 3))
        if rnd == 0:
            print(name, "bit_equal_kv", bool(torch.equal(o[:, :2*kv], ref[:, :2*kv])), "max_abs", float(d.abs().max()), "frac_diff", float((d != 0).float().mean()))
for k, v in out.items(): print(f"{k:6s} ms/call {v}")
json.dump({"shape": dict(T=T, H=H, kv=kv, nq=nq), "ms_per_call": out}, open(sys.argv[1], "w"), indent=1)
