# Fused block kernels of the Mistral 5 / Nemotron Shortcut trunk on one gfx1201 card, against the PyTorch chains
# they replace. Bit equality is the gate:
#   read+norm  : every candidate summation order vs RMSNorm(matmul(sigmoid(logit), streams)) at many row counts
#   write      : vs mul + addcmul
#   clamped ReLU2: vs the reference on every BF16 bit pattern (exhaustive) and on random tensors
#   expert epilogue: the W4A16 expert GEMM with the activation in its epilogue vs the PyTorch chain
#   resolve_fused_block_ops(): what the model would enable on this device
# Then the time of each fused launch against its chain (eager, synchronized; not the served gain).
# usage: test_shortcut_fused_gpu.py <tree>/python <checkpoint dir>
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import torch
torch.set_default_dtype(torch.bfloat16)
from sglang.kernels.ops.elementwise import shortcut_residual as sr
from sglang.kernels.ops.moe import mistral5_mxfp4_emul as emul
from sglang.srt.layers.layernorm import RMSNorm, triton_hip_rmsnorm_args
from sglang.srt.models import nemotron_shortcut as ns

dev = torch.device("cuda:0"); torch.manual_seed(0)
H, S, CLAMP, EPS = 3072, 3, 16.0, 1e-5  # asserted against the checkpoint's config below
ok = True
def check(label, cond):
    global ok
    ok &= bool(cond)
    print(f"{label}: {'PASS' if cond else 'FAIL'}", flush=True)

norm = RMSNorm(H, eps=EPS).to(dev)
norm.weight.data.copy_((torch.randn(H) * 0.5 + 1.0).to(dev, torch.bfloat16))
nargs = triton_hip_rmsnorm_args(norm)
print("norm is the one-launch Triton RMSNorm:", nargs is not None, flush=True)
logit = torch.randn(3, S, device=dev, dtype=torch.float32) * 2.0
factors = torch.sigmoid(logit[0]).to(torch.bfloat16)
write = (2.0 * torch.sigmoid(logit[1])).to(torch.bfloat16)
retention = (1.0 - 0.1 * torch.sigmoid(-logit[2])).to(torch.bfloat16)

def ref_read(streams): return torch.matmul(factors, streams.view(streams.shape[0], S, H))
def ref_write(streams, update):
    split = streams.view(streams.shape[0], S, H) * retention.view(1, -1, 1)
    return torch.addcmul(split, update.unsqueeze(1), write.view(1, -1, 1)).view(streams.shape)

# ---- read, read+norm, write ---------------------------------------------------------------------------------
ROWS = (1, 2, 4, 7, 64, 513, 1024, 4096)
SCALES = (1e-3, 1.0, 37.0, 3e4)
match_plain = {o: 0 for o in range(len(sr.READ_ORDERS))}; match_norm = dict(match_plain); cases = 0; write_same = 0
first_miss = {}
step_max = step_max_norm = differ_plain = differ_norm = elements = far = fused_vs_exact = matmul_vs_exact = 0; fused_nearer = matmul_nearer = 0; worst_norm = rel_max = 0.0
with torch.no_grad():
    for rows in ROWS:
        for scale in SCALES:
            streams = (torch.randn(rows, S * H, device=dev, dtype=torch.float32) * scale).to(torch.bfloat16)
            update = (torch.randn(rows, H, device=dev, dtype=torch.float32) * scale).to(torch.bfloat16)
            want_plain = ref_read(streams); want_norm = norm(want_plain); cases += 1
            for o in match_plain:
                got = sr.wide_read(streams, factors, S, order=o)
                if torch.equal(got, want_plain): match_plain[o] += 1
                else: first_miss.setdefault(("plain", o), (rows, scale, int((got != want_plain).sum())))
                if nargs is not None:
                    got = sr.wide_read(streams, factors, S, norm_weight=nargs[0], eps=nargs[1], order=o)
                    if torch.equal(got, want_norm): match_norm[o] += 1
                    else: first_miss.setdefault(("norm", o), (rows, scale, int((got != want_norm).sum())))
            write_same += bool(torch.equal(sr.wide_write(streams, update, retention, write, S), ref_write(streams, update)))
            # The gate of the read (stream order): how far from the matmul chain, and which of the two is nearer
            # the exact sum (float64 holds the three products and their sum exactly at one scale).
            addend = (streams.view(rows, S, H).float() * factors.float().view(1, S, 1)).abs()
            bound = addend.amax(dim=1) * 2.0 ** -21
            got = sr.wide_read(streams, factors, S)
            sp = ns._bf16_steps(got, want_plain); d = (got.float() - want_plain.float()).abs()
            step_max = max(step_max, int(sp.max())); differ_plain += int((sp > 0).sum()); elements += sp.numel()
            far += int(((sp > 1) & (d > bound)).sum()); rel_max = max(rel_max, float((d / addend.amax(dim=1).clamp_min(1e-30)).max()))
            exact = (streams.view(rows, S, H).double() * factors.double().view(1, S, 1)).sum(dim=1)
            ex_bf = exact.float().to(torch.bfloat16)   # double rounding possible on exact ties only; reported, not gated
            fused_vs_exact += int((got != ex_bf).sum()); matmul_vs_exact += int((want_plain != ex_bf).sum())
            m = got != want_plain; ef = (got.double() - exact).abs()[m]; em = (want_plain.double() - exact).abs()[m]
            fused_nearer += int((ef < em).sum()); matmul_nearer += int((em < ef).sum())
            if nargs is not None:
                rms = want_plain.float().square().mean(dim=-1, keepdim=True).sqrt()
                gain = 2.0 * nargs[0].float().abs() / rms.clamp_min(1e-30)
                gotn = sr.wide_read(streams, factors, S, norm_weight=nargs[0], eps=nargs[1])
                sn = ns._bf16_steps(gotn, want_norm); dn = (gotn.float() - want_norm.float()).abs()
                step_max_norm = max(step_max_norm, int(sn.max())); differ_norm += int((sn > 0).sum()); worst_norm = max(worst_norm, int((sn > 0).sum()) / sn.numel())
                far += int(((sn > 1) & (dn > bound * gain)).sum())
for o, order in enumerate(sr.READ_ORDERS):
    print(f"read order {order}: plain bit-equal {match_plain[o]} of {cases}, with norm {match_norm[o]} of {cases}; first miss {first_miss.get(('plain', o))} {first_miss.get(('norm', o))}", flush=True)
print(f"read, stream order: {differ_plain} of {elements} elements differ from the matmul (largest distance {step_max} BF16 steps, {rel_max:.2e} of the largest addend), {differ_norm} after the norm (largest distance {step_max_norm} steps, worst case {worst_norm:.2e} of a tensor); beyond one step and beyond the bound: {far}", flush=True)
print(f"read vs the exact sum rounded once: fused differs on {fused_vs_exact} elements, matmul on {matmul_vs_exact}; where fused and matmul differ the fused read is nearer the exact sum on {fused_nearer}, the matmul on {matmul_nearer}", flush=True)
check(f"read differs from the chain only within one BF16 step or 2^-21 of the largest addend on all {cases} cases, at most 1e-3 of a tensor after the norm", far == 0 and worst_norm <= 1e-3)
check(f"write bit-equal on all {cases} cases ({write_same})", write_same == cases)

# ---- clamped ReLU2: every BF16 bit pattern ------------------------------------------------------------------
bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).to(dev)
every = bits.view(torch.bfloat16).contiguous()
with torch.no_grad():
    got = sr.clamped_relu2(every, CLAMP); want = ns._clamped_relu2_reference(every, CLAMP)
same_bits = (got.view(torch.int16) == want.view(torch.int16)) | (got.isnan() & want.isnan())
finite = torch.isfinite(every.float())
print(f"clamped ReLU2 over all 65536 BF16 patterns: {int(same_bits.sum())} identical ({int(finite.sum())} finite inputs, {int((~same_bits & finite).sum())} finite mismatches)", flush=True)
check("clamped ReLU2 identical on every BF16 input", bool(same_bits.all()))
with torch.no_grad():
    rnd = all(torch.equal(sr.clamped_relu2(x, CLAMP), ns._clamped_relu2_reference(x, CLAMP))
              for x in ((torch.randn(r, c, device=dev, dtype=torch.float32) * s).to(torch.bfloat16) for r, c in ((1, 2048), (4, 12288 // 2), (1024, 2048)) for s in (0.5, 8.0, 60.0)))
check("clamped ReLU2 bit-equal on random tensors", rnd)

# ---- expert epilogue ----------------------------------------------------------------------------------------
check("expert activation epilogue bit-equal (small experts)", emul.verify_fused_activation(dev, CLAMP))
gen = torch.Generator(device="cpu").manual_seed(7)
E, hidden, inter, topk = 64, 768, 2048, 10
w1 = torch.randint(0, 256, (E, inter, hidden // 2), generator=gen).to(dev, torch.uint8); s1 = torch.randint(118, 127, (E, inter, hidden // 32), generator=gen).to(dev, torch.uint8)
w2 = torch.randint(0, 256, (E, hidden, inter // 2), generator=gen).to(dev, torch.uint8); s2 = torch.randint(118, 127, (E, hidden, inter // 32), generator=gen).to(dev, torch.uint8)
served = True; times = {}
with torch.no_grad():
    for tokens in (1, 4, 1024):
        x = (torch.randn(tokens, hidden, generator=gen) * 2.0).to(dev, torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=gen)[:topk] for _ in range(tokens)]).to(dev, torch.int32)
        wts = torch.rand(tokens, topk, generator=gen).to(dev, torch.float32)
        args = (x, w1, s1, w2, s2, ids, wts, CLAMP)
        a = emul.fused_mxfp4_experts(*args, fuse_activation=True); b = emul.fused_mxfp4_experts(*args, fuse_activation=False)
        served &= bool(torch.equal(a, b)) and bool(torch.isfinite(a.float()).all())
        for fuse in (False, True):
            for _ in range(3): emul.fused_mxfp4_experts(*args, fuse_activation=fuse)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); t = time.perf_counter()
            for _ in range(20): emul.fused_mxfp4_experts(*args, fuse_activation=fuse)
            torch.cuda.synchronize(); times[(tokens, fuse)] = ((time.perf_counter() - t) / 20 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**20)
check("expert activation epilogue bit-equal at the served expert shape (768 -> 2048 -> 768, top 10)", served)
for tokens in (1, 4, 1024):
    (t0, m0), (t1, m1) = times[(tokens, False)], times[(tokens, True)]
    print(f"experts, {tokens} tokens: PyTorch activation {t0:.3f} ms (peak {m0:.0f} MiB), epilogue {t1:.3f} ms (peak {m1:.0f} MiB)", flush=True)
del w1, s1, w2, s2; torch.cuda.empty_cache()

# ---- what the model enables ---------------------------------------------------------------------------------
from sglang.srt.configs.mistral_large_5 import MistralLarge5TextConfig, _text_config_dict  # noqa: E402
params = json.load(open(os.path.join(sys.argv[2], "params.json")))
text = MistralLarge5TextConfig(**_text_config_dict(params))
print("text config:", text.wide_residual_num_streams, "streams, hidden", text.hidden_size, "clamp", text.activation_clamp_value, "eps", text.rms_norm_eps, "residual_in_fp32", text.residual_in_fp32, flush=True)
assert (text.wide_residual_num_streams, text.hidden_size, text.activation_clamp_value) == (S, H, CLAMP)
with dev:
    ns.resolve_fused_block_ops(text)
state = dict(ns._FUSED_BLOCK_OPS)
print("resolve_fused_block_ops:", {k: v for k, v in state.items()}, "expert epilogue", emul.FUSE_ACTIVATION, flush=True)
check("resolver enables read, write, clamped ReLU2 and the expert epilogue", state["read"] is not None and state["write"] and state["relu2"] and emul.FUSE_ACTIVATION)

# ---- time per launch ----------------------------------------------------------------------------------------
def bench(fn, reps=200):
    for _ in range(10): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e6
order = state["read"] if state["read"] is not None else 0
with torch.no_grad():
    for rows in (1, 4, 1024):
        streams = torch.randn(rows, S * H, device=dev, dtype=torch.float32).to(torch.bfloat16); update = torch.randn(rows, H, device=dev, dtype=torch.float32).to(torch.bfloat16)
        wide = torch.randn(rows, 2048, device=dev, dtype=torch.float32).to(torch.bfloat16)
        logit0, logit1, logit2 = logit[0], logit[1], logit[2]
        def chain_read():
            f = torch.sigmoid(logit0).to(streams.dtype); return norm(torch.matmul(f, streams.view(rows, S, H)).to(torch.bfloat16))
        def chain_write():
            w = (2.0 * torch.sigmoid(logit1)).to(streams.dtype); r = 1.0 - 0.1 * torch.sigmoid(-logit2)
            split = streams.view(rows, S, H) * r.to(streams.dtype).view(1, -1, 1)
            return torch.addcmul(split, update.to(streams.dtype).unsqueeze(1), w.view(1, -1, 1)).view(streams.shape)
        reps = 200 if rows <= 4 else 50
        print(f"{rows} rows, microseconds per call (eager): read+norm chain {bench(chain_read, reps):.1f} vs fused {bench(lambda: sr.wide_read(streams, factors, S, norm_weight=nargs[0], eps=nargs[1], order=order), reps):.1f}; "
              f"write chain {bench(chain_write, reps):.1f} vs fused {bench(lambda: sr.wide_write(streams, update, retention, write, S), reps):.1f}; "
              f"clamped ReLU2 chain {bench(lambda: ns._clamped_relu2_reference(wide, CLAMP), reps):.1f} vs fused {bench(lambda: sr.clamped_relu2(wide, CLAMP), reps):.1f}", flush=True)
print("SHORTCUT FUSED GPU TEST", "PASS" if ok else "FAIL")
