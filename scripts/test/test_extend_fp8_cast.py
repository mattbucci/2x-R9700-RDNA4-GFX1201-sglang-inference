#!/usr/bin/env python3
"""GPU test: the gfx12 fp8 casts in the Triton extend kernel (SGLANG_EXTEND_HWCVT) and the dense bf16 K scratch
(SGLANG_EXTEND_BF16_GATHER=k) leave the output bit for bit as the kernel without them, on an fp8 cache.

Cases: head_dim 128 and 256, GQA groups of 8 and 6, a scattered prefix (the slots are not contiguous), two
sequences in one call, Flint's sinks with and without its 513-token window, and the fp8 QK dot on and off. The
switches are read at import, so the module is re-imported once per arm. The K+V scratch (BF16_GATHER=kv), and
any scratch under the fp8 QK dot, change the arithmetic on purpose: those arms must land at least as close to an
fp32 reference as the served kernel.

    HIP_VISIBLE_DEVICES=0 PYTHONPATH=/data/sgl-v100/python python scripts/test/test_extend_fp8_cast.py
"""
from __future__ import annotations

import importlib
import math
import os
import sys

import torch

MOD = "sglang.kernels.ops.attention.extend_attention"
ARMS = {
    "base": {"SGLANG_EXTEND_HWCVT": "0", "SGLANG_EXTEND_BF16_GATHER": "0"},
    "hwcvt": {"SGLANG_EXTEND_HWCVT": "1", "SGLANG_EXTEND_BF16_GATHER": "0"},
    "gatherk": {"SGLANG_EXTEND_HWCVT": "0", "SGLANG_EXTEND_BF16_GATHER": "k"},
    "gatherk_hwcvt": {"SGLANG_EXTEND_HWCVT": "1", "SGLANG_EXTEND_BF16_GATHER": "k"},
    "gatherkv": {"SGLANG_EXTEND_HWCVT": "0", "SGLANG_EXTEND_BF16_GATHER": "kv"},
}
# name, q heads, kv heads, head dim, sinks, window
CASES = [
    ("d128-g8", 16, 2, 128, False, -1),
    ("d256-g6", 12, 2, 256, False, -1),
    ("sinks", 16, 2, 128, True, -1),
    ("sinks-swa513", 16, 2, 128, True, 513),
]
SEQS = [(3000, 700), (5000, 300)]  # (prefix, new tokens) per sequence


def load(env, fp8qk):
    os.environ.update(env)
    os.environ["SGLANG_EXTEND_FP8_QK"] = "1" if fp8qk else "0"
    os.environ["SGLANG_EXTEND_BF16_GATHER_MIN"] = "1"
    if MOD in sys.modules:
        return importlib.reload(sys.modules[MOD])
    return importlib.import_module(MOD)


def make(hq, hkv, d, sinks, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    n_new = sum(n for _, n in SEQS)
    n_pre = sum(p for p, _ in SEQS)
    slots = 4 * n_pre
    pool_k = (rn(slots, hkv, d) * 0.6).to(torch.float8_e4m3fn)
    pool_v = (rn(slots, hkv, d) * 0.6).to(torch.float8_e4m3fn)
    kv_indices = torch.randperm(slots, device="cuda", generator=g)[:n_pre].to(torch.int64)
    q = rn(n_new, hq, d).to(torch.bfloat16)
    ke = rn(n_new, hkv, d).to(torch.bfloat16)
    ve = rn(n_new, hkv, d).to(torch.bfloat16)
    qo = torch.tensor([0] + [sum(n for _, n in SEQS[: i + 1]) for i in range(len(SEQS))], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0] + [sum(p for p, _ in SEQS[: i + 1]) for i in range(len(SEQS))], device="cuda", dtype=torch.int32)
    s = (rn(hq) * 0.5).float() if sinks else None
    return q, ke, ve, pool_k, pool_v, qo, kv, kv_indices, s


def run(mod, t, window):
    q, ke, ve, pk, pv, qo, kv, ii, s = t
    out = torch.empty_like(q)
    mod.extend_attention_fwd(q, ke, ve, out, pk, pv, qo, kv, ii, None, True, None, max(n for _, n in SEQS), 1.0, 1.0,
                             sliding_window_size=window, sinks=s)
    torch.cuda.synchronize()
    return out


def reference(t, window):
    q, ke, ve, pk, pv, qo, kv, ii, s = t
    d = q.shape[-1]
    g = q.shape[1] // ke.shape[1]
    outs = []
    for i, (p, n) in enumerate(SEQS):
        idx = ii[int(kv[i]):int(kv[i + 1])]
        k_all = torch.cat([pk[idx].float(), ke[int(qo[i]):int(qo[i + 1])].float()]).repeat_interleave(g, 1)
        v_all = torch.cat([pv[idx].float(), ve[int(qo[i]):int(qo[i + 1])].float()]).repeat_interleave(g, 1)
        qq = q[int(qo[i]):int(qo[i + 1])].float()
        logits = torch.einsum("nhd,thd->hnt", qq, k_all) / math.sqrt(d)
        qpos = (p + torch.arange(n, device="cuda"))[:, None]
        kpos = torch.arange(p + n, device="cuda")[None, :]
        ok = kpos <= qpos
        if window > 0:
            ok &= kpos >= qpos - window
        logits = logits.masked_fill(~ok[None], float("-inf"))
        if s is not None:
            logits = torch.cat([logits, s[:, None, None].expand(-1, n, 1)], 2)
        pr = torch.softmax(logits, 2)[:, :, : p + n]
        outs.append(torch.einsum("hnt,thd->nhd", pr, v_all))
    return torch.cat(outs)


def main():
    arch = torch.cuda.get_device_properties(0).gcnArchName
    assert arch.startswith("gfx120"), f"gfx12 test, got {arch}"
    failures = 0
    for fp8qk in (0, 1):
        results = {}
        for arm, env in ARMS.items():
            mod = load(env, fp8qk)
            assert mod._EXTEND_HWCVT == (env["SGLANG_EXTEND_HWCVT"] == "1"), "HWCVT switch not taken"
            assert mod._EXTEND_BF16_GATHER == env["SGLANG_EXTEND_BF16_GATHER"], "gather switch not taken"
            for ci, (name, hq, hkv, d, sinks, window) in enumerate(CASES):
                t = make(hq, hkv, d, sinks, seed=ci)
                results[(arm, name)] = (run(mod, t, window), reference(t, window) if arm == "base" else None)
        for name, *_ in CASES:
            base, ref = results[("base", name)]
            err_base = ((base.float() - ref).norm() / ref.norm()).item()
            for arm in ARMS:
                if arm == "base":
                    continue
                out = results[(arm, name)][0]
                if arm == "gatherkv" or (fp8qk and arm.startswith("gatherk")):
                    # a bf16 K turns the fp8 QK dot back into a bf16 one, and a bf16 V keeps the probabilities in
                    # bf16: closer to fp32, not identical
                    err = ((out.float() - ref).norm() / ref.norm()).item()
                    ok = bool(torch.isfinite(out).all()) and err <= err_base * 1.05
                    msg = f"rel err {err:.5f} vs served {err_base:.5f}"
                else:
                    ok = torch.equal(out.view(torch.int16), base.view(torch.int16))
                    msg = "bit-identical" if ok else f"max abs diff {(out.float() - base.float()).abs().max().item():.3g}"
                failures += not ok
                print(f"{'PASS' if ok else 'FAIL'} fp8qk={fp8qk} {name:<13} {arm:<14} {msg}", flush=True)
    print(f"{failures} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
