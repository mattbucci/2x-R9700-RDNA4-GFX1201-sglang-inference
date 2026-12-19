#!/usr/bin/env python3
"""Issues 18, 24 and 36: what the fp8 K/V cache costs the Triton extend kernel on gfx1201, and two ways around it.

Triton 3.6 lowers the fp8 e4m3 -> bf16 cast on gfx1201 to integer bit work (no `v_cvt_*fp8` in the ISA), and the
kernel repeats that cast for every query tile and every query head of a group. With the bf16 QK upcast (the
served path when `SGLANG_EXTEND_FP8_QK` is off) the kernel at laguna's shape runs 3.6 times as long on an fp8 pool
as on a bf16 pool (job 6550 vs 6565). The probabilities are also cast to fp8 for the P.V dot on an fp8 cache.

Arms, each timed with everything it needs per call:
  base        the kernel as served for the shape (fp8 QK per the preset)
  exp2        base with the base-2 softmax hook
  bf16dot     the kernel's own `bf16_dot=True` (in-kernel upcast of K and V, P stays bf16)
  prek        K gathered and cast to a dense bf16 scratch once per call, V gathered (fp8); direct addressing
  prekv       K and V gathered and cast to dense bf16 scratch once per call; direct addressing
  prekv_exp2  prekv with the base-2 softmax hook
  fp8qk       the fp8 QK dot (patch 108) on a shape whose preset serves it off
  hwcvt       the kernel as served, with the gfx12 conversion instructions (v_cvt_f32_fp8 for K, v_cvt_pk_fp8_f32 for
              the probabilities) through inline asm in place of Triton's integer bit work (`SGLANG_EXTEND_HWCVT_DEV=1`)
  prek_hwcvt  prek with the hardware probability cast
  hwcvt_exp2 / prek_hwcvt_exp2  the patch 172 paths with the base-2 softmax hook (#24 on top of patch 172)
  conv_k / conv_kv  the gather + cast alone (no kernel), the overhead the pre arms pay
Before the arms, the two hardware casts are checked bit for bit against Triton's own casts: every fp8 code to bf16,
and every f32 bit pattern from 0 to 1.0 (the probabilities' range) to fp8. Each arm's output is compared with base, and on the smaller cases with an fp32 reference over the same operands
(the fp8 values upcast exactly), as relative L2 error.

The kernel module is the dev copy with environment hooks (/data/fleet-work/issue24/extend_attention_dev.py); the
live tree is not touched. Shapes are per rank at TP=2: name:q_heads:kv_heads:head_dim:fp8qk.

usage: extend_fp8_upcast_bench.py --module <dev copy> --out <json> [--shapes ...] [--cases ...] [--arms ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
import time

SHAPES = "north-mini:16:2:128:0,flint:16:2:128:1,nemotron-omni:16:1:128:1,qwen36-27b:12:2:256:1,qwen36-moe:8:1:256:1"
CASES = "512x65536,2048x65536,8192x65536,512x196608,2048x196608,8192x196608"
# arm: (prep, env hooks, bf16_dot, module override)
ARMS = {
    "base": (None, {}, False, None),
    "exp2": (None, {"SGLANG_EXTEND_EXP2_DEV": "1"}, False, None),
    "bf16dot": (None, {}, True, None),
    "prek": ("k", {}, False, None),
    "prekv": ("kv", {}, False, None),
    "prekv_exp2": ("kv", {"SGLANG_EXTEND_EXP2_DEV": "1"}, False, None),
    "fp8qk": (None, {}, False, 1),
    "hwcvt": (None, {"SGLANG_EXTEND_HWCVT_DEV": "1"}, False, None),
    "prek_hwcvt": ("k", {"SGLANG_EXTEND_HWCVT_DEV": "1"}, False, None),
    "hwcvt_exp2": (None, {"SGLANG_EXTEND_HWCVT_DEV": "1", "SGLANG_EXTEND_EXP2_DEV": "1"}, False, None),
    "prek_hwcvt_exp2": ("k", {"SGLANG_EXTEND_HWCVT_DEV": "1", "SGLANG_EXTEND_EXP2_DEV": "1"}, False, None),
    "conv_k": ("k", None, False, None),
    "conv_kv": ("kv", None, False, None),
}
HOOKS = ("SGLANG_EXTEND_EXP2_DEV", "SGLANG_EXTEND_STAGES_DEV", "SGLANG_EXTEND_HWCVT_DEV")
REF_MAX_PAIRS = 2048 * 70000
DEV = "cuda"


def load(path, fp8qk):
    os.environ["SGLANG_EXTEND_FP8_QK"] = "1" if fp8qk else "0"
    name = f"extend_attention_dev_qk{int(fp8qk)}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    assert mod._EXTEND_FP8_QK == bool(fp8qk), "fp8 QK switch not taken at import"
    return mod


def set_hooks(env):
    for k in HOOKS:
        os.environ.pop(k, None)
    os.environ.update(env or {})


def make_case(torch, hq, hkv, d, q_len, prefix, ncopies, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rn(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.float32, generator=g)

    q = rn(q_len, hq, d).to(torch.bfloat16)
    ke = rn(q_len, hkv, d).to(torch.bfloat16)
    ve = rn(q_len, hkv, d).to(torch.bfloat16)
    # the pool holds the prefix after a gap, so the gather is a real gather (slots prefix+q_len .. 2*prefix+q_len)
    pools = []
    for _ in range(ncopies):
        k = (rn(2 * prefix + q_len, hkv, d) * 0.5).to(torch.float8_e4m3fn)
        v = (rn(2 * prefix + q_len, hkv, d) * 0.5).to(torch.float8_e4m3fn)
        pools.append((k, v))
    idx = {
        "qo_indptr": torch.tensor([0, q_len], device=DEV, dtype=torch.int32),
        "kv_indptr": torch.tensor([0, prefix], device=DEV, dtype=torch.int32),
        "kv_indices": torch.arange(prefix + q_len, 2 * prefix + q_len, device=DEV, dtype=torch.int64),
        "dense": torch.arange(prefix, device=DEV, dtype=torch.int64),
    }
    return q, ke, ve, pools, idx


def prep(torch, pool, idx, mode):
    ii = idx["kv_indices"]
    k = pool[0].view(torch.uint8).index_select(0, ii).view(torch.float8_e4m3fn).to(torch.bfloat16)
    v = pool[1].view(torch.uint8).index_select(0, ii).view(torch.float8_e4m3fn)
    if mode == "kv":
        v = v.to(torch.bfloat16)
    return k, v


def run_arm(torch, mods, qk8, arm, q, ke, ve, out, pool, idx, q_len):
    mode, env, bf16_dot, mod_override = ARMS[arm]
    if env is None:  # conversion only
        prep(torch, pool, idx, mode)
        return
    set_hooks(env)
    mod = mods[mod_override if mod_override is not None else qk8]
    if mode is None:
        kb, vb, ii, ident = pool[0], pool[1], idx["kv_indices"], False
    else:
        kb, vb = prep(torch, pool, idx, mode)
        ii, ident = idx["dense"], True
    mod.extend_attention_fwd(
        q, ke, ve, out, kb, vb, idx["qo_indptr"], idx["kv_indptr"], ii,
        None, True, None, q_len, 1.0, 1.0, identity_kv_indices=ident, bf16_dot=bf16_dot,
    )


def reference(torch, q, ke, ve, pool, idx, hq, hkv, q_len):
    """fp32 attention over the same operands (fp8 values upcast exactly), causal over the chunk."""
    d = q.shape[-1]
    ii = idx["kv_indices"]
    kp = pool[0].view(torch.uint8).index_select(0, ii).view(torch.float8_e4m3fn).float()
    vp = pool[1].view(torch.uint8).index_select(0, ii).view(torch.float8_e4m3fn).float()
    prefix = kp.shape[0]
    out = torch.empty(q_len, hq, d, device=DEV, dtype=torch.float32)
    grp = hq // hkv
    rows = 512
    causal = torch.ones(q_len, q_len, device=DEV, dtype=torch.bool).tril()
    for h in range(hq):
        kh = torch.cat([kp[:, h // grp], ke[:, h // grp].float()], 0)
        vh = torch.cat([vp[:, h // grp], ve[:, h // grp].float()], 0)
        for r0 in range(0, q_len, rows):
            r1 = min(q_len, r0 + rows)
            s = (q[r0:r1, h].float() @ kh.T) / math.sqrt(d)
            s[:, prefix:].masked_fill_(~causal[r0:r1], float("-inf"))
            out[r0:r1, h] = torch.softmax(s, -1) @ vh
    return out


HW_UP = None
HW_DN = None


def conversion_check(torch, mod):
    """Bit-for-bit: the dev module's hardware casts against Triton's own casts (and torch's)."""
    import triton
    import triton.language as tl

    global HW_UP, HW_DN
    HW_UP, HW_DN = mod._fp8e4nv_to_bf16_hw, mod._f32_to_fp8e4nv_hw

    @triton.jit
    def up_k(X, Y, Z, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, HW_UP(x), mask=m)
        tl.store(Z + offs, x.to(tl.bfloat16), mask=m)

    @triton.jit
    def dn_k(X, Y, Z, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, HW_DN(x), mask=m)
        tl.store(Z + offs, x.to(tl.float8e4nv), mask=m)

    out = {}
    codes = torch.arange(256, device="cuda", dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn)
    hw = torch.empty(256, device="cuda", dtype=torch.bfloat16)
    sw = torch.empty_like(hw)
    up_k[(1,)](codes, hw, sw, 256, BLOCK=256)
    th = codes.to(torch.bfloat16)
    nan = torch.isnan(th)
    hb, sb, tb = (t.view(torch.int16) for t in (hw, sw, th))
    out["fp8_to_bf16"] = {"codes": 256, "nan_codes": int(nan.sum()),
                          "hw_vs_triton_mismatch": int(((hb != sb) & ~nan).sum()),
                          "hw_vs_torch_mismatch": int(((hb != tb) & ~nan).sum()),
                          "hw_nan_on_nan_codes": bool(torch.isnan(hw[nan]).all())}
    top = 0x3F800000  # 1.0f
    chunk = 1 << 26
    mism_t = mism_torch = 0
    first = []
    for a in range(0, top + 1, chunk):
        b = min(top + 1, a + chunk)
        x = torch.arange(a, b, device="cuda", dtype=torch.int32).view(torch.float32)
        y = torch.empty(b - a, device="cuda", dtype=torch.float8_e4m3fn)
        z = torch.empty_like(y)
        dn_k[(triton.cdiv(b - a, 1024),)](x, y, z, b - a, BLOCK=1024)
        yb, zb = y.view(torch.uint8), z.view(torch.uint8)
        tb = x.to(torch.float8_e4m3fn).view(torch.uint8)
        bad = yb != zb
        mism_t += int(bad.sum())
        mism_torch += int((yb != tb).sum())
        if bad.any() and len(first) < 8:
            for i in bad.nonzero()[:8 - len(first), 0].tolist():
                first.append([hex(a + i), int(yb[i]), int(zb[i])])
    out["f32_to_fp8_0_to_1"] = {"values": top + 1, "hw_vs_triton_mismatch": mism_t, "hw_vs_torch_mismatch": mism_torch,
                                "first_mismatches": first}
    return out


def compare(torch, got, ref):
    g = got.float().flatten()
    r = ref.float().flatten()
    return {"max_abs": (g - r).abs().max().item(), "mean_abs": (g - r).abs().mean().item(),
            "cosine": torch.nn.functional.cosine_similarity(g, r, dim=0).item(),
            "rel_l2": ((g - r).norm() / r.norm()).item(), "finite": bool(torch.isfinite(g).all().item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--mall-mb", type=int, default=256)
    a = ap.parse_args()
    import torch

    want = a.arms.split(",")
    assert want[0] == "base" and all(x in ARMS for x in want)
    mods = {0: load(a.module, 0), 1: load(a.module, 1)}
    try:
        conv = conversion_check(torch, mods[0])
    except Exception as exc:
        conv = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    print("conversion check:", json.dumps(conv), flush=True)
    receipt = {"conversion_check": conv, "what": "Triton extend kernel on an fp8 cache: in-kernel upcast vs pre-gathered bf16 scratch (issues 18, 24, 36)",
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "module": a.module,
               "arms": {k: [ARMS[k][0], ARMS[k][1], ARMS[k][2], ARMS[k][3]] for k in want}, "rows": []}
    for spec in a.shapes.split(","):
        name, hq, hkv, d, qk8 = spec.split(":")
        hq, hkv, d, qk8 = int(hq), int(hkv), int(d), int(qk8)
        arms = [x for x in want if not (x == "fp8qk" and qk8 == 1)]
        for cs in a.cases.split(","):
            q_len, prefix = (int(x) for x in cs.split("x"))
            per_copy = 2 * (2 * prefix + q_len) * hkv * d
            ncopies = max(1, min(6, math.ceil(a.mall_mb * 2**20 / per_copy)))
            row = {"shape": name, "q_heads": hq, "kv_heads": hkv, "head_dim": d, "fp8qk": qk8,
                   "q_len": q_len, "prefix": prefix, "copies": ncopies, "arms": {}}
            try:
                q, ke, ve, pools, idx = make_case(torch, hq, hkv, d, q_len, prefix, ncopies, seed=q_len + prefix)
                outs = {x: torch.empty(q_len, hq, d, device="cuda", dtype=torch.bfloat16) for x in arms}
                t0 = time.time()
                for x in arms:  # compile + warm, and the comparison outputs on copy 0
                    run_arm(torch, mods, qk8, x, q, ke, ve, outs[x], pools[0], idx, q_len)
                torch.cuda.synchronize()
                row["compile_s"] = round(time.time() - t0, 1)
                ref = reference(torch, q, ke, ve, pools[0], idx, hq, hkv, q_len) if q_len * prefix <= REF_MAX_PAIRS else None
                for x in arms:
                    if ARMS[x][1] is None:
                        row["arms"][x] = {}
                        continue
                    row["arms"][x] = {"vs_base": compare(torch, outs[x], outs["base"])}
                    if ref is not None:
                        row["arms"][x]["vs_fp32"] = compare(torch, outs[x], ref)
                del ref
                times = {x: [] for x in arms}
                ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(a.rounds):
                    for c in range(ncopies):
                        for x in (arms if (r + c) % 2 == 0 else list(reversed(arms))):
                            ev[0].record()
                            run_arm(torch, mods, qk8, x, q, ke, ve, outs[x], pools[c], idx, q_len)
                            ev[1].record()
                            ev[1].synchronize()
                            times[x].append(ev[0].elapsed_time(ev[1]))
                base_med = statistics.median(times["base"])
                for x in arms:
                    t = sorted(times[x])
                    med = statistics.median(t)
                    row["arms"][x].update({"median_ms": round(med, 4), "p10_ms": round(t[len(t) // 10], 4),
                                           "p90_ms": round(t[(9 * len(t)) // 10], 4), "n": len(t),
                                           "x_base": round(med / base_med, 4)})
                del q, ke, ve, pools, outs
                torch.cuda.empty_cache()
            except Exception as exc:  # one failing shape must not lose the rest of the receipt
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                torch.cuda.empty_cache()
            set_hooks({})
            receipt["rows"].append(row)
            parts = []
            for x, v in row["arms"].items():
                s = f"{x} {v.get('median_ms', '-')}ms x{v.get('x_base', '-')}"
                if "vs_base" in v:
                    s += f" cos {v['vs_base']['cosine']:.6f} max {v['vs_base']['max_abs']:.3g}"
                if "vs_fp32" in v:
                    s += f" rel32 {v['vs_fp32']['rel_l2']:.3g}"
                parts.append(s)
            print(f"{name} {q_len}x{prefix}: {row.get('error', ' | '.join(parts))}", flush=True)
            with open(a.out, "w") as f:
                json.dump(receipt, f, indent=1)
    print("EXTEND FP8 UPCAST BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
