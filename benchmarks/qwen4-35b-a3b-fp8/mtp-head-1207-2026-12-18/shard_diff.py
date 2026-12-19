#!/usr/bin/env python3
"""Tensor-by-tensor diff of two copies of the same safetensors shards.
usage: shard_diff.py <old dir> <new dir> <out.json> <shard name> [<shard name> ...]
Per tensor: identical bytes or not, and for changed ones the relative RMS of the difference
(block-FP8 weights dequantized with their 128x128 weight_scale_inv). Summary by group."""
import json, re, sys, collections
import torch
from safetensors import safe_open

torch.set_num_threads(2)
old_dir, new_dir, out_path, shards = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


def group(name):
    if name.startswith("mtp."):
        return "mtp"
    if ".mlp.experts." in name:
        return "routed experts"
    if ".self_attn." in name and re.search(r"\.(q|k|v|o)_proj\.", name):
        return "attention q/k/v/o"
    if name.startswith("model.visual."):
        return "vision"
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return "lm_head/embed"
    return "other language model"


def dequant(f, name):
    t = f.get_tensor(name)
    if t.dtype == torch.float8_e4m3fn and name.endswith(".weight"):
        s = f.get_tensor(name + "_scale_inv").float()
        w = t.float()
        r, c = w.shape
        s = s.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]
        return w * s
    return t.float()


rows = {}
for sh in shards:
    with safe_open(f"{old_dir}/{sh}", "pt") as fo, safe_open(f"{new_dir}/{sh}", "pt") as fn:
        ko, kn = set(fo.keys()), set(fn.keys())
        for k in sorted(ko ^ kn):
            rows[k] = dict(shard=sh, group=group(k), status="only old" if k in ko else "only new")
        for k in sorted(ko & kn):
            a, b = fo.get_tensor(k), fn.get_tensor(k)
            if a.dtype != b.dtype or a.shape != b.shape:
                rows[k] = dict(shard=sh, group=group(k), status="shape/dtype", old=[str(a.dtype), list(a.shape)], new=[str(b.dtype), list(b.shape)])
                continue
            same = torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a, b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b)
            row = dict(shard=sh, group=group(k), status="same" if same else "changed", dtype=str(a.dtype))
            if not same and not k.endswith("_scale_inv"):
                x, y = dequant(fo, k), dequant(fn, k)
                n = x.norm().item()
                row["rel_rms"] = (y - x).norm().item() / n if n else float("inf")
                row["cos"] = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
            rows[k] = row

summ = collections.defaultdict(lambda: collections.Counter())
rel = collections.defaultdict(list)
for k, r in rows.items():
    summ[r["group"]][r["status"]] += 1
    if "rel_rms" in r:
        rel[r["group"]].append(r["rel_rms"])
print(f"{'group':24s} {'tensors':>7s} {'same':>6s} {'changed':>7s} {'other':>5s}  rel RMS of changed weights: median / max")
out = {}
for g in sorted(summ):
    c = summ[g]; v = sorted(rel[g])
    med = v[len(v) // 2] if v else None
    other = sum(n for s, n in c.items() if s not in ("same", "changed"))
    print(f"{g:24s} {sum(c.values()):7d} {c['same']:6d} {c['changed']:7d} {other:5d}  "
          + (f"{med:.4f} / {v[-1]:.4f} over {len(v)}" if v else "-"))
    out[g] = dict(counts=dict(c), rel_rms_median=med, rel_rms_max=v[-1] if v else None, n_rel=len(v))
json.dump(dict(summary=out, tensors=rows), open(out_path, "w"), indent=1)
