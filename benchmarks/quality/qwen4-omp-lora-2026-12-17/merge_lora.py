"""Merge a PEFT LoRA (attention q/k/v/o projections) into a checkpoint whose target weights are stored in bf16.

usage: merge_lora.py <base_dir> <adapter_dir> <out_dir> <report.json>
The output directory links every file of the base and rewrites only the shards that hold a target weight.
W' = W + (lora_alpha / r) * B @ A, computed in float32 and rounded to the stored dtype.
"""
import json, os, struct, sys
import torch
from safetensors.torch import load_file, save_file

torch.set_num_threads(4)
base, adir, out, report = sys.argv[1:5]
cfg = json.load(open(os.path.join(adir, "adapter_config.json")))
assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora") and not cfg.get("fan_in_fan_out")
assert not cfg.get("rank_pattern") and not cfg.get("alpha_pattern") and cfg.get("bias") == "none"
scale = cfg["lora_alpha"] / cfg["r"]
ad = load_file(os.path.join(adir, "adapter_model.safetensors"))
pairs = {}
for k in ad:
    assert k.startswith("base_model.model.") and (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")), k
    tgt = k[len("base_model.model."):].rsplit(".lora_", 1)[0] + ".weight"
    pairs.setdefault(tgt, {})["A" if ".lora_A." in k else "B"] = ad[k]
assert all(set(v) == {"A", "B"} for v in pairs.values())

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

os.makedirs(out, exist_ok=False)
rows, done = [], set()
for name in sorted(os.listdir(base)):
    src = os.path.join(base, name)
    if not name.endswith(".safetensors"):
        os.symlink(src, os.path.join(out, name)); continue
    h = header(src)
    hit = [k for k in h if k in pairs]
    if not hit:
        os.symlink(src, os.path.join(out, name)); continue
    t = load_file(src)
    for k in hit:
        W = t[k]; A = pairs[k]["A"].float(); B = pairs[k]["B"].float()
        assert W.dtype == torch.bfloat16 and W.shape == (B.shape[0], A.shape[1]) and A.shape[0] == B.shape[1] == cfg["r"], (k, W.dtype, W.shape, A.shape, B.shape)
        exact = W.float() + scale * (B @ A)
        new = exact.to(W.dtype)
        d = exact - W.float()
        rows.append(dict(key=k, shard=name, shape=list(W.shape), w_norm=W.float().norm().item(), delta_norm=d.norm().item(),
                         delta_over_w=(d.norm() / W.float().norm()).item(),
                         rounding_error_over_delta=((new.float() - exact).norm() / d.norm()).item(),
                         kept_delta_cosine=torch.nn.functional.cosine_similarity((new.float() - W.float()).flatten(), d.flatten(), dim=0).item(),
                         entries_changed=(new != W).float().mean().item(), finite=bool(torch.isfinite(new.float()).all())))
        t[k] = new; done.add(k)
    order = [k for k in h if k != "__metadata__"]
    save_file({k: t[k] for k in order}, os.path.join(out, name), metadata=h.get("__metadata__"))
    h2 = header(os.path.join(out, name))
    assert all(h2[k]["dtype"] == h[k]["dtype"] and h2[k]["shape"] == h[k]["shape"] for k in order)
    del t
assert done == set(pairs), sorted(set(pairs) - done)[:4]
json.dump(dict(base=os.path.basename(base), adapter=cfg.get("base_model_name_or_path"), r=cfg["r"], lora_alpha=cfg["lora_alpha"], scale=scale,
               merged=len(rows), rows=rows), open(report, "w"), indent=1)
import statistics as st
print("merged", len(rows), "weights; delta/W median", round(st.median(r["delta_over_w"] for r in rows), 4),
      "| rounding error / delta median", round(st.median(r["rounding_error_over_delta"] for r in rows), 4),
      "max", round(max(r["rounding_error_over_delta"] for r in rows), 4),
      "| kept-delta cosine min", round(min(r["kept_delta_cosine"] for r in rows), 4), "| all finite", all(r["finite"] for r in rows))
