# Mistral 5 vision tower on the CPU, no GPU: is the BF16 tower's distance from the FP32 tower a property of BF16
# arithmetic (then the CPU shows it too) or of the GPU's BF16 operators? Runs the checkpoint tower in FP32 and in
# BF16 on one probe image with a hook on every block, and prints per stage the cosine per token between the two
# and the size of the activations (a token whose norm is far above the others loses its small components in BF16).
# usage: vision_bf16_cpu_trace.py <tree>/python <checkpoint dir> <probe.png> [threads]
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
import numpy as np
from PIL import Image
from safetensors import safe_open
from transformers import PixtralVisionConfig
from sglang.srt.configs.mistral_large_5 import _vision_config_dict
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import mistral_large_5 as ml5
from sglang.srt.multimodal.modality import Modality

ckpt, probe = sys.argv[2], sys.argv[3]
params = json.load(open(os.path.join(ckpt, "params.json")))
config = PixtralVisionConfig(**_vision_config_dict(params["vision_encoder"]))
os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "0"
cpu = torch.device("cpu")

def build(dtype):
    torch.set_default_dtype(dtype)
    tower = ml5.MistralLarge5Vision(config, 3072).eval()
    torch.set_default_dtype(torch.float32)
    for m in tower.modules():  # a ROCm build resolves the norms to their Triton kernel: pin the PyTorch path
        if hasattr(m, "_forward_method") and hasattr(m, "forward_native"): m._forward_method = m.forward_native
    return tower

t32 = build(torch.float32); named = dict(t32.named_parameters()); loaded = 0
for f in sorted(x for x in os.listdir(ckpt) if x.endswith(".safetensors")):
    with safe_open(os.path.join(ckpt, f), framework="pt") as h:
        for key in h.keys():
            if key in named and key.startswith(ml5._VISION_PREFIXES):
                named[key].data.copy_(h.get_tensor(key).float()); loaded += 1
print(f"vision tensors loaded: {loaded} of {len(named)}; stored dtypes all BF16-exact: "
      f"{all(torch.equal(p.data, p.data.to(torch.bfloat16).float()) for p in named.values())}", flush=True)
t16 = build(torch.bfloat16); n16 = dict(t16.named_parameters())
for key, value in named.items(): n16[key].data = value.detach().to(torch.bfloat16)

def stages(tower):
    out = []
    for name, m in tower.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if type(m).__name__.endswith("Block") or leaf in ("patch_conv", "ln_pre", "patch_merger", "pre_mm_projector_norm", "vision_language_adapter"):
            out.append((name, m))
    return out
def traced(tower, x):
    got, hooks = {}, []
    for name, m in stages(tower):
        hooks.append(m.register_forward_hook(lambda mod, inp, out, name=name: got.__setitem__(name, (out[0] if isinstance(out, (tuple, list)) else out).detach().float().clone())))
    t = time.perf_counter()
    with torch.no_grad(): final = tower([MultimodalDataItem(modality=Modality.IMAGE, feature=x)], device=cpu).float()
    for h in hooks: h.remove()
    return got, final, time.perf_counter() - t

im = Image.open(probe).convert("RGB"); w, h = im.size
im = im.resize((max(14, w // 14 * 14), max(14, h // 14 * 14)), Image.BICUBIC)
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
x = ((torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255.0 - mean) / std).to(torch.bfloat16)
a, fa, ta = traced(t32, x.float()); print(f"FP32 tower: {fa.shape[0]} tokens in {ta:.0f} s", flush=True)
b, fb, tb = traced(t16, x); print(f"BF16 tower: {fb.shape[0]} tokens in {tb:.0f} s", flush=True)
def row(name, p, q):
    p2, q2 = p.reshape(-1, p.shape[-1]), q.reshape(-1, q.shape[-1])
    cos = torch.nn.functional.cosine_similarity(p2, q2, dim=-1); norms = p2.norm(dim=-1)
    return (f"{name:44s} cosine min {cos.min().item():.6f} mean {cos.mean().item():.6f} below 0.98: {int((cos < 0.98).sum()):4d} of {cos.numel()}; "
            f"FP32 token norm median {norms.median().item():.3g} max {norms.max().item():.3g}, max abs element {p2.abs().max().item():.3g}")
for name in a:
    if name in b and a[name].shape == b[name].shape: print(row(name, a[name], b[name]), flush=True)
print(row("tower output", fa, fb), flush=True)
