# Mistral 5 vision tower, CPU only: the tower with BF16 weights and SGLANG_MISTRAL5_VISION_FP32=1 (weights cast
# to FP32 per unit) must return the FP32 tower's features rounded to BF16, bit for bit; resident and streamed.
# usage: vision_fp32_compute_cpu_check.py <tree>/python <checkpoint dir> <probe.png> [threads]
import json, os, sys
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
config = PixtralVisionConfig(**_vision_config_dict(json.load(open(os.path.join(ckpt, "params.json")))["vision_encoder"]))
cpu = torch.device("cpu")
def build(dtype, fp32, stream):
    os.environ["SGLANG_MISTRAL5_VISION_FP32"] = "1" if fp32 else "0"; os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "1" if stream else "0"
    torch.set_default_dtype(dtype); tower = ml5.MistralLarge5Vision(config, 3072).eval(); torch.set_default_dtype(torch.float32)
    if not fp32:
        for m in tower.modules():
            if hasattr(m, "_forward_method") and hasattr(m, "forward_native"): m._forward_method = m.forward_native
    return tower
ref = build(torch.float32, False, False); named = dict(ref.named_parameters())
for f in sorted(x for x in os.listdir(ckpt) if x.endswith(".safetensors")):
    with safe_open(os.path.join(ckpt, f), framework="pt") as h:
        for key in h.keys():
            if key in named and key.startswith(ml5._VISION_PREFIXES): named[key].data.copy_(h.get_tensor(key).float())
im = Image.open(probe).convert("RGB"); w, h = im.size
im = im.resize((max(14, w // 14 * 14), max(14, h // 14 * 14)), Image.BICUBIC)
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
x = ((torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255.0 - mean) / std).to(torch.bfloat16)
def run(tower, x):
    with torch.no_grad(): return tower([MultimodalDataItem(modality=Modality.IMAGE, feature=x)], device=cpu)
want = run(ref, x.float()); ok = True
print(f"FP32 tower: {tuple(want.shape)} {want.dtype}", flush=True)
for stream in (False, True):
    t = build(torch.bfloat16, True, stream); n = dict(t.named_parameters())
    for key, value in named.items(): n[key].data = value.detach().to(torch.bfloat16)
    got = run(t, x)
    dtypes = sorted({str(p.dtype) for p in t.parameters()})
    same = got.dtype == torch.bfloat16 and torch.equal(got, want.to(torch.bfloat16))
    again = torch.equal(run(t, x), got)
    ok &= same and again and dtypes == ["torch.bfloat16"]
    cos = torch.nn.functional.cosine_similarity(got.float(), want, dim=-1)
    print(f"BF16 weights, FP32 compute, streamed {stream}: output {got.dtype}, equals the FP32 tower's output rounded to BF16 {same}, repeats {again}, "
          f"cosine min {cos.min().item():.6f}, weights after the call {dtypes}, units {len(t._units)}", flush=True)
plain = build(torch.bfloat16, False, False); n = dict(plain.named_parameters())
for key, value in named.items(): n[key].data = value.detach().to(torch.bfloat16)
cos = torch.nn.functional.cosine_similarity(run(plain, x).float(), want, dim=-1)
print(f"BF16 weights, BF16 compute (switch off): units {len(plain._units)}, cosine to the FP32 tower min {cos.min().item():.6f}, below 0.98: {int((cos < 0.98).sum())} of {cos.numel()}", flush=True)
print("VISION FP32 COMPUTE CPU CHECK", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
