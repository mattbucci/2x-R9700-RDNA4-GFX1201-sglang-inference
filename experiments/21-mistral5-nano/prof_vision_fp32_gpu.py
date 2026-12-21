# Why is the vision tower 20x slower in FP32 than in BF16 on gfx1201? One card, no server.
#  1. the tower's primitives at its shapes (5,040 patches, width 1024, 16 heads), BF16 against FP32;
#  2. the checkpoint tower in BF16 and with FP32 compute, time per module class (synchronized hooks).
# usage: prof_vision_fp32_gpu.py <tree>/python <checkpoint dir> <probe.png>
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import torch
import torch.nn.functional as F
torch.set_default_dtype(torch.bfloat16)
from transformers import PixtralVisionConfig
from sglang.srt.configs.mistral_large_5 import _vision_config_dict
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import mistral_large_5 as ml5
from sglang.srt.models import pixtral
from sglang.srt.multimodal.modality import Modality

dev = torch.device("cuda:0"); torch.manual_seed(0)
def bench(fn, reps=5):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e3
P, H, I, HEADS = 5040, 1024, 4096, 16
rows = []
for dt in (torch.bfloat16, torch.float32):
    x = torch.randn(1, P, H, device=dev, dtype=dt); a = torch.randn(1, P, I, device=dev, dtype=dt)
    w_hh = torch.randn(H, H, device=dev, dtype=dt) * 0.02; w_ih = torch.randn(I, H, device=dev, dtype=dt) * 0.02; w_hi = torch.randn(H, I, device=dev, dtype=dt) * 0.02
    q = torch.randn(1, HEADS, P, H // HEADS, device=dev, dtype=dt)
    r = {"dtype": str(dt).replace("torch.", "")}
    with torch.no_grad():
        r["linear 1024->1024 [1,P,H]"] = bench(lambda: F.linear(x, w_hh))
        r["linear 1024->4096 [1,P,H]"] = bench(lambda: F.linear(x, w_ih))
        r["linear 4096->1024 [1,P,I]"] = bench(lambda: F.linear(a, w_hi))
        r["linear 1024->1024 [P,H] (2-D)"] = bench(lambda: F.linear(x[0], w_hh))
        r["mm [P,H] x [H,H]"] = bench(lambda: torch.mm(x[0], w_hh.t()))
        r["sdpa in query chunks"] = bench(lambda: pixtral._attention_in_query_chunks(q, q, q, None), reps=3)
        r["matmul q k^T [16,1024,64]x[16,64,P]"] = bench(lambda: torch.matmul(q[:, :, :1024], q.transpose(-1, -2)), reps=3)
        s = torch.randn(1, HEADS, 1024, P, device=dev, dtype=dt)
        r["softmax [16,1024,P]"] = bench(lambda: torch.softmax(s, dim=-1), reps=3)
        r["matmul p v [16,1024,P]x[16,P,64]"] = bench(lambda: torch.matmul(s, q), reps=3)
        r["silu * mul [1,P,I]"] = bench(lambda: F.silu(a) * a)
        r["add [1,P,H]"] = bench(lambda: x + x)
        r["rms norm (PyTorch chain) [P,H]"] = bench(lambda: x[0] * torch.rsqrt(x[0].float().pow(2).mean(-1, keepdim=True) + 1e-5).to(dt))
        s = None
    rows.append(r); x = a = q = None; torch.cuda.empty_cache()
keys = [k for k in rows[0] if k != "dtype"]
print("primitive, ms per call: BF16 / FP32 / ratio", flush=True)
for k in keys: print(f"  {k}: {rows[0][k]:.3f} / {rows[1][k]:.3f} / {rows[1][k] / max(rows[0][k], 1e-9):.1f}x", flush=True)

# ---- the tower, per module class ---------------------------------------------------------------------------
import numpy as np
from PIL import Image
from safetensors import safe_open
ckpt = sys.argv[2]
config = PixtralVisionConfig(**_vision_config_dict(json.load(open(os.path.join(ckpt, "params.json")))["vision_encoder"]))
def build(fp32):
    os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "0"; os.environ["SGLANG_MISTRAL5_VISION_FP32"] = "1" if fp32 else "0"
    with dev: t = ml5.MistralLarge5Vision(config, 3072).eval()
    os.environ["SGLANG_MISTRAL5_VISION_FP32"] = "0"
    named = dict(t.named_parameters())
    for f in sorted(x for x in os.listdir(ckpt) if x.endswith(".safetensors")):
        with safe_open(os.path.join(ckpt, f), framework="pt") as h:
            for key in h.keys():
                if key in named and key.startswith(ml5._VISION_PREFIXES): named[key].data.copy_(h.get_tensor(key).to(dev, named[key].dtype))
    return t
im = Image.open(sys.argv[3]).convert("RGB"); w, h = im.size
im = im.resize((max(14, w // 14 * 14), max(14, h // 14 * 14)), Image.BICUBIC)
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
x = (((torch.from_numpy(np.asarray(im).copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0) - mean.float()) / std.float()).to(torch.bfloat16)
for fp32 in (False, True):
    tower = build(fp32); spent = {}; stack = []
    def pre(mod, inp): torch.cuda.synchronize(); stack.append(time.perf_counter())
    def post(mod, inp, out):
        torch.cuda.synchronize(); spent[type(mod).__name__] = spent.get(type(mod).__name__, 0.0) + time.perf_counter() - stack.pop()
    def call():
        with torch.no_grad(): return tower([MultimodalDataItem(modality=Modality.IMAGE, feature=x)], device=dev)
    call(); torch.cuda.synchronize(); t = time.perf_counter(); call(); torch.cuda.synchronize(); whole = time.perf_counter() - t
    hooks = []
    for m in tower.modules():
        if type(m).__name__ in ("Linear", "RMSNorm", "Attention", "FeedForward", "TransformerBlock", "Conv2dLayer", "PatchMerger", "VisionLanguageAdapter"):
            hooks.append(m.register_forward_pre_hook(pre)); hooks.append(m.register_forward_hook(post))
    cast = {"s": 0.0}
    if tower._units:
        orig = ml5._HostResidentUnit._on_device
        def timed(host, device, dtype=None):
            torch.cuda.synchronize(); t0 = time.perf_counter(); out = orig(host, device, dtype); torch.cuda.synchronize(); cast["s"] += time.perf_counter() - t0; return out
        ml5._HostResidentUnit._on_device = staticmethod(timed)
    call()
    if tower._units: ml5._HostResidentUnit._on_device = staticmethod(orig)
    for hk in hooks: hk.remove()
    print(f"tower, {'FP32 compute' if fp32 else 'BF16'}: {whole:.3f} s unhooked; inclusive seconds per class (hooked, synchronized): "
          + ", ".join(f"{k} {v:.3f}" for k, v in sorted(spent.items(), key=lambda kv: -kv[1])) + f"; weight casts {cast['s']:.3f}", flush=True)
    tower = None; torch.cuda.empty_cache()
print("VISION FP32 PROFILE DONE", flush=True)
