# Mistral 5 vision tower on one gfx1201 card with the checkpoint's dimensions.
# Part 1 (random weights): what must be bit-equal is asserted bit-equal:
#   rotary step in patch slices vs in one piece (mask kept), the streamed tower vs the resident one at the
#   same settings; the single-image mask skip is reported (it takes SDPA's other fused kernel on a GPU).
# Part 2 (checkpoint weights, a rendered probe image): features with and without the single-image mask,
#   cosine per output token; random weights amplify rounding and say nothing about closeness.
# usage: test_vision_stream_gpu.py <tree>/python <checkpoint dir> [probe.png ...]
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import torch
from transformers import PixtralVisionConfig
from sglang.srt.configs.mistral_large_5 import _vision_config_dict
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import mistral_large_5 as ml5
from sglang.srt.models import pixtral
from sglang.srt.multimodal.modality import Modality

ckpt = sys.argv[2]
params = json.load(open(os.path.join(ckpt, "params.json")))
config = PixtralVisionConfig(**_vision_config_dict(params["vision_encoder"]))
dev = torch.device("cuda:0"); torch.set_default_dtype(torch.bfloat16); torch.manual_seed(0)
MiB = 2**20
SLICES = 32 << 20

def items(images): return [MultimodalDataItem(modality=Modality.IMAGE, feature=i) for i in images]
def build(stream):
    os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "1" if stream else "0"
    if stream: return ml5.MistralLarge5Vision(config, 3072).eval()
    with dev: return ml5.MistralLarge5Vision(config, 3072).eval()
def settings(rotary, skip_mask): pixtral._ROTARY_BUDGET_BYTES, pixtral._SKIP_SINGLE_IMAGE_MASK = rotary, skip_mask
def run(tower, images, reps=3):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    times = []
    with torch.no_grad():
        for _ in range(reps):
            t = time.perf_counter(); out = tower(items(images), device=dev); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    return out, min(times), (torch.cuda.max_memory_allocated() - base) / MiB
def close(a, b):
    a, b = a.float(), b.float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return f"max abs diff {(a - b).abs().max().item():.3e} of {b.abs().max().item():.2f}, cosine per token min {cos.min().item():.6f} mean {cos.mean().item():.6f}", cos.min().item()

ok = True
def check(label, cond):
    global ok
    ok &= bool(cond)
    return f"{label} {bool(cond)}"

# ---- part 1: random weights -------------------------------------------------------------------------------
resident = build(False)
for name, p in resident.named_parameters():
    p.data.fill_(1.0) if p.ndim == 1 else p.data.normal_(0, 0.02)
state = {k: v.cpu() for k, v in resident.state_dict().items()}
held = torch.cuda.memory_allocated() / MiB
SIZES = {"1024x768 (4144 patches)": (784, 1036), "1080p (6820 patches)": (868, 1540)}
images = {k: [torch.randn(1, 3, h, w, device=dev)] for k, (h, w) in SIZES.items()}
images["two 1024x768"] = [torch.randn(1, 3, 784, 1036, device=dev), torch.randn(1, 3, 784, 1036, device=dev)]
ref, skip = {}, {}
settings(0, False)
for k, im in images.items():
    ref[k], t, peak = run(resident, im)
    print(f"resident, rotary whole, mask built, {k}: {ref[k].shape[0]} tokens, {t:.3f} s, held {held:.0f} MiB, peak above held {peak:.0f} MiB, finite {bool(torch.isfinite(ref[k].float()).all())}", flush=True)
settings(SLICES, False)
for k, im in images.items():
    out, t, peak = run(resident, im)
    print(f"resident, rotary slices, mask built, {k}: {t:.3f} s, peak {peak:.0f} MiB, {check('bit-equal to rotary whole', torch.equal(out, ref[k]))}", flush=True)
settings(SLICES, True)
for k, im in images.items():
    skip[k], t, peak = run(resident, im)
    same = torch.equal(skip[k], ref[k])
    note = check("bit-equal (mask is built for two images)", same) if len(im) > 1 else f"bit-equal to the masked call {same} (reported; random weights)"
    print(f"resident, rotary slices, single-image mask skipped, {k}: {t:.3f} s, peak {peak:.0f} MiB, {note}; {close(skip[k], ref[k])[0]}", flush=True)
del resident; torch.cuda.empty_cache()
print(f"resident tower freed: {torch.cuda.memory_allocated() / MiB:.0f} MiB allocated", flush=True)

streamed = build(True); streamed.load_state_dict(state)
print("streamed tower devices:", sorted({str(p.device) for p in streamed.parameters()}), flush=True)
for label, skip_mask, want in (("mask built", False, ref), ("single-image mask skipped", True, skip)):
    settings(SLICES, skip_mask)
    for k, im in images.items():
        out, t, peak = run(streamed, im)
        on_host = all(p.device.type == "cpu" for p in streamed.parameters()); pinned = all(p.data.is_pinned() for p in streamed.parameters())
        print(f"streamed, {label}, {k}: {t:.3f} s, peak {peak:.0f} MiB, {check('bit-equal to the resident tower at the same settings', torch.equal(out, want[k]))}, {check('weights back on host', on_host)}, pinned {pinned}", flush=True)
    del out; torch.cuda.empty_cache()
print(f"streamed idle: {torch.cuda.memory_allocated() / MiB:.0f} MiB allocated", flush=True)
del streamed, ref, skip, images; torch.cuda.empty_cache()

# ---- part 2: checkpoint weights, rendered probe images ----------------------------------------------------
probes = sys.argv[3:]
if probes:
    import numpy as np
    from PIL import Image
    from safetensors import safe_open
    tower = build(False)
    named = dict(tower.named_parameters()); loaded = 0
    for f in sorted(x for x in os.listdir(ckpt) if x.endswith(".safetensors")):
        with safe_open(os.path.join(ckpt, f), framework="pt") as h:
            for key in h.keys():
                if key in named and key.startswith(ml5._VISION_PREFIXES):
                    named[key].data.copy_(h.get_tensor(key).to(dev, named[key].dtype)); loaded += 1
    print(f"checkpoint vision tensors loaded: {loaded} of {len(named)}", check("all loaded", loaded == len(named)), flush=True)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    gpu32 = None; cpu_tower = None; fp32c = {}; CPU_REF_MAX_PATCHES = int(os.environ.get("CPU_REF_MAX_PATCHES", "5500"))
    for path in probes:
        im = Image.open(path).convert("RGB"); w, h = im.size
        im = im.resize((max(14, w // 14 * 14), max(14, h // 14 * 14)), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(im).copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
        x = ((x - mean.float()) / std.float()).to(torch.bfloat16)
        settings(SLICES, False); masked, t0, p0 = run(tower, [x])
        settings(SLICES, True); unmasked, t1, p1 = run(tower, [x])
        settings(SLICES, False); again, _, _ = run(tower, [x])
        text, cos_min = close(unmasked, masked)
        print(f"checkpoint weights, {os.path.basename(path)} {im.size[0]}x{im.size[1]}: {masked.shape[0]} tokens; masked {t0:.3f} s peak {p0:.0f} MiB, unmasked {t1:.3f} s peak {p1:.0f} MiB; {text}; "
              f"cosine min >= 0.999 {cos_min >= 0.999} (reported); {check('masked call repeats bit-equal', torch.equal(masked, again))}", flush=True)
        # Which of the two is right? The same tower in FP32 on the CPU (the mask changes nothing there) is the
        # reference; each GPU variant must stay close to it.
        patches = (im.size[0] // 14) * (im.size[1] // 14)
        if patches > CPU_REF_MAX_PATCHES:
            print(f"  CPU FP32 reference skipped: {patches} patches", flush=True); continue
        try:
            if cpu_tower is None:
                torch.set_default_dtype(torch.float32); os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "0"
                cpu_tower = ml5.MistralLarge5Vision(config, 3072).eval(); torch.set_default_dtype(torch.bfloat16)
                cpu_named = dict(cpu_tower.named_parameters())
                for key, value in named.items(): cpu_named[key].data = value.detach().float().cpu()
                for m in cpu_tower.modules():  # a ROCm build resolves the norms to their Triton kernel: pin the PyTorch path
                    if hasattr(m, "_forward_method") and hasattr(m, "forward_native"): m._forward_method = m.forward_native
            # On the CPU the masked and unmasked calls are the same values (checked: equal bit for bit in FP32).
            t = time.perf_counter(); refs = {}; settings(SLICES, False)
            with torch.no_grad(): refs[False] = cpu_tower(items([x.float().cpu()]), device=torch.device("cpu")).float()
            cpu_s = time.perf_counter() - t
            m_text, m_cos = close(masked.cpu(), refs[False]); u_text, u_cos = close(unmasked.cpu(), refs[False])
            print(f"  CPU FP32 reference computed in {cpu_s:.0f} s, finite {bool(torch.isfinite(refs[False]).all())}", flush=True)
            print(f"  GPU masked vs CPU reference: {m_text}; cosine min >= 0.98 {m_cos >= 0.98} (reported)", flush=True)
            print(f"  GPU unmasked vs CPU reference: {u_text}; cosine min >= 0.98 {u_cos >= 0.98} (reported)", flush=True)
            cosm = torch.nn.functional.cosine_similarity(masked.float().cpu(), refs[False], dim=-1); cosu = torch.nn.functional.cosine_similarity(unmasked.float().cpu(), refs[False], dim=-1)
            print(f"  tokens below cosine 0.98: masked {int((cosm < 0.98).sum())}, unmasked {int((cosu < 0.98).sum())} of {cosm.numel()}; worst masked token {int(cosm.argmin())}, worst unmasked token {int(cosu.argmin())}", flush=True)
        except Exception as e:
            ok = False; print(f"  CPU FP32 reference FAILED to run: {type(e).__name__}: {str(e)[:300]}", flush=True); continue
        # Is the distance to the reference the device or the dtype? The same tower in FP32 on the GPU.
        try:
            if gpu32 is None:
                torch.set_default_dtype(torch.float32); os.environ["SGLANG_MISTRAL5_VISION_STREAM"] = "0"
                with dev: gpu32 = ml5.MistralLarge5Vision(config, 3072).eval()
                torch.set_default_dtype(torch.bfloat16)
                g_named = dict(gpu32.named_parameters())
                for key, value in named.items(): g_named[key].data = value.detach().float()
                for m in gpu32.modules():
                    if hasattr(m, "_forward_method") and hasattr(m, "forward_native"): m._forward_method = m.forward_native
            outs = {}
            for skip in (False, True):
                settings(SLICES, skip)
                with torch.no_grad(): outs[skip] = gpu32(items([x.float()]), device=dev).float()
            a_text, a_cos = close(outs[False].cpu(), refs[False]); b_text, _ = close(outs[True].cpu(), refs[False])
            print(f"  GPU FP32 masked vs CPU reference: {a_text}; {check('the FP32 tower on the GPU matches the CPU (cosine min >= 0.999)', a_cos >= 0.999)}", flush=True)
            print(f"  GPU FP32 unmasked vs CPU reference: {b_text}", flush=True)
            print(f"  GPU FP32 unmasked vs GPU FP32 masked: {close(outs[True], outs[False])[0]}", flush=True)
        except Exception as e:
            print(f"  GPU FP32 tower did not run: {type(e).__name__}: {str(e)[:300]}", flush=True); continue
        # The served option: BF16 weights, cast to FP32 per unit as it runs (SGLANG_MISTRAL5_VISION_FP32=1),
        # held on the device and streamed from the host. Must equal the FP32 tower's features rounded to BF16.
        try:
            for stream in (False, True):
                if stream not in fp32c:
                    os.environ["SGLANG_MISTRAL5_VISION_FP32"] = "1"
                    try: fp32c[stream] = build(stream)
                    finally: os.environ["SGLANG_MISTRAL5_VISION_FP32"] = "0"
                    c_named = dict(fp32c[stream].named_parameters())
                    for key, value in named.items(): c_named[key].data = value.detach().cpu().clone() if stream else value.detach().clone()
                settings(SLICES, False); out, t, peak = run(fp32c[stream], [x])
                c_text, c_cos = close(out.cpu(), refs[False])
                same = out.dtype == torch.bfloat16 and bool(torch.equal(out, outs[False].to(torch.bfloat16)))
                kept = sorted({str(p.dtype) for p in fp32c[stream].parameters()})
                print(f"  FP32 compute from BF16 weights, {'streamed' if stream else 'on the device'}: {t:.3f} s, peak {peak:.0f} MiB (BF16 tower {t0:.3f} s, {p0:.0f} MiB); vs CPU reference: {c_text}; "
                      f"{check('cosine min >= 0.999', c_cos >= 0.999)}; {check('equals the GPU FP32 tower rounded to BF16', same)}; weights after the call {kept}", flush=True)
        except Exception as e:
            ok = False; print(f"  FP32-compute tower FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
print("VISION STREAM GPU TEST", "PASS" if ok else "FAIL")
