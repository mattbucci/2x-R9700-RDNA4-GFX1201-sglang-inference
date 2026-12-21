# Triton index scorer against the PyTorch reference, in the pool's paged layout, at decode and prefill shapes;
# then timings of scoring and of torch.topk at the served widths.
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
from sglang.kernels.ops.attention.dsa.mistral5_index_score import index_scores
from sglang.kernels.ops.attention.dsa.sparse_mqa_hip import _paged_logits_torch
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.srt.mem_cache.sparse_mqa_kv_pool import _store_fp8_index_k
dev = "cuda:0"; torch.manual_seed(0)
PAGE, D, H, HP = 64, 128, 4, 32
ok = True

def make(num_tokens, batch, width):
    pages_total = (num_tokens * batch) // PAGE + 8
    buf = torch.zeros(pages_total, PAGE * (D + 4), dtype=torch.uint8, device=dev)
    perm = torch.randperm(pages_total, device=dev)[: batch * (width // PAGE)].view(batch, width // PAGE).to(torch.int32)
    for b in range(batch):
        k = torch.randn(num_tokens, D, device=dev, dtype=torch.bfloat16) * (0.3 + b)
        pos = torch.arange(num_tokens, device=dev)
        loc = perm[b].long()[pos // PAGE] * PAGE + pos % PAGE
        for a in range(0, num_tokens, 65536):
            _store_fp8_index_k(buf, loc[a:a + 65536], k[a:a + 65536])
    return buf, perm

def queries(rows):
    q = torch.randn(rows, H, D, device=dev, dtype=torch.bfloat16)
    q8, qs = act_quant(q.contiguous(), D, "ue8m0")
    w = torch.randn(rows, H, device=dev, dtype=torch.float32) * qs.view(rows, H)
    q8 = torch.nn.functional.pad(q8.view(torch.uint8), (0, 0, 0, HP - H)).view(torch.float8_e4m3fn)
    return q8.contiguous(), torch.nn.functional.pad(w, (0, HP - H)).contiguous()

def ref(q8, w, buf, pt, req, lens, width):
    sc = torch.empty(q8.shape[0], width, device=dev, dtype=torch.float32)
    _paged_logits_torch(q8.unsqueeze(1), buf.view(buf.shape[0], PAGE, 1, -1), w, sc, lens, pt[req.long()], width)
    return sc

def check(name, q8, w, buf, pt, req, lens, width, rpt):
    global ok
    sc = torch.full((q8.shape[0], width), float("nan"), device=dev, dtype=torch.float32)
    index_scores(q8, w, buf, pt, req, lens, sc, n_heads=H, rows_per_tile=rpt)
    r = ref(q8, w, buf, pt, req, lens, width)
    col = torch.arange(width, device=dev)[None, :]
    valid = col < lens[:, None]
    d = (sc - r).abs()[valid]
    scale = r[valid].abs().max().item()
    fin = bool(torch.isfinite(sc[valid]).all())
    tail = col >= lens[:, None]
    last_tile = col < ((lens[:, None] + 127) // 128) * 128
    neg = bool((sc[tail & last_tile] == float("-inf")).all())
    rel = d.max().item() / max(scale, 1e-9)
    # the selection is what matters: top-k sets agree
    k = min(2048, int(lens.min()))
    a = torch.topk(sc.masked_fill(~valid, float("-inf")), k, dim=-1).indices.sort(-1).values
    b = torch.topk(r.masked_fill(~valid, float("-inf")), k, dim=-1).indices.sort(-1).values
    # rows whose top-k sets differ (a near-tie at the threshold may flip under a different summation order)
    diff_rows = int((a != b).any(dim=-1).sum())
    print(f"{name}: finite={fin} tail_neg_inf={neg} max_abs={d.max().item():.4g} ref_max={scale:.4g} rel={rel:.3g} rows_with_topk_set_diff={diff_rows}/{a.shape[0]}")
    ok &= fin and neg and rel < 1e-5 and diff_rows <= max(1, a.shape[0] // 16)

# decode form: 3 requests, own page tables, different lengths
width = 8192
buf, pt = make(8192, 3, width)
q8, w = queries(3)
check("decode rows=3", q8, w, buf, pt, torch.arange(3, device=dev, dtype=torch.int32), torch.tensor([8192, 5000, 2100], device=dev, dtype=torch.int32), width, 1)
# verify form: 2 requests x 4 rows
q8, w = queries(8)
check("verify 2x4", q8, w, buf, pt, torch.arange(8, device=dev, dtype=torch.int32) // 4, torch.tensor([8000, 8001, 8002, 8003, 4000, 4001, 4002, 4003], device=dev, dtype=torch.int32), width, 1)
# prefill form: one request, 37 causal rows, 8 rows per tile
q8, w = queries(37)
check("prefill rows=37", q8, w, buf, pt, torch.ones(37, device=dev, dtype=torch.int32), torch.arange(5000, 5037, device=dev, dtype=torch.int32), width, 8)

def bench(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3

for width in (32768, 131072, 262144):
    buf, pt = make(width, 1, width)
    req1 = torch.zeros(1, device=dev, dtype=torch.int32)
    q8, w = queries(1)
    lens = torch.tensor([width - 100], device=dev, dtype=torch.int32)
    sc = torch.empty(1, width, device=dev, dtype=torch.float32)
    t_tri = bench(lambda: index_scores(q8, w, buf, pt, req1, lens, sc, n_heads=H))
    t_ref = bench(lambda: ref(q8, w, buf, pt, req1, lens, width), 5)
    t_topk = bench(lambda: torch.topk(sc, 2048, dim=-1))
    short = torch.tensor([3000], device=dev, dtype=torch.int32)
    t_short = bench(lambda: index_scores(q8, w, buf, pt, req1, short, sc, n_heads=H))
    rows = max(8, min(256, (64 << 20) // (4 * width)))
    q8p, wp = queries(rows)
    lensp = torch.arange(width - rows, width, device=dev, dtype=torch.int32)
    reqp = torch.zeros(rows, device=dev, dtype=torch.int32)
    scp = torch.empty(rows, width, device=dev, dtype=torch.float32)
    t_pre = bench(lambda: index_scores(q8p, wp, buf, pt, reqp, lensp, scp, n_heads=H, rows_per_tile=8), 5)
    t_pre16 = bench(lambda: index_scores(q8p, wp, buf, pt, reqp, lensp, scp, n_heads=H, rows_per_tile=16), 5)
    t_pre_ref = bench(lambda: ref(q8p, wp, buf, pt, reqp, lensp, width), 3)
    t_pre_topk = bench(lambda: torch.topk(scp, 2048, dim=-1), 3)
    print(f"width {width}: decode score triton {t_tri:.3f} ms (len 3000: {t_short:.3f}), torch {t_ref:.3f} ms, topk(1 row) {t_topk:.3f} ms | "
          f"prefill {rows} rows: triton rpt8 {t_pre:.2f} ms, rpt16 {t_pre16:.2f} ms, torch {t_pre_ref:.2f} ms, topk {t_pre_topk:.2f} ms")

print("INDEX SCORE TEST", "PASS" if ok else "FAIL")
