# Triton top-k slot select against torch.topk on random and on adversarial (tied) scores; timings at served widths.
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
from sglang.kernels.ops.attention.dsa.mistral5_index_select import select_topk_slots
dev = "cuda:0"; torch.manual_seed(0)
K, PAGE = 2048, 64
ok = True

def run(name, scores, lens, batch=None):
    global ok
    rows, width = scores.shape
    batch = batch or rows
    pages = width // PAGE
    pt = torch.stack([torch.randperm(pages * batch, device=dev)[:pages] for _ in range(batch)]).to(torch.int32)
    req = (torch.arange(rows, device=dev) % batch).to(torch.int32)
    out = torch.full((rows, K), -7, dtype=torch.int32, device=dev)
    select_topk_slots(scores, lens, pt, req, K, out)
    good = True
    for r in range(rows):
        n = int(lens[r]); o = out[r]; sel = o[o >= 0]
        want = min(n, K)
        inv = torch.full((pages * batch,), -1, dtype=torch.long, device=dev)
        inv[pt[req[r]].long()] = torch.arange(pages, device=dev)
        pos = inv[(sel // PAGE).long()] * PAGE + sel % PAGE
        uniq = pos.unique().numel()
        c1 = sel.numel() == want and uniq == want and bool((pos < n).all()) and bool((pos >= 0).all())
        c2 = bool((o[want:] == -1).all()) and bool((o[:want] >= 0).all())
        c3 = True
        if n > K:
            sc = scores[r, :n]
            kth = torch.topk(sc, K).values[-1]
            mask = torch.zeros(n, dtype=torch.bool, device=dev); mask[pos] = True
            worst_in = sc[mask].min(); best_out = sc[~mask].max()
            # exact up to 24-bit key ties: nothing left out may beat a selected score by more than the tie width
            tol = max(abs(float(kth)), 1e-30) * 2.0 ** -14
            c3 = float(best_out) <= float(worst_in) + tol
            exact = set(torch.topk(sc, K).indices.tolist()) == set(pos.tolist())
        else:
            exact = set(range(n)) == set(pos.tolist())
        if not (c1 and c2 and c3):
            print(f"  {name} row {r}: n={n} selected={sel.numel()} unique={uniq} c1={c1} c2={c2} c3={c3}")
        good &= c1 and c2 and c3
        if r < 3:
            print(f"  {name} row {r}: n={n} selected={sel.numel()} exact_set_match={exact}")
    ok &= good
    print(f"{name}: {'ok' if good else 'FAIL'}")

W = 8192
run("random", torch.randn(5, W, device=dev), torch.tensor([8192, 5000, 2049, 2048, 37], device=dev, dtype=torch.int32))
run("mixed sign + zeros", torch.relu(torch.randn(3, W, device=dev)) * torch.randn(3, 1, device=dev), torch.tensor([8192, 6000, 3000], device=dev, dtype=torch.int32))
t = torch.randint(0, 40, (3, W), device=dev).float() * 0.25 - 3.0
run("heavy ties", t, torch.tensor([8192, 7000, 2100], device=dev, dtype=torch.int32))
run("all equal", torch.full((2, W), 1.5, device=dev), torch.tensor([8192, 4000], device=dev, dtype=torch.int32))
big = torch.randn(2, 262144, device=dev) * 1e-3
run("wide 262144", big, torch.tensor([262144, 200001], device=dev, dtype=torch.int32), batch=1)
run("shared table rows", torch.randn(6, W, device=dev), torch.tensor([8000, 8001, 8002, 8003, 8004, 8005], device=dev, dtype=torch.int32), batch=2)

def bench(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n * 1e3

for width in (32768, 131072, 262144):
    pages = width // PAGE
    pt = torch.randperm(pages, device=dev).view(1, pages).to(torch.int32)
    for rows in (1, max(8, min(256, (64 << 20) // (4 * width)))):
        sc = torch.randn(rows, width, device=dev)
        lens = torch.full((rows,), width - 5, device=dev, dtype=torch.int32)
        req = torch.zeros(rows, device=dev, dtype=torch.int32)
        out = torch.empty(rows, K, dtype=torch.int32, device=dev)
        t_sel = bench(lambda: select_topk_slots(sc, lens, pt, req, K, out), 10)
        t_topk = bench(lambda: torch.topk(sc, K, dim=-1), 5)
        short = torch.full((rows,), 3000, device=dev, dtype=torch.int32)
        t_short = bench(lambda: select_topk_slots(sc, short, pt, req, K, out), 10)
        print(f"width {width} rows {rows}: select {t_sel:.3f} ms (len 3000: {t_short:.3f} ms), torch.topk {t_topk:.3f} ms")
print("INDEX SELECT TEST", "PASS" if ok else "FAIL")
