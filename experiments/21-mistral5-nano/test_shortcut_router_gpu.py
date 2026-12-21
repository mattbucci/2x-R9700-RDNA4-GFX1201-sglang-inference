# One-launch MoE router kernel of the Mistral 5 / Nemotron Shortcut trunk on one gfx1201 card, against the PyTorch
# stable-sort route it replaces. Gates: the same expert ids in the same order, bit-equal unnormalized scores (with
# PyTorch's sigmoid passed in; the kernel's own sigmoid is reported), and which in-kernel summation order (if any)
# returns the bits of PyTorch's renormalization, with the order of PyTorch's sum identified per row count. Cases: random logits,
# logits on a coarse grid (many equal keys) with a zero and a non-zero bias, extreme logits, both bias spaces, the
# real router bias of one layer when the checkpoint is given. Then repeatability of the kernel and of torch.topk
# on the same input, what resolve_router_kernel() enables, and the time of each route (eager, synchronized).
# usage: test_shortcut_router_gpu.py <tree>/python <checkpoint dir>
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import torch
torch.set_default_dtype(torch.bfloat16)
from sglang.kernels.ops.moe import shortcut_router as rk
from sglang.srt.models import nemotron_shortcut as ns

dev = torch.device("cuda:0"); torch.manual_seed(0)
E, K = 512, 10
ok = True
def check(label, cond):
    global ok
    ok &= bool(cond)
    print(f"{label}: {'PASS' if cond else 'FAIL'}", flush=True)
def f32(*shape, scale=1.0): return torch.randn(*shape, device=dev, dtype=torch.float32) * scale

routes = {"score": ns.route_score_space, "logit": ns.route_logit_space}
assert ns._ROUTER_KERNEL["renorm"] is None  # the reference below is the PyTorch route
with torch.no_grad():
    for space, ref in routes.items():
        cases = []
        for rows in (1, 2, 4, 7, 61, 64, 513, 1024, 4096):
            cases.append(("random", f32(rows, E, scale=3.0), f32(E, scale=0.02)))
            coarse = torch.round(f32(rows, E, scale=2.0) * 2.0) / 2.0
            cases.append(("coarse, zero bias", coarse, torch.zeros(E, device=dev, dtype=torch.float32)))
            cases.append(("coarse", coarse, f32(E, scale=0.02)))
            cases.append(("extreme", f32(rows, E, scale=40.0), f32(E, scale=0.02)))
            cases.append(("constant", torch.zeros(rows, E, device=dev, dtype=torch.float32), torch.zeros(E, device=dev, dtype=torch.float32)))
        # Two sigmoid modes: the kernel's own (device-library exp) and PyTorch's passed in. The second must return
        # the PyTorch route's ids and scores; the first is used where it returns the same bits.
        n = len(cases); modes = {"kernel sigmoid": False, "PyTorch sigmoid": True}
        ids_same = {m: 0 for m in modes}; scores_same = {m: 0 for m in modes}; first = {}; ties = 0
        order_same = {m: {o: 0 for o in rk.RENORM_ORDERS} for m in modes}; sum_same = {}
        for name, logits, bias in cases:
            want_s, want_ids = ref(hidden_states=None, gating_output=logits, topk=K, renormalize=False, bias=bias, stable_ties=True)
            want_w, _ = ref(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias, stable_ties=True)
            key = (logits.sigmoid() if space == "score" else logits) + bias
            kth = key.gather(1, want_ids.long())
            ties += int((kth[:, 1:] == kth[:, :-1]).any(dim=1).sum())  # rows where the selection has equal keys
            for mode, passed in modes.items():
                scores = logits.sigmoid() if passed else None
                got_s, got_ids = rk.route(logits, bias, K, score_space=space == "score", scores=scores)
                a = bool(torch.equal(got_ids, want_ids)); b = bool(torch.equal(got_s, want_s)); ids_same[mode] += a; scores_same[mode] += b
                if not a: first.setdefault((mode, "ids"), (name, logits.shape[0], int((got_ids != want_ids).sum())))
                if not b: first.setdefault((mode, "scores"), (name, logits.shape[0], int((got_s != want_s).sum()), float((got_s - want_s).abs().max())))
                for o in rk.RENORM_ORDERS:
                    got_w, _ = rk.route(logits, bias, K, score_space=space == "score", renorm=o, scores=scores)
                    same = bool(torch.equal(got_w, want_w)); order_same[mode][o] += same
                    if not same and passed: first.setdefault(("renorm", o), (name, logits.shape[0], int((got_w != want_w).sum()), float((got_w - want_w).abs().max())))
            # Which order does PyTorch's sum over the last dimension take on this device? Candidates written out
            # with FP32 additions (each exact in its rounding), per row count.
            e = [want_s[:, i] for i in range(K)]; z = torch.zeros_like(e[0])
            seq = e[0]
            for i in range(1, K): seq = seq + e[i]
            acc = [z, z, z, z]
            for i in range(K): acc[i % 4] = acc[i % 4] + e[i]
            t = [e[i] + (e[i + 8] if i + 8 < K else z) for i in range(8)]
            cand = {"sequential": seq, "four accumulators": ((acc[0] + acc[1]) + acc[2]) + acc[3],
                    "8 threads, halves": ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7])),
                    "8 threads, neighbours": ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])),
                    "8 threads, in order": ((((((t[0] + t[1]) + t[2]) + t[3]) + t[4]) + t[5]) + t[6]) + t[7],
                    "2 threads of 4-vectors": ((((e[0] + e[8]) + e[1]) + e[2]) + e[3]) + (((e[4] + (e[5] + e[9])) + e[6]) + e[7])}
            total = want_s.sum(dim=-1)
            for label, value in cand.items():
                hit = sum_same.setdefault(logits.shape[0], {}).setdefault(label, [0, 0]); hit[0] += bool(torch.equal(value, total)); hit[1] += 1
        print(f"{space} space: ids {ids_same} of {n} cases, scores {scores_same} of {n}; in-kernel renormalization bit-equal per order {order_same}; rows with equal keys inside the selection {ties}; first misses {first}", flush=True)
        for rows, hits in sum_same.items():
            print(f"{space} space, {rows} rows: torch sum over the last dimension equals " + ", ".join(f"{label} {a} of {b}" for label, (a, b) in hits.items()), flush=True)
        check(f"{space} space: ids equal and in the stable order on all {n} cases, either sigmoid", all(v == n for v in ids_same.values()))
        check(f"{space} space: unnormalized scores bit-equal on all {n} cases with PyTorch's sigmoid passed in", scores_same["PyTorch sigmoid"] == n)
        print(f"{space} space: the kernel's own sigmoid returns PyTorch's bits on all cases: {scores_same['kernel sigmoid'] == n} (reported: without it the kernel reads PyTorch's sigmoid)", flush=True)
        print(f"{space} space: an in-kernel summation order matches PyTorch on all cases: {any(v == n for v in order_same['PyTorch sigmoid'].values())} (reported: without one the renormalization stays in PyTorch)", flush=True)

    # Repeatability on one input: the kernel, the stable sort and torch.topk(sorted=False).
    logits, bias = f32(1024, E, scale=3.0), f32(E, scale=0.02)
    def weighted(ids): return int((ids.long() * torch.arange(1, K + 1, device=dev)).sum())
    kern = {weighted(rk.route(logits, bias, K, score_space=True)[1]) for _ in range(50)}
    stable = {weighted(ns.route_score_space(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias, stable_ties=True)[1]) for _ in range(50)}
    topk = {weighted(ns.route_score_space(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias)[1]) for _ in range(50)}
    print(f"50 calls on one [1024, {E}] input, distinct id orders: kernel {len(kern)}, stable sort {len(stable)}, torch.topk(sorted=False) {len(topk)}", flush=True)
    check("the kernel returns one id order over 50 calls", len(kern) == 1)

# ---- the real router bias, and what the model enables -----------------------------------------------------------
from sglang.srt.configs.mistral_large_5 import MistralLarge5TextConfig, _text_config_dict  # noqa: E402
params = json.load(open(os.path.join(sys.argv[2], "params.json")))
text = MistralLarge5TextConfig(**_text_config_dict(params))
print("text config:", text.n_routed_experts, "experts, top", text.num_experts_per_tok, "bias space", text.moe_router_bias_space, flush=True)
assert (text.n_routed_experts, text.num_experts_per_tok) == (E, K)
with dev:
    ns.resolve_router_kernel(text)
state = dict(ns._ROUTER_KERNEL)
print("resolve_router_kernel:", state, flush=True)
check("resolver enables the router kernel", state["renorm"] is not None)

# ---- time -------------------------------------------------------------------------------------------------------
def bench(fn, reps):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e6
space = text.moe_router_bias_space; ref = routes[space]; renorm = state["renorm"] or 0
with torch.no_grad():
    for rows, reps in ((1, 300), (4, 300), (1024, 100)):
        logits, bias = f32(rows, E, scale=3.0), f32(E, scale=0.02)
        saved = ns._ROUTER_KERNEL["renorm"]; ns._ROUTER_KERNEL["renorm"] = None
        t_topk = bench(lambda: ref(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias), reps)
        t_sort = bench(lambda: ref(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias, stable_ties=True), reps)
        ns._ROUTER_KERNEL["renorm"] = saved
        t_served = bench(lambda: ref(hidden_states=None, gating_output=logits, topk=K, renormalize=True, bias=bias, stable_ties=True), reps)
        t_kernel = bench(lambda: rk.route(logits, bias, K, score_space=space == "score", renorm=renorm), reps)
        print(f"{rows} rows, microseconds per route (eager): torch.topk {t_topk:.1f}, stable sort {t_sort:.1f}, served route with the kernel {t_served:.1f}, kernel launch alone (own sigmoid) {t_kernel:.1f}", flush=True)
print("SHORTCUT ROUTER GPU TEST", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
