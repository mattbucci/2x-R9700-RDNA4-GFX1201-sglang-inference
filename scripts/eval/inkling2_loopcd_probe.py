#!/usr/bin/env python3
"""Server-level gate of Inkling 2 LoopCD (patch 149): what the guide serves, measured through /generate.

  collect  one server: fingerprints of fixed token-id prompts and of its own greedy generations
  identity A B         two servers must serve the same numbers (strength 0 against LoopCD off; the reference
                       visits against a one-pass model)
  formula OFF REF ON   the guided server against the stock server and the first-pass server, row by row
  selfcheck A          one server's decode and verify rows against its own prefill rows
  streams              one server: greedy continuations of document prefixes that end in a text row, each generated
                       position again as a prefill row; --replay FILE adds this server's prefill rows at the
                       positions another server generated
  decode ON OFF        the guided server's decode and verify rows between its own prefill rows and the stock
                       server's rows at the same positions (OFF collected with --replay ON)

streams --set think generates from the first messages at high effort instead: a thinking block, then guided rows.
With lazy mode (SGLANG_RDNA4_INKLING_LOOPCD_LAZY=1) those guided rows read reference caches that a catch-up
forward wrote when the block closed, so the decode mode on such streams is the gate of the catch-up.

A fingerprint is the top-K next-token logprobs after a prefix (max_new_tokens 1: the sampled row of a prefill).
The documents are conversations with thinking blocks, answers, tool calls and tool results; every prefix of each is
requested in ascending order, so each request extends a cached prefix by rows that mostly hold no control token,
then a spaced subset again after a flush (cold prefill). Whether a row is inside a thinking block is derived here
from the token ids, independently of the server.

The generations are greedy, one stream at a time, then all streams at once with logprobs (DSpark verifies at full
width), then all at once without (the no-draft tier). Each generated position is then requested as a prefix on the
same server: decode and verify rows against prefill rows.

The first-message streams are mostly thinking rows, which the guide leaves alone. The continuation streams start
inside answers, tool calls and tool results, so most of their rows are guided: a decode row D has a guided prefill
row G of its own server and a stock prefill row U of the other at the same token ids. "Guide fraction" is the
probability-weighted projection of D - U on G - U over the head tokens, pooled over the rows where G and U are
apart: 1 on a guided server, 0 on the stock one.

Prompt-token logprobs (input_token_logprobs) are computed from the final pass alone and are not guided; the probe
reads output logprobs only.
"""
import argparse, json, math, os, statistics, sys, threading, urllib.request

FIRST_CONTROL, THINKING, TOP, HEAD = 199_998, 200_008, 40, 1e-3
RUNS = ("single", "batch", "batch-plain")

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]


def call(i, name, **args):
    return [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}]


DOCS = {
    "pytest": (TOOLS, [
        {"role": "user", "content": "test_totals fails on main since yesterday. Can you find out why?"},
        {"role": "assistant", "reasoning_content": "I have not seen the test yet. Read the test file first, then the "
         "function it calls. The failure started yesterday, so a recent change to the rounding is a likely cause.",
         "content": "I will start with the test itself.", "tool_calls": call(1, "read_file", path="tests/test_totals.py")},
        {"role": "tool", "tool_call_id": "call_1", "content": "from shop.totals import order_total\n\n\ndef test_totals():\n"
         "    assert order_total([19.99, 5.01], tax=0.07) == 26.75\n"},
        {"role": "assistant", "reasoning_content": "19.99 + 5.01 is 25.00, and 25.00 * 1.07 is 26.75. So the expected "
         "value is right and the function must return something else. Look at how it rounds.",
         "content": "", "tool_calls": call(2, "bash", command="sed -n 1,40p shop/totals.py && git log -3 --oneline -- shop/totals.py")},
        {"role": "tool", "tool_call_id": "call_2", "content": "def order_total(prices, tax):\n    subtotal = sum(prices)\n"
         "    return int(subtotal * (1 + tax) * 100) / 100\n\n3f2a91c totals: drop round(), truncate instead\n"},
        {"role": "assistant", "reasoning_content": "The last commit replaced round() with int(), which truncates. "
         "25.0 * 1.07 is 26.749999999999996 in binary floating point, so truncation gives 26.74, not 26.75.",
         "content": "The test is correct. Commit 3f2a91c changed `order_total` to truncate instead of rounding: "
         "`25.0 * 1.07` evaluates to 26.749999999999996, and `int(... * 100) / 100` turns that into 26.74. Restoring "
         "`round(subtotal * (1 + tax), 2)`, or computing in `Decimal`, makes the test pass again."},
    ]),
    "btree": (None, [
        {"role": "user", "content": "When should I prefer a B-tree index over a hash index?"},
        {"role": "assistant", "reasoning_content": "The user asks for a comparison. Hash indexes give constant-time "
         "equality lookups but keep no order. B-trees keep keys sorted, so they serve ranges, prefixes and ORDER BY. "
         "Mention the cases where a hash index still wins, and keep it short.",
         "content": "Prefer a B-tree whenever the query needs order. It keeps keys sorted, so it answers range "
         "predicates such as `BETWEEN` and `<`, prefix matches, and `ORDER BY` without a sort step, and it can serve "
         "a multi-column index from its leading columns. A hash index only answers exact equality. It can be a "
         "little faster for that one case on very large tables, but it cannot help with ranges, and in most "
         "databases the difference is small enough that the B-tree is the safer default."},
        {"role": "user", "content": "And for a column of UUIDs that I only ever look up by exact value?"},
        {"role": "assistant", "reasoning_content": "Exact lookups only, random keys. That is the case where a hash "
         "index is reasonable. Random UUIDs also fragment a B-tree because inserts land on random pages.",
         "content": "That is the one case where a hash index is a fair choice: every lookup is an equality test, and "
         "random UUIDs spread inserts across the whole B-tree, which splits pages and hurts cache locality. Measure "
         "both, though. If you can switch to time-ordered UUIDs (version 7), the B-tree stops fragmenting and you "
         "keep the option of range scans by creation time."},
    ]),
    "train": (None, [
        {"role": "user", "content": "A train leaves at 9:40 and covers 150 km at 60 km/h, then waits 25 minutes, then "
         "covers 90 km at 45 km/h. When does it arrive?"},
        {"role": "assistant", "reasoning_content": "First leg: 150 / 60 = 2.5 hours, so 9:40 plus 2:30 is 12:10. "
         "Wait 25 minutes: 12:35. Second leg: 90 / 45 = 2 hours, so 14:35. Check: total 2.5 + 2 = 4.5 hours of travel "
         "plus 25 minutes is 4 hours 55 minutes, and 9:40 plus 4:55 is 14:35.",
         "content": "It arrives at 14:35. The first leg takes 2 h 30 min (150 km at 60 km/h), which brings it to "
         "12:10. After the 25 minute wait it leaves at 12:35, and the second leg takes 2 h (90 km at 45 km/h)."},
    ]),
    "merge": (None, [
        {"role": "user", "content": "Write a Python function that merges two sorted lists into one sorted list "
         "without using sort()."},
        {"role": "assistant", "reasoning_content": "Two pointers, append the smaller head each time, then extend "
         "with whatever is left. Keep it stable: take from the first list on ties. Add a short usage example.",
         "content": "```python\ndef merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n"
         "        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n"
         "            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n"
         "    return out\n```\n\nIt walks both lists once, so it runs in O(len(a) + len(b)) time, and taking from `a` "
         "on ties keeps equal elements in their original order. For example, `merge_sorted([1, 4, 9], [2, 4, 10])` "
         "returns `[1, 2, 4, 4, 9, 10]`."},
    ]),
    "disk": (TOOLS, [
        {"role": "user", "content": "The nightly backup failed. Check how much space is left on /data."},
        {"role": "assistant", "reasoning_content": "Use df on /data. If it is nearly full, look for the largest "
         "directories next.", "content": "", "tool_calls": call(1, "bash", command="df -h /data")},
        {"role": "tool", "tool_call_id": "call_1", "content": "Filesystem      Size  Used Avail Use% Mounted on\n"
         "/dev/nvme1n1p1  1.8T  1.8T  3.1G 100% /data\n"},
        {"role": "assistant", "reasoning_content": "Only 3.1G left out of 1.8T, so the backup ran out of space. "
         "Find what is using it before suggesting anything to delete.",
         "content": "/data is full: 3.1 GB free of 1.8 TB. I will look for the largest directories.",
         "tool_calls": call(2, "bash", command="du -xh --max-depth=1 /data | sort -h | tail -5")},
        {"role": "tool", "tool_call_id": "call_2", "content": "41G\t/data/models\n88G\t/data/logs\n310G\t/data/docker\n"
         "1.3T\t/data/backups\n1.8T\t/data\n"},
        {"role": "assistant", "reasoning_content": "Backups take 1.3T. The backup job probably never prunes old "
         "snapshots. Do not delete anything without asking; report and propose a retention policy.",
         "content": "The backups themselves fill the disk: `/data/backups` holds 1.3 TB of the 1.8 TB, followed by "
         "`/data/docker` at 310 GB and `/data/logs` at 88 GB. The job most likely never removes old snapshots. I "
         "have not deleted anything. If you tell me how many nightly snapshots to keep, I can prune the older ones "
         "and add the retention step to the job."},
    ]),
    "haiku": (None, [
        {"role": "user", "content": "Give me three different names for a small sailing boat, and say which one you "
         "like best."},
        {"role": "assistant", "reasoning_content": "Something light and nautical. A few options: Petrel, Windfall, "
         "Second Wind, Marigold, Kestrel. Pick three that differ in tone and choose one.",
         "content": "Three options: *Petrel*, after the small seabird that seems to walk on the water; *Second Wind*, "
         "which is a pun every sailor will forgive; and *Marigold*, a warm, old-fashioned name that suits a wooden "
         "hull. My favourite is *Petrel*: it is short, easy to hail over the radio, and it fits a boat that is small "
         "but meant for open water."},
    ]),
}


def post(base, path, body=None, timeout=300):
    req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip()[:1] in (b"{", b"[") else raw


# collect --request-strength: every request of the run asks for this LoopCD strength (custom_params)
REQUEST_STRENGTH = None


def generate(base, ids, new_tokens=1, logprobs=True):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": new_tokens, "temperature": 0}}
    if REQUEST_STRENGTH is not None:
        body["sampling_params"]["custom_params"] = {"loopcd_strength": REQUEST_STRENGTH}
    if logprobs:
        body |= {"return_logprob": True, "top_logprobs_num": TOP}
    r = post(base, "/generate", body)
    m = r["meta_info"]
    out = {"ids": r.get("output_ids") or [], "cached": m.get("cached_tokens"), "verifies": m.get("spec_verify_ct")}
    if logprobs:
        out["top"] = [[[t[1], t[0]] for t in row] for row in m["output_top_logprobs"]]
        out["ids"] = [t[1] for t in m["output_token_logprobs"]]
    return out


def thinking(ids):
    """Whether the token after ``ids`` lies in a thinking block: the last control token is <|content_thinking|>."""
    flag = False
    for t in ids:
        if t >= FIRST_CONTROL:
            flag = t == THINKING
    return flag


def collect(a):
    global REQUEST_STRENGTH
    REQUEST_STRENGTH = a.request_strength
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    base = f"http://127.0.0.1:{a.port}"
    encode = lambda messages, tools, **kw: tok(
        tok.apply_chat_template(messages, tools=tools, tokenize=False, **kw), add_special_tokens=False)["input_ids"]
    out = {"label": a.label, "top": TOP, "docs": {}, "points": [], "cold": [], "generations": []}
    docs = {name: DOCS[name] for name in (a.docs.split(",") if a.docs else DOCS)}
    post(base, "/flush_cache")
    for name, (tools, messages) in docs.items():
        ids = encode(messages, tools)
        start = len(encode(messages[:1], tools))
        out["docs"][name] = {"tokens": len(ids), "first_cut": start}
        for cut in range(start, len(ids)):
            r = generate(base, ids[:cut])
            out["points"].append({"doc": name, "cut": cut, "thinking": thinking(ids[:cut]), "input": ids[cut - 1],
                                  "next": ids[cut], "top": r["top"][0], "cached": r["cached"]})
        print(f"{name}: {len(ids) - start} prefixes", file=sys.stderr, flush=True)
    for name, (tools, messages) in docs.items():
        ids = encode(messages, tools)
        for cut in range(out["docs"][name]["first_cut"] + 5, len(ids), a.cold_every):
            post(base, "/flush_cache")
            r = generate(base, ids[:cut])
            out["cold"].append({"doc": name, "cut": cut, "thinking": thinking(ids[:cut]), "top": r["top"][0],
                                "cached": r["cached"]})
    post(base, "/flush_cache")
    prompts = [(f"{name}/{effort}", encode(messages[:1], tools, reasoning_effort=effort))
               for name, (tools, messages) in docs.items() for effort in ("high", "none")]

    def stream(run, name, ids, logprobs, sink):
        sink[name] = {"run": run, "prompt": name, "prompt_ids": ids, **generate(base, ids, a.new_tokens, logprobs)}

    for run, logprobs in (("single", True), ("batch", True), ("batch-plain", False)):
        sink = {}
        if run == "single":
            for name, ids in prompts:
                stream(run, name, ids, logprobs, sink)
        else:
            threads = [threading.Thread(target=stream, args=(run, name, ids, logprobs, sink)) for name, ids in prompts]
            [t.start() for t in threads]
            [t.join() for t in threads]
        out["generations"] += [sink[name] for name, _ in prompts]
        print(f"{run}: {len(sink)} streams", file=sys.stderr, flush=True)
    # every generated position again as the sampled row of a prefill
    for g in out["generations"]:
        ids, g["prefill"], g["thinking"] = g["prompt_ids"], [], []
        for j, token in enumerate(g["ids"]):
            r = generate(base, ids + g["ids"][:j])
            g["prefill"].append(r["top"][0])
            g["thinking"].append(thinking(ids + g["ids"][:j]))
    json.dump(out, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    n = sum(len(g["ids"]) for g in out["generations"])
    print(f"collected {a.label}: {len(out['points'])} prefixes, {len(out['cold'])} cold, {n} generated positions")


def load(path):
    """A receipt; a masked token's logprob (null or -Infinity on the wire) reads as -inf."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            if len(x) == 2 and isinstance(x[0], int) and (x[1] is None or isinstance(x[1], float)):
                return [x[0], -math.inf if x[1] is None else x[1]]
            return [clean(v) for v in x]
        return x
    return clean(json.load(open(path)))


def probs(top):
    return {t: math.exp(lp) for t, lp in top}


def tv(x, y):
    """Total variation distance of two top-K lists (mass outside a list counts as absent)."""
    a, b = probs(x), probs(y)
    return 0.5 * sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))


def delta(x, y):
    """Two top-K lists: total variation distance, the largest |logprob difference| over shared tokens that hold
    at least HEAD probability in one of them, and whether the lists are identical. The tail is left out of the
    logprob figure: a token at 1e-10 moves by nats between a decode row and a prefill row of one server."""
    a, b = dict(map(tuple, x)), dict(map(tuple, y))
    head = [abs(a[t] - b[t]) for t in set(a) & set(b) if max(a[t], b[t]) >= math.log(HEAD)]
    return tv(x, y), max(head, default=0.0), x == y


def summary(deltas):
    return {"rows": len(deltas), "identical": sum(same for _, _, same in deltas),
            "max_tv": round(max((d for d, _, _ in deltas), default=0.0), 5),
            "mean_tv": round(statistics.fmean(d for d, _, _ in deltas), 6) if deltas else None,
            "max_head_logprob": round(max((h for _, h, _ in deltas), default=0.0), 5)}


def first_difference(g, h):
    return next((j for j, (s, t) in enumerate(zip(g["ids"], h["ids"])) if s != t), None)


def identity(a):
    x, y = load(a.files[0]), load(a.files[1])
    out = {"a": x["label"], "b": y["label"]}
    for part in ("points", "cold"):
        assert [(p["doc"], p["cut"]) for p in x[part]] == [(p["doc"], p["cut"]) for p in y[part]]
        out[part] = summary([delta(p["top"], q["top"]) for p, q in zip(x[part], y[part])])
        out[part]["argmax_equal"] = sum(p["top"][0][0] == q["top"][0][0] for p, q in zip(x[part], y[part]))
        out[part]["cached_equal"] = sum(p["cached"] == q["cached"] for p, q in zip(x[part], y[part]))
    gens = []
    for g, h in zip(x["generations"], y["generations"]):
        assert (g["run"], g["prompt"]) == (h["run"], h["prompt"])
        gens.append({"run": g["run"], "prompt": g["prompt"], "tokens": len(g["ids"]),
                     "first_difference": first_difference(g, h)})
    out["generations"] = {run: {"streams": sum(g["run"] == run for g in gens),
                                "identical": sum(g["run"] == run and g["first_difference"] is None for g in gens)}
                          for run in RUNS}
    out["generation_differences"] = [g for g in gens if g["first_difference"] is not None]
    rows = out["points"]["rows"] + out["cold"]["rows"]
    exact = out["points"]["identical"] + out["cold"]["identical"]
    worst = max(out["points"]["max_head_logprob"], out["cold"]["max_head_logprob"])
    # the fixed-history parts decide: prefill rows after a flush and the one-at-a-time streams
    single = out["generations"]["single"]
    if exact == rows and single["identical"] == single["streams"]:
        out["verdict"] = "identical"
    else:
        out["verdict"] = "within %.3g" % a.tolerance if worst <= a.tolerance else "differs"
    return out


def residuals(off, ref, on, strength, fixed=False, alpha=0.0):
    """Row of a text position: the guided logprobs against (1 + w) off - w ref, over the ordinary tokens the three
    lists share (differences to the best of them, which cancels the normaliser); control tokens against off.
    ``fixed``: w is the strength itself. ``alpha``: the tokens the stock row holds under alpha times its best
    are masked, so they leave the comparison (formula counts the ones the guided row still lists)."""
    o, r, g = dict(map(tuple, off)), dict(map(tuple, ref)), dict(map(tuple, on))
    g = {t: lp for t, lp in g.items() if lp > -1e30}
    p1, p2 = (math.exp(lp) for _, lp in off[:2])
    w = strength if fixed else strength * (1.0 - (p1 - p2))
    floor = off[0][1] + math.log(alpha) if alpha > 0 else -math.inf
    ordinary = sorted((t for t in set(o) & set(r) & set(g) if t < FIRST_CONTROL and o[t] >= floor), key=lambda t: -g[t])
    if not any(t < FIRST_CONTROL and lp >= floor for t, lp in o.items()):
        # a row whose plausible tokens are all control tokens is served unguided
        return w, [], [], [abs(g[t] - o[t]) for t in set(o) & set(g)]
    control = [t for t in set(o) & set(g) if t >= FIRST_CONTROL]
    if not ordinary:  # the three lists share no ordinary token
        return w, [], [], [abs(g[t] - o[t]) for t in control]
    res = [abs((g[ordinary[0]] - g[t]) - ((1 + w) * (o[ordinary[0]] - o[t]) - w * (r[ordinary[0]] - r[t])))
           for t in ordinary[1:]]
    moved = [abs((g[ordinary[0]] - g[t]) - (o[ordinary[0]] - o[t])) for t in ordinary[1:]]
    kept = [abs(g[t] - o[t]) for t in control]
    return w, res, moved, kept


def formula(a):
    off, ref, on = (load(f) for f in a.files)
    out = {"off": off["label"], "reference": ref["label"], "on": on["label"], "strength": a.strength,
           "fixed": a.fixed, "alpha": a.alpha}
    for part in ("points", "cold"):
        rows = list(zip(off[part], ref[part], on[part]))
        assert all((p["doc"], p["cut"]) == (r["doc"], r["cut"]) == (q["doc"], q["cut"]) for p, r, q in rows)
        think = [delta(p["top"], q["top"]) for p, _, q in rows if p["thinking"]]
        text = [(p, r, q) for p, r, q in rows if not p["thinking"]]
        stat = {"thinking_rows": summary(think), "text_rows": len(text)}
        for name, strength in (("formula", a.strength), ("if_strength_0.4", 0.4), ("if_strength_0.6", 0.6), ("if_unguided", 0.0)):
            res, kept, weights, pairs, moved = [], [], [], 0, []
            for p, r, q in text:
                w, x, m, k = residuals(p["top"], r["top"], q["top"], strength, a.fixed, a.alpha)
                weights.append(w)
                res.append(max(x, default=0.0))
                moved.append(max(m, default=0.0))
                kept += k
                pairs += len(x)
            stat[name] = {"max_residual": round(max(res), 5), "mean_residual": round(statistics.fmean(res), 6)}
            if name == "formula":
                stat[name] |= {"token_pairs": pairs, "control_tokens": len(kept),
                               "control_max_abs": round(max(kept), 5) if kept else None,
                               "weight_mean": round(statistics.fmean(weights), 4), "weight_max": round(max(weights), 4),
                               "guide_moved_max": round(max(moved), 4), "guide_moved_mean": round(statistics.fmean(moved), 5),
                               "argmax_changed": sum(p["top"][0][0] != q["top"][0][0] for p, _, q in text),
                               "tv_mean": round(statistics.fmean(tv(p["top"], q["top"]) for p, _, q in text), 5)}
        if a.alpha > 0:
            # ordinary tokens the guided row lists with a finite logprob although the stock row rules them out
            leaked = rows_cut = 0
            for p, _, q in text:
                o = dict(map(tuple, p["top"]))
                floor = p["top"][0][1] + math.log(a.alpha)
                if not any(t < FIRST_CONTROL and lp >= floor for t, lp in o.items()):
                    continue
                listed_all_plausible = p["top"][-1][1] < floor
                finite = [t for t, lp in q["top"] if lp > -1e30 and t < FIRST_CONTROL]
                leaked += sum((t in o and o[t] < floor) or (t not in o and listed_all_plausible) for t in finite)
                rows_cut += len(finite) < len(q["top"])
            stat["cutoff"] = {"alpha": a.alpha, "implausible_tokens_listed": leaked, "rows_with_masked_tokens": rows_cut}
        out[part] = stat
    # Greedy streams. One at a time the request history is fixed: the guided server writes the stock server's
    # tokens up to its first text row that differs. Up to that row both servers hold the same prefix, so each
    # guided decode or verify row (D) has a guided prefill row (G) and a stock prefill row (U) to sit between.
    out["streams"] = {}
    for run in RUNS:
        pairs = [(g, h) for g, h in zip(off["generations"], on["generations"]) if h["run"] == run]
        assert all((g["run"], g["prompt"]) == (h["run"], h["prompt"]) for g, h in pairs)
        stat = {"streams": len(pairs), "identical": 0, "first_difference_at_text_row": 0,
                "first_difference_at_thinking_row": [], "thinking_rows_matched": 0, "text_rows_matched": 0,
                "guide_visible_rows": 0, "decode_row_closer_to_guided": 0, "decode_row_max_tv_to_guided": 0.0}
        for g, h in pairs:
            first = first_difference(g, h)
            if first is None:
                stat["identical"] += 1
            elif h["thinking"][first]:
                stat["first_difference_at_thinking_row"].append({"prompt": h["prompt"], "row": first})
            else:
                stat["first_difference_at_text_row"] += 1
            for j in range(len(h["ids"]) if first is None else first + 1):
                if h["thinking"][j]:
                    stat["thinking_rows_matched"] += j != first
                    continue
                stat["text_rows_matched"] += j != first
                if "top" not in h:
                    continue
                to_guided, to_stock = tv(h["top"][j], h["prefill"][j]), tv(h["top"][j], g["prefill"][j])
                stat["decode_row_max_tv_to_guided"] = round(max(stat["decode_row_max_tv_to_guided"], to_guided), 5)
                if tv(h["prefill"][j], g["prefill"][j]) > a.visible:
                    stat["guide_visible_rows"] += 1
                    stat["decode_row_closer_to_guided"] += to_guided < to_stock
        out["streams"][run] = stat
    f = [out[p]["formula"] for p in ("points", "cold")]
    t = [out[p]["thinking_rows"] for p in ("points", "cold")]
    s = out["streams"]
    ok = (max(x["max_residual"] for x in f) <= a.tolerance and max(x["control_max_abs"] or 0 for x in f) <= a.tolerance
          and all(out[p].get("cutoff", {}).get("implausible_tokens_listed", 0) == 0 for p in ("points", "cold"))
          and all(x["identical"] == x["rows"] for x in t) and not s["single"]["first_difference_at_thinking_row"])
    # the first-message streams hold a handful of guided rows: the decode mode decides about decode rows
    out["verdict"] = "ok" if ok else "fail"
    return out


def selfcheck(a):
    """Decode and verify rows of one server against its prefill rows. The figures have a floor on the stock
    server (another kernel path, another chunking), so read them beside the stock server's."""
    x = load(a.files[0])
    out = {"server": x["label"]}
    for run in RUNS:
        gens = [g for g in x["generations"] if g["run"] == run]
        stat = {"streams": len(gens), "positions": sum(len(g["ids"]) for g in gens),
                "verifies": sum(g.get("verifies") or 0 for g in gens)}
        for kind, flag in (("thinking", True), ("text", False)):
            rows = [(g, j) for g in gens for j in range(len(g["ids"])) if g["thinking"][j] == flag]
            # the generated token against the prefill row's best: 0 when the decode row picked the same token
            margin = []
            for g, j in rows:
                top = dict(map(tuple, g["prefill"][j]))
                margin.append(g["prefill"][j][0][1] - top.get(g["ids"][j], float("-inf")))
            stat[kind] = {"rows": len(rows), "same_token": sum(m == 0 for m in margin),
                          "max_margin": round(max(margin), 4) if margin else None}
            if gens and "top" in gens[0]:
                stat[kind] |= {"decode_vs_prefill": summary([delta(g["top"][j], g["prefill"][j]) for g, j in rows])}
        out[run] = stat
    return out


def text_cuts(ids, start, n):
    """Evenly spaced prefixes that end outside a thinking block, between two ordinary tokens."""
    cand = [cut for cut in range(start + 8, len(ids))
            if ids[cut] < FIRST_CONTROL and ids[cut - 1] < FIRST_CONTROL and not thinking(ids[:cut])]
    step = max(1, len(cand) // n)
    return cand[step // 2::step][:n]


def prefill_rows(base, gens):
    """Each generated position as the sampled row of a prefill, ascending behind one flush (a fixed request
    history, the same on every server that walks the same streams)."""
    post(base, "/flush_cache")
    return [[generate(base, g["prompt_ids"] + g["ids"][:j])["top"][0] for j in range(len(g["ids"]))] for g in gens]


def streams(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    base = f"http://127.0.0.1:{a.port}"
    encode = lambda messages, tools: tok(
        tok.apply_chat_template(messages, tools=tools, tokenize=False), add_special_tokens=False)["input_ids"]
    out = {"label": a.label, "top": TOP, "generations": []}
    prompts = []
    for name, (tools, messages) in DOCS.items():
        if a.set == "think":
            # the first message at high effort: a thinking block, then the answer or a tool call
            text = tok.apply_chat_template(messages[:1], tools=tools, tokenize=False, reasoning_effort="high")
            prompts.append((f"{name}/high", tok(text, add_special_tokens=False)["input_ids"]))
            continue
        ids = encode(messages, tools)
        prompts += [(f"{name}@{cut}", ids[:cut]) for cut in text_cuts(ids, len(encode(messages[:1], tools)), a.cuts)]
    runs = (("single", True), ("batch", True), ("batch-plain", False)) if a.set == "text" else (("single", True), ("batch", True))
    wave = len(prompts) if a.set == "text" else a.wave

    def stream(run, name, ids, logprobs, sink):
        sink[name] = {"run": run, "prompt": name, "prompt_ids": ids, **generate(base, ids, a.new_tokens, logprobs)}

    for run, logprobs in runs:
        post(base, "/flush_cache")
        sink = {}
        if run == "single":
            for name, ids in prompts:
                stream(run, name, ids, logprobs, sink)
        else:
            for at in range(0, len(prompts), wave):
                threads = [threading.Thread(target=stream, args=(run, name, ids, logprobs, sink))
                           for name, ids in prompts[at:at + wave]]
                [t.start() for t in threads]
                [t.join() for t in threads]
        out["generations"] += [sink[name] for name, _ in prompts]
        print(f"{run}: {len(sink)} streams", file=sys.stderr, flush=True)
    for g in out["generations"]:
        g["thinking"] = [thinking(g["prompt_ids"] + g["ids"][:j]) for j in range(len(g["ids"]))]
    if a.replay:
        other = load(a.replay)
        out["replay_of"] = other["label"]
        out["replay"] = prefill_rows(base, other["generations"])
        print(f"replayed {other['label']}", file=sys.stderr, flush=True)
    else:
        for g, rows in zip(out["generations"], prefill_rows(base, out["generations"])):
            g["prefill"] = rows
    json.dump(out, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    n = sum(len(g["ids"]) for g in out["generations"])
    text = sum(not f for g in out["generations"] for f in g["thinking"])
    print(f"collected {a.label}: {len(prompts)} prompts, {n} generated positions, {text} text rows"
          + (f", replay of {out['replay_of']}" if a.replay else ""))


def projection(d, g, u):
    """Numerator and denominator of the guide fraction of one row (see the module text)."""
    D, G, U = (dict(map(tuple, x)) for x in (d, g, u))
    num = den = 0.0
    for t in set(D) & set(G) & set(U):
        if max(G[t], U[t]) < math.log(HEAD):
            continue
        p = 0.5 * (math.exp(G[t]) + math.exp(U[t]))
        num += p * (G[t] - U[t]) * (D[t] - U[t])
        den += p * (G[t] - U[t]) ** 2
    return num, den


def decode(a):
    on, off = load(a.files[0]), load(a.files[1])
    assert off.get("replay_of") == on["label"], "the second file must hold a replay of the first"
    out = {"on": on["label"], "off": off["label"], "visible": a.visible, "runs": {}}
    stock = {(g["run"], g["prompt"]): g for g in off["generations"]}
    mean = lambda v: round(statistics.fmean(v), 5) if v else None
    ok = True
    for run in RUNS:
        if not any(h["run"] == run for h in on["generations"]):
            continue
        s = {"streams": 0, "thinking_rows": 0, "text_rows": 0, "best_token_changed": 0, "wrote_guided_best": 0,
             "wrote_stock_best": 0}
        c = {"rows_at_shared_positions": 0, "best_token_changed": 0, "wrote_guided_best": 0, "wrote_stock_best": 0}
        think_prefill, think_decode, text_decode, guide = [], [], [], []
        vis = {"rows": 0, "closer_to_guided": 0, "to_guided": [], "to_stock": [], "num": 0.0, "den": 0.0}
        cvis = {"rows": 0, "closer_to_stock": 0, "to_guided": [], "to_stock": [], "num": 0.0, "den": 0.0}
        for h, U in zip(on["generations"], off["replay"]):
            if h["run"] != run:
                continue
            assert len(U) == len(h["ids"])
            g = stock[(run, h["prompt"])]
            first = first_difference(g, h)
            shared = min(len(g["ids"]), len(h["ids"])) if first is None else first + 1  # rows behind equal token ids
            s["streams"] += 1
            for j, token in enumerate(h["ids"]):
                G, u = h["prefill"][j], U[j]
                if h["thinking"][j]:
                    s["thinking_rows"] += 1
                    think_prefill.append(delta(G, u))
                    if "top" in h:
                        think_decode.append(delta(h["top"][j], G))
                    continue
                s["text_rows"] += 1
                apart, changed = tv(G, u), G[0][0] != u[0][0]
                guide.append(apart)
                if changed:
                    s["best_token_changed"] += 1
                    s["wrote_guided_best"] += token == G[0][0]
                    s["wrote_stock_best"] += token == u[0][0]
                if "top" in h:
                    D = h["top"][j]
                    text_decode.append(delta(D, G))
                    if apart > a.visible:
                        dg, du = tv(D, G), tv(D, u)
                        num, den = projection(D, G, u)
                        vis["rows"] += 1
                        vis["closer_to_guided"] += dg < du
                        vis["to_guided"].append(dg)
                        vis["to_stock"].append(du)
                        vis["num"] += num
                        vis["den"] += den
                if j < shared:  # the stock server wrote a row at these token ids too
                    c["rows_at_shared_positions"] += 1
                    if changed:
                        c["best_token_changed"] += 1
                        c["wrote_guided_best"] += g["ids"][j] == G[0][0]
                        c["wrote_stock_best"] += g["ids"][j] == u[0][0]
                    if "top" in g and apart > a.visible:
                        D = g["top"][j]
                        dg, du = tv(D, G), tv(D, u)
                        num, den = projection(D, G, u)
                        cvis["rows"] += 1
                        cvis["closer_to_stock"] += du < dg
                        cvis["to_guided"].append(dg)
                        cvis["to_stock"].append(du)
                        cvis["num"] += num
                        cvis["den"] += den
        s["guide_tv_mean"] = mean(guide)
        s["thinking_prefill_rows_guided_vs_stock"] = summary(think_prefill)
        for stat, v in ((s, vis), (c, cvis)):
            if v["rows"]:
                stat["guide_visible_rows"] = {k: v[k] for k in v if k.startswith(("rows", "closer"))} | {
                    "mean_tv_to_guided": mean(v["to_guided"]), "mean_tv_to_stock": mean(v["to_stock"]),
                    "guide_fraction": round(v["num"] / v["den"], 4)}
        if think_decode:
            s["thinking_rows_decode_vs_prefill"] = summary(think_decode)
            s["text_rows_decode_vs_guided_prefill"] = summary(text_decode)
        s["stock_server_control"] = c
        out["runs"][run] = s
        ok &= s["thinking_prefill_rows_guided_vs_stock"]["max_tv"] <= 0.005
        if s["best_token_changed"] >= 10:
            ok &= s["wrote_guided_best"] >= 0.8 * s["best_token_changed"]
        if c["best_token_changed"] >= 10:
            ok &= c["wrote_stock_best"] >= 0.8 * c["best_token_changed"]
        if s.get("guide_visible_rows", {}).get("rows", 0) >= 10:
            ok &= 0.9 <= s["guide_visible_rows"]["guide_fraction"] <= 1.1
        if c.get("guide_visible_rows", {}).get("rows", 0) >= 10:
            ok &= abs(c["guide_visible_rows"]["guide_fraction"]) <= 0.1
    out["verdict"] = "ok" if ok else "fail"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--port", type=int, default=23334)
    c.add_argument("--model-dir", default="/data/models/Inkling-2-Mini", help="tokenizer and chat template")
    c.add_argument("--label", required=True)
    c.add_argument("--docs", default="", help="comma list of document names (default: all)")
    c.add_argument("--new-tokens", type=int, default=64)
    c.add_argument("--cold-every", type=int, default=16)
    c.add_argument("--request-strength", type=float, help="every request asks for this strength (custom_params)")
    c.add_argument("--out", required=True)
    c = sub.add_parser("streams")
    c.add_argument("--port", type=int, default=23334)
    c.add_argument("--model-dir", default="/data/models/Inkling-2-Mini", help="tokenizer and chat template")
    c.add_argument("--label", required=True)
    c.add_argument("--cuts", type=int, default=5, help="continuation prompts per document")
    c.add_argument("--new-tokens", type=int, default=48)
    c.add_argument("--replay", help="streams receipt of another server: prefill rows at its generated positions")
    c.add_argument("--set", choices=("text", "think"), default="text",
                   help="think: first messages at high effort, a thinking block and what follows it (lazy mode)")
    c.add_argument("--wave", type=int, default=3, help="think: concurrent streams of the batch run")
    c.add_argument("--out", required=True)
    for name, n in (("identity", 2), ("formula", 3), ("selfcheck", 1), ("decode", 2)):
        p = sub.add_parser(name)
        p.add_argument("files", nargs=n)
        p.add_argument("--tolerance", type=float, default=0.02, help="logprob tolerance of the comparison")
        p.add_argument("--visible", type=float, default=0.02,
                       help="a text row shows the guide when its guided and stock prefill rows are this far apart")
        p.add_argument("--strength", type=float, default=0.5)
        p.add_argument("--fixed", action="store_true", help="formula: the server ran SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0")
        p.add_argument("--alpha", type=float, default=0.0, help="formula: the server's plausibility cutoff")
        p.add_argument("--out")
    a = ap.parse_args()
    if a.mode in ("collect", "streams"):
        return {"collect": collect, "streams": streams}[a.mode](a)
    result = {"identity": identity, "formula": formula, "selfcheck": selfcheck, "decode": decode}[a.mode](a)
    print(json.dumps(result, indent=1))
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)
    if result.get("verdict") in ("differs", "fail"):
        sys.exit(1)


if __name__ == "__main__":
    main()
