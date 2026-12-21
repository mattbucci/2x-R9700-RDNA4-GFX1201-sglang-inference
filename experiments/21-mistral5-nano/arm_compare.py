#!/usr/bin/env python3
"""Compare the logprob and text probes of serving arms that should give the same output.
usage: arm_compare.py <dir> <reference tag> <tag> [<tag> ...]
Reads <tag>-short.json, <tag>-chunks.json (logprob_repeat_probe.py) and <tag>-repeat.json (greedy_repeat_probe.py).
Every arm must itself be repeatable (one distinct text, zero logprob spread) for the comparison to mean anything;
that is printed per arm. Exit 0 always: the caller reads the lines."""
import json, os, sys

def load(d, tag, kind):
    p = os.path.join(d, f"{tag}-{kind}.json")
    return json.load(open(p)) if os.path.exists(p) else None

def self_spread(doc):
    return max((p["max_abs_logprob_diff"] for p in doc["per_position"]), default=0.0), doc["distinct_texts"]

def tokens_diff(a, b):
    n = min(len(a), len(b)); first = None; worst = 0.0; top = 0
    for i in range(n):
        (ta, la, pa), (tb, lb, pb) = a[i], b[i]
        if ta != tb:
            first = i if first is None else first
            break
        worst = max(worst, abs(la - lb))
        if pa != pb: top += 1
        if first is None and (la != lb or pa != pb): first = i
    return n, first, worst, top

d, ref, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
for kind in ("short", "chunks"):
    r = load(d, ref, kind)
    if r is None: print(f"{kind}: no reference file for {ref}"); continue
    sp, dt = self_spread(r); print(f"{kind}: {ref} prompt tokens {r['prompt_tokens']}, own spread {sp}, own distinct texts {dt}")
    for t in tags:
        o = load(d, t, kind)
        if o is None: print(f"{kind}: {t} has no file"); continue
        sp, dt = self_spread(o); n, first, worst, top = tokens_diff(r["runs"][0]["tokens"], o["runs"][0]["tokens"])
        same = first is None
        print(f"{kind}: {t} vs {ref}: {'IDENTICAL' if same else 'DIFFERENT'} over {n} positions (tokens, logprobs and top-5); "
              f"first difference at position {first}, max logprob difference before a token change {worst:.6g}, positions with another top-5 {top}; "
              f"{t} own spread {sp}, own distinct texts {dt}")
r = load(d, ref, "repeat")
if r is None: print(f"text: no reference file for {ref}")
else:
    for t in tags:
        o = load(d, t, "repeat")
        if o is None: print(f"text: {t} has no file"); continue
        rows = []
        for pr, po in zip(r["prompts"], o["prompts"]):
            rows.append(f"{'same' if pr['shas'] == po['shas'] else 'other'} ({pr['distinct']}/{po['distinct']} distinct, {pr['runs'][0]['completion_tokens']} vs {po['runs'][0]['completion_tokens']} tokens)")
        print(f"text: {t} vs {ref}: " + "; ".join(rows))
