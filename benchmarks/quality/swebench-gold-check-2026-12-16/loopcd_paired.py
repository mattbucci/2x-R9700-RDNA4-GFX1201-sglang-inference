#!/usr/bin/env python3
"""Paired statistics against stock from a LoopCD batches.json (same fields as paired-vs-stock.json)."""
import json, sys, statistics as st
from math import comb

def binom2(k, n):  # exact two-sided sign / McNemar test at p = 0.5
    if n == 0: return None
    lo = min(k, n - k)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n), 4)

doc = json.load(open(sys.argv[1])); out = {}
order = ["stock", "h025", "hg025", "g050", "s050", "s025", "s100", "f025", "a050"]
for a in order:
    n = res = sres = g = l = fa = sl = 0; w = []; sw = []
    for b in doc["batches"]:
        if a not in b["arms"]: continue
        A, S = b["arms"][a], b["arms"]["stock"]
        ar, sr = set(A["resolved"]), set(S["resolved"])
        n += A["n"]; res += len(ar); sres += len(sr); g += len(ar - sr); l += len(sr - ar)
        for iid, x in A["wall_s"].items():
            if iid in S["wall_s"]:
                w.append(x); sw.append(S["wall_s"][iid])
                if a != "stock": fa += x < S["wall_s"][iid]; sl += x > S["wall_s"][iid]
    out[a] = {"n": n, "resolved": res, "stock_resolved": sres, "gained": g, "lost": l,
              "mcnemar_p": None if a == "stock" else binom2(g, g + l), "paired_sessions": len(w), "faster": fa, "slower": sl,
              "sign_p": None if a == "stock" else binom2(fa, fa + sl), "wall_sum": round(sum(w)), "stock_wall_sum": round(sum(sw)),
              "median": round(st.median(w)), "stock_median": round(st.median(sw))}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for a in order: print(a, out[a])
