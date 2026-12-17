#!/usr/bin/env python3
"""Before/after the issue 74 rescoring: resolved counts and exact McNemar for every pair of cells on one instance set."""
import json, sys, os, itertools
from math import comb
runs, out = sys.argv[1], sys.argv[2]; cells = sys.argv[3:]
def p2(g, l):
    n = g + l
    if n == 0: return 1.0
    lo = min(g, l); return round(min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n), 4)
def res(path):
    return {json.loads(l)["instance_id"] for l in open(path) if l.strip() and json.loads(l).get("resolved")}
def ids(path):
    return {json.loads(l)["instance_id"] for l in open(path) if l.strip()}
data = {}
for c in cells:
    d = f"{runs}/{c}"; pre = d + "/scores.pre-issue74.jsonl"
    data[c] = {"ids": ids(d + "/predictions.jsonl"), "before": res(pre if os.path.exists(pre) else d + "/scores.jsonl"), "after": res(d + "/scores.jsonl")}
doc = {"cells": {c: {"instances": len(v["ids"]), "before": len(v["before"]), "after": len(v["after"])} for c, v in data.items()}, "pairs": []}
flips = cross = 0
for a, b in itertools.combinations(cells, 2):
    if data[a]["ids"] != data[b]["ids"]: continue
    row = {"a": a, "b": b}
    for k in ("before", "after"):
        g = len(data[a][k] - data[b][k]); l = len(data[b][k] - data[a][k])
        row[k] = {"a": len(data[a][k]), "b": len(data[b][k]), "a_only": g, "b_only": l, "mcnemar_p": p2(g, l)}
    sb = (row["before"]["a"] > row["before"]["b"]) - (row["before"]["a"] < row["before"]["b"]); sa = (row["after"]["a"] > row["after"]["b"]) - (row["after"]["a"] < row["after"]["b"])
    row["sign_changed"] = sb != sa and sb != 0 and sa != 0; row["crossed_0.05"] = (row["before"]["mcnemar_p"] < 0.05) != (row["after"]["mcnemar_p"] < 0.05)
    flips += row["sign_changed"]; cross += row["crossed_0.05"]; doc["pairs"].append(row)
doc["summary"] = {"pairs": len(doc["pairs"]), "sign_changed": flips, "crossed_0.05": cross,
                  "significant_before": sum(1 for r in doc["pairs"] if r["before"]["mcnemar_p"] < 0.05), "significant_after": sum(1 for r in doc["pairs"] if r["after"]["mcnemar_p"] < 0.05)}
json.dump(doc, open(out, "w"), indent=1); print(doc["summary"])
for r in doc["pairs"]:
    if r["sign_changed"] or r["crossed_0.05"] or r["before"]["mcnemar_p"] < 0.1 or r["after"]["mcnemar_p"] < 0.1:
        print(r["a"], "vs", r["b"], "| before", r["before"]["a"], r["before"]["b"], "p", r["before"]["mcnemar_p"], "| after", r["after"]["a"], r["after"]["b"], "p", r["after"]["mcnemar_p"], "| sign changed" if r["sign_changed"] else "", "| crossed" if r["crossed_0.05"] else "")
