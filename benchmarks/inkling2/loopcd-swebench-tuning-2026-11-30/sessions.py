"""Per-arm token accounting from the omp session transcripts of the LoopCD SWE-bench batches."""
import json, re, glob, os, sys, calendar, time, statistics as st
from math import comb
runs, store, out = sys.argv[1], sys.argv[2], sys.argv[3]
arms = ["stock", "h025", "hg025", "g050", "s050", "s025", "s100", "f025", "a050"]
def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0))
idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl"))
rows = []; miss = 0
for d in sorted(glob.glob(runs + "/inkling2-omp-lcd-*-b*")):
    m = re.search(r"lcd-(\w+)-b(\d+)$", d); arm, b = m.group(1), int(m.group(2))
    for lf in glob.glob(d + "/logs/*.log"):
        iid = os.path.basename(lf)[:-4]; txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el: miss += 1; continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        fs = [f for t, f in idx.get(h.group(1), []) if start - 30 <= t <= end]
        if not fs: miss += 1; continue
        r = dict(arm=arm, batch=b, id=iid, wall=float(el.group(1)), sessions=len(fs), turns=0, out=0, reasoning=0, inp=0, cache=0,
                 gen_s=0.0, tool_calls=0, think_turns=0)
        for f in fs:
            for l in open(f):
                try: o = json.loads(l)
                except Exception: continue
                mm = o.get("message") or {}
                if mm.get("role") != "assistant": continue
                u = mm.get("usage") or {}
                r["turns"] += 1; r["out"] += u.get("output", 0); r["reasoning"] += u.get("reasoningTokens", 0) or 0
                r["inp"] += u.get("input", 0); r["cache"] += u.get("cacheRead", 0); r["gen_s"] += (mm.get("duration") or 0) / 1000
                r["tool_calls"] += sum(1 for c in mm.get("content", []) if c.get("type") == "toolCall")
                r["think_turns"] += (u.get("reasoningTokens", 0) or 0) > 0
        rows.append(r)
def sign(k, m): return round(sum(comb(m, j) for j in range(m + 1) if comb(m, j) <= comb(m, k)) / 2 ** m, 5) if m else None
summ = {}
base = {(r["batch"], r["id"]): r for r in rows if r["arm"] == "stock"}
for a in arms:
    R = [r for r in rows if r["arm"] == a and (r["batch"], r["id"]) in base]
    if not R: continue
    n = len(R); S = [base[(r["batch"], r["id"])] for r in R]
    f = lambda k, X=R: sum(x[k] for x in X) / len(X)
    s = dict(n=n)
    for k in ["turns", "out", "reasoning", "gen_s", "wall", "tool_calls"]:
        s[k] = round(f(k), 1); s["stock_" + k] = round(f(k, S), 1)
        lo = sum(x[k] < y[k] for x, y in zip(R, S)); hi = sum(x[k] > y[k] for x, y in zip(R, S))
        s[k + "_lower_of"] = [lo, lo + hi, sign(lo, lo + hi)]
    s["answer"] = round(f("out") - f("reasoning"), 1); s["stock_answer"] = round(f("out", S) - f("reasoning", S), 1)
    s["reasoning_per_turn"] = round(sum(x["reasoning"] for x in R) / sum(x["turns"] for x in R), 1)
    s["answer_per_turn"] = round(sum(x["out"] - x["reasoning"] for x in R) / sum(x["turns"] for x in R), 1)
    s["think_turn_frac"] = round(sum(x["think_turns"] for x in R) / sum(x["turns"] for x in R), 3)
    s["tool_s_per_inst"] = round(f("wall") - f("gen_s"), 1)
    summ[a] = s; print(a, json.dumps(s))
print("unmatched", miss, "rows", len(rows))
tmp = out + ".tmp"; json.dump({"what": "omp session transcripts joined to the LoopCD SWE-bench batches; per-instance means, paired to stock on the same batch and instance; *_lower_of = [instances lower than stock, instances that differ, sign-test p]",
  "unmatched": miss, "summary": summ, "rows": rows}, open(tmp, "w"), indent=1); os.replace(tmp, out)
