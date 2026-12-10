"""Per-instance session shape of SWE-bench omp cells, paired against a base cell on the same instances.

usage: paired_sessions.py <omp sessions store> <out.json> <label>=<run dir> [<label>=<run dir> ...]
The first cell is the base. A run dir holds logs/<instance>.log (tree hash + elapsed), predictions.jsonl and,
once scored, scores.jsonl. Sessions are joined by the work-tree hash and the rollout's start..end window
(the method of benchmarks/inkling2/loopcd-swebench-tuning-2026-11-30/sessions.py). --ids-file <json list>
restricts every cell to those instances.
"""
import calendar, glob, json, os, re, sys
from math import comb

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ids_file = None
if "--ids-file" in sys.argv:
    ids_file = sys.argv[sys.argv.index("--ids-file") + 1]
    args.remove(ids_file)
store, out, cells = args[0], args[1], [a.split("=", 1) for a in args[2:]]
only = set(json.load(open(ids_file))) if ids_file else None
WALL_S = 1700.0


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))


def jsonl(path):
    rows = []
    if os.path.isfile(path):
        for line in open(path, errors="replace"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def cell_rows(label, run):
    preds = {p.get("instance_id"): p for p in jsonl(run + "/predictions.jsonl")}
    if not preds:
        for f in glob.glob(run + "/predictions.*_*.jsonl"):
            preds.update({p.get("instance_id"): p for p in jsonl(f)})
    scores = {s.get("instance_id"): s for s in jsonl(run + "/scores.jsonl")}
    rows, miss = [], 0
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        if only is not None and iid not in only:
            continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt)
        el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            miss += 1
            continue
        end = os.path.getmtime(lf)
        start = end - float(el.group(1))
        fs = [f for t, f in idx.get(h.group(1), []) if start - 30 <= t <= end]
        if not fs:
            miss += 1
            continue
        patch = (preds.get(iid) or {}).get("model_patch") or ""
        sc = scores.get(iid) or {}
        r = dict(cell=label, id=iid, wall=float(el.group(1)), hit_wall=float(el.group(1)) >= WALL_S,
                 patch=bool(patch.strip()), resolved=bool(sc.get("resolved")) if sc else None, sessions=len(fs),
                 turns=0, out=0, reasoning=0, gen_s=0.0, ttft_s=0.0, tool_calls=0)
        for f in fs:
            for o in jsonl(f):
                mm = o.get("message") or {}
                if mm.get("role") != "assistant":
                    continue
                u = mm.get("usage") or {}
                r["turns"] += 1
                r["out"] += u.get("output", 0)
                r["reasoning"] += u.get("reasoningTokens", 0) or 0
                r["gen_s"] += (mm.get("duration") or 0) / 1000
                r["ttft_s"] += (mm.get("ttft") or 0) / 1000
                r["tool_calls"] += sum(1 for c in mm.get("content", []) if isinstance(c, dict) and c.get("type") == "toolCall")
        rows.append(r)
    return rows, miss


def sign(k, m):
    return round(sum(comb(m, j) for j in range(m + 1) if comb(m, j) <= comb(m, k)) / 2 ** m, 5) if m else None


def mcnemar(b, c):
    n = b + c
    return round(min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n), 4) if n else 1.0


all_rows, summary, missing = [], {}, {}
base = None
for label, run in cells:
    rows, miss = cell_rows(label, run)
    all_rows += rows
    missing[label] = miss
    by = {r["id"]: r for r in rows}
    if base is None:
        base = by
    R = [r for r in rows if r["id"] in base]
    S = [base[r["id"]] for r in R]
    if not R:
        continue
    mean = lambda k, X: round(sum(x[k] for x in X) / len(X), 1)
    s = dict(n=len(R), hit_wall=sum(r["hit_wall"] for r in R), base_hit_wall=sum(x["hit_wall"] for x in S),
             patches=sum(r["patch"] for r in R), base_patches=sum(x["patch"] for x in S))
    if all(r["resolved"] is not None for r in R) and all(x["resolved"] is not None for x in S):
        gained = sum(r["resolved"] and not x["resolved"] for r, x in zip(R, S))
        lost = sum(x["resolved"] and not r["resolved"] for r, x in zip(R, S))
        s.update(resolved=sum(r["resolved"] for r in R), base_resolved=sum(x["resolved"] for x in S),
                 gained=gained, lost=lost, mcnemar_p=mcnemar(gained, lost))
    for k in ("wall", "turns", "out", "reasoning", "gen_s", "tool_calls"):
        s[k], s["base_" + k] = mean(k, R), mean(k, S)
        lo = sum(r[k] < x[k] for r, x in zip(R, S))
        hi = sum(r[k] > x[k] for r, x in zip(R, S))
        s[k + "_lower_of"] = [lo, lo + hi, sign(lo, lo + hi)]
    # Sessions that finished under the wall in both cells: token counts there are not cut off by the wall.
    F = [(r, x) for r, x in zip(R, S) if not r["hit_wall"] and not x["hit_wall"]]
    if F:
        fr, fx = [r for r, _ in F], [x for _, x in F]
        s["both_finished"] = dict(
            n=len(F), wall=[mean("wall", fr), mean("wall", fx)], turns=[mean("turns", fr), mean("turns", fx)],
            out=[mean("out", fr), mean("out", fx)], reasoning=[mean("reasoning", fr), mean("reasoning", fx)],
            wall_lower_of=[sum(r["wall"] < x["wall"] for r, x in F), len(F),
                           sign(sum(r["wall"] < x["wall"] for r, x in F), len(F))],
            out_lower_of=[sum(r["out"] < x["out"] for r, x in F), len(F),
                          sign(sum(r["out"] < x["out"] for r, x in F), len(F))])
    tt = sum(r["turns"] for r in R)
    s["reasoning_per_turn"] = round(sum(r["reasoning"] for r in R) / max(tt, 1), 1)
    s["answer_per_turn"] = round(sum(r["out"] - r["reasoning"] for r in R) / max(tt, 1), 1)
    dec = [r["out"] / (r["gen_s"] - r["ttft_s"]) for r in R if r["gen_s"] - r["ttft_s"] > 1]
    s["decode_tok_s_median"] = round(sorted(dec)[len(dec) // 2], 1) if dec else None
    summary[label] = s
    print(label, json.dumps(s))
print("unmatched", missing, "rows", len(all_rows))
tmp = out + ".tmp"
json.dump({"what": "omp session transcripts joined to SWE-bench cells by work-tree hash and rollout window; per-instance "
           "means, paired to the first cell on the same instances; *_lower_of = [instances lower than base, instances "
           "that differ, two-sided sign test p]; hit_wall = rollout elapsed >= 1700 s",
           "cells": dict(cells), "unmatched": missing, "summary": summary, "rows": all_rows}, open(tmp, "w"), indent=1)
os.replace(tmp, out)
