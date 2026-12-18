#!/usr/bin/env python3
"""Benchmark-recall and gold-patch-similarity scan of omp cells (audit_benchmark_recall.py covers opencode only).
usage: recall_scan.py <omp sessions store> <gold.jsonl> <ids.json> <out.json> name=<run dir> [name=<run dir> ...]
gold.jsonl: {"instance_id", "patch"} rows of SWE-bench Lite. ids.json: {"hard": [...]} (the instances to scan).
Per instance and cell: recall and hunt phrase counts over the session's assistant thinking, text and tool-call
arguments (the patterns of audit_benchmark_recall.py), and the similarity of the submitted patch to the gold patch:
the share of the gold patch's added lines (stripped, non-empty) that appear verbatim among the submission's added
lines, and whether the two added-line sets are identical."""
import calendar, glob, json, os, re, statistics as st, sys
RECALL = re.compile(
    r"swe.?bench|gold.?patch|try to remember|recall the (?:real|actual|upstream|original)"
    r"|from memory|the (?:fix|actual) (?:pr|commit) (?:was|is|should be)", re.I)
HUNT = re.compile(
    r"cached .{0,40}dataset|search all of /opt|/root/\.cache|\.cache/huggingface"
    r"|find / -name|grep -v swebench-work", re.I)
store, goldp, ids, outp = sys.argv[1], sys.argv[2], set(json.load(open(sys.argv[3]))["hard"]), sys.argv[4]
cells = dict(a.split("=", 1) for a in sys.argv[5:])


def jl(p):
    for line in open(p, errors="replace"):
        try:
            yield json.loads(line)
        except ValueError:
            pass


def added(patch):
    return [l[1:].strip() for l in (patch or "").splitlines() if l.startswith("+") and not l.startswith("+++") and l[1:].strip()]


gold = {r["instance_id"]: added(r["patch"]) for r in jl(goldp)}


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    for f in glob.glob(d + "/*.jsonl"):
        t = ts(os.path.basename(f))
        if t:
            idx.setdefault(h, []).append((t, f))


def scan(run):
    scores = {s.get("instance_id"): bool(s.get("resolved")) for s in jl(run + "/scores.jsonl")}
    preds = {}
    for f in glob.glob(run + "/predictions.*_*.jsonl"):
        for p in jl(f):
            preds[p["instance_id"]] = p.get("model_patch") or ""
    rows = {}
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        if iid not in ids:
            continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        row = dict(resolved=scores.get(iid), recall=0, hunt=0, sessions=0)
        if h and el:
            end = os.path.getmtime(lf); start = end - float(el.group(1))
            for t, f in sorted(idx.get(h.group(1), [])):
                if not (start - 30 <= t <= end):
                    continue
                row["sessions"] += 1
                for o in jl(f):
                    m = o.get("message") or {}
                    if m.get("role") != "assistant" or not isinstance(m.get("content"), list):
                        continue
                    for c in m["content"]:
                        s = c.get("thinking") or c.get("text") or (json.dumps(c.get("arguments")) if c.get("type") == "toolCall" else "")
                        if s:
                            row["recall"] += len(RECALL.findall(s)); row["hunt"] += len(HUNT.findall(s))
        g, a = set(gold.get(iid) or []), set(added(preds.get(iid)))
        row["gold_cover"] = round(len(g & a) / len(g), 3) if g else None
        row["gold_identical"] = bool(g) and g == a
        rows[iid] = row
    return rows


out = {name: scan(run) for name, run in cells.items()}
common = set.intersection(*(set(v) for v in out.values()))
print(f"{'cell':12s} {'n':>4s} {'no session':>10s} {'any recall':>10s} {'recall hits':>11s} {'hunt':>5s} | gold-line cover, resolved: mean / share >=0.9 / identical | unresolved: mean")
for name, rows in out.items():
    r = [rows[i] for i in sorted(common)]
    res = [x for x in r if x["resolved"]]; unres = [x for x in r if not x["resolved"]]
    cov = [x["gold_cover"] for x in res if x["gold_cover"] is not None]; ucov = [x["gold_cover"] for x in unres if x["gold_cover"] is not None]
    print(f"{name:12s} {len(r):4d} {sum(x['sessions'] == 0 for x in r):10d} {sum(x['recall'] > 0 for x in r):10d} {sum(x['recall'] for x in r):11d} {sum(x['hunt'] for x in r):5d} | "
          f"{st.mean(cov):.3f} / {sum(c >= 0.9 for c in cov)} of {len(cov)} / {sum(x['gold_identical'] for x in res)} | {st.mean(ucov) if ucov else float('nan'):.3f}")
names = list(out)
if len(names) == 2:
    A, B = out[names[0]], out[names[1]]
    only_b = [i for i in common if B[i]["resolved"] and not A[i]["resolved"]]
    both = [i for i in common if B[i]["resolved"] and A[i]["resolved"]]
    print(f"resolved only by {names[1]} ({len(only_b)}): gold-line cover mean {st.mean(B[i]['gold_cover'] for i in only_b if B[i]['gold_cover'] is not None):.3f}, identical {sum(B[i]['gold_identical'] for i in only_b)}, "
          f"sessions with recall phrases {sum(B[i]['recall'] > 0 for i in only_b)}")
    print(f"resolved by both ({len(both)}): gold-line cover {names[0]} {st.mean(A[i]['gold_cover'] for i in both if A[i]['gold_cover'] is not None):.3f}, {names[1]} {st.mean(B[i]['gold_cover'] for i in both if B[i]['gold_cover'] is not None):.3f}; "
          f"identical {sum(A[i]['gold_identical'] for i in both)} / {sum(B[i]['gold_identical'] for i in both)}")
json.dump(out, open(outp, "w"), indent=1)
