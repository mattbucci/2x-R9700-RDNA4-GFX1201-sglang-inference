#!/usr/bin/env python3
"""Per-session speed and volume of hard-set sessions in several cells (does server load explain wall endings?).
usage: load_compare.py <omp sessions store> <hard-set.json> <out.json> name=<run dir> [name=<run dir> ...]
Per cell over the hard-set instances: sessions, wall endings, median turns, output tokens, reasoning tokens, seconds
inside requests, output tokens per request-second (decode plus any prefill or queueing the request waited through),
and the same rate over the whole session wall."""
import calendar, glob, json, os, re, sys, statistics as st
store, hard, outp = sys.argv[1], set(json.load(open(sys.argv[2]))["hard"]), sys.argv[3]
cells = dict(a.split("=", 1) for a in sys.argv[4:])
def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None
idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    for f in glob.glob(d + "/*.jsonl"):
        t = ts(os.path.basename(f))
        if t: idx.setdefault(h, []).append((t, f))
def jl(p):
    for line in open(p, errors="replace"):
        try: yield json.loads(line)
        except ValueError: pass
def load(run):
    scores = {s.get("instance_id"): bool(s.get("resolved")) for s in jl(run + "/scores.jsonl")}
    out = {}
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        if iid not in hard: continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el: continue
        end = os.path.getmtime(lf); start = end - float(el.group(1)); turns = []
        for t, f in sorted(idx.get(h.group(1), [])):
            if not (start - 30 <= t <= end): continue
            for o in jl(f):
                mm = o.get("message") or {}
                if mm.get("role") != "assistant": continue
                u = mm.get("usage") or {}
                turns.append(dict(r=u.get("reasoningTokens", 0) or 0, o=u.get("output", 0) or 0, s=(mm.get("duration") or 0) / 1000,
                                  inp=(u.get("input", 0) or 0) + (u.get("cacheRead", 0) or 0), cached=u.get("cacheRead", 0) or 0))
        out[iid] = dict(wall=float(el.group(1)), resolved=scores.get(iid, False), turns=turns)
    return out
def med(v):
    v = [x for x in v if x is not None]
    return round(st.median(v), 1) if v else None
res = {}
print(f"{'cell':16s} {'sess':>4s} {'resolved':>8s} {'at wall':>7s} {'turns':>6s} {'out tok':>8s} {'reason tok':>10s} {'request s':>9s} {'tok/req-s':>9s} {'tok/wall-s':>10s} {'pooled tok/req-s':>16s} {'uncached in':>11s}")
for name, run in cells.items():
    S = load(run); S = {i: s for i, s in S.items() if s["turns"]}
    f = lambda fn: med([fn(s) for s in S.values()])
    tot_o = sum(x["o"] for s in S.values() for x in s["turns"]); tot_s = sum(x["s"] for s in S.values() for x in s["turns"])
    row = dict(sessions=len(S), resolved=sum(s["resolved"] for s in S.values()), wall=sum(s["wall"] >= 1790 for s in S.values()), turns=f(lambda s: len(s["turns"])),
               out_tokens=f(lambda s: sum(x["o"] for x in s["turns"])), reason_tokens=f(lambda s: sum(x["r"] for x in s["turns"])),
               request_s=f(lambda s: sum(x["s"] for x in s["turns"])),
               tok_per_request_s=f(lambda s: sum(x["o"] for x in s["turns"]) / max(1, sum(x["s"] for x in s["turns"]))),
               tok_per_wall_s=f(lambda s: sum(x["o"] for x in s["turns"]) / s["wall"]), pooled_tok_per_request_s=round(tot_o / max(1, tot_s), 1),
               uncached_in=f(lambda s: sum(x["inp"] - x["cached"] for x in s["turns"])))
    res[name] = row
    print(f"{name:16s} {row['sessions']:4d} {row['resolved']:8d} {row['wall']:7d} {row['turns']:6.0f} {row['out_tokens']:8.0f} {row['reason_tokens']:10.0f} {row['request_s']:9.0f} "
          f"{row['tok_per_request_s']:9.1f} {row['tok_per_wall_s']:10.1f} {row['pooled_tok_per_request_s']:16.1f} {row['uncached_in']:11.0f}")
json.dump(res, open(outp, "w"), indent=1)
