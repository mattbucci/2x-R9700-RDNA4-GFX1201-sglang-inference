"""Per-turn shape of the thinking lane's sessions against the thinking-off lane, by how the session ended.
usage: think_turns.py <omp sessions store> <out.json> think=<run dir> thinkoff=<run dir>"""
import calendar, glob, json, os, re, sys, statistics as st
store, outp = sys.argv[1], sys.argv[2]
cells = dict(a.split("=", 1) for a in sys.argv[3:])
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
EDIT = re.compile(r"edit|write|patch|replace", re.I)
def load(run):
    preds = {}
    for f in glob.glob(run + "/predictions.*_*.jsonl") + glob.glob(run + "/predictions.jsonl"):
        for p in jl(f): preds[p.get("instance_id")] = p
    scores = {s.get("instance_id"): s for s in jl(run + "/scores.jsonl")}
    out = {}
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]; txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el: continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        turns = []
        for t, f in sorted(idx.get(h.group(1), [])):
            if not (start - 30 <= t <= end): continue
            for o in jl(f):
                mm = o.get("message") or {}
                if mm.get("role") != "assistant": continue
                u = mm.get("usage") or {}
                tools = [c.get("name") for c in mm.get("content", []) if isinstance(c, dict) and c.get("type") == "toolCall"]
                turns.append(dict(r=u.get("reasoningTokens", 0) or 0, o=u.get("output", 0), inp=(u.get("input", 0) or 0) + (u.get("cacheRead", 0) or 0),
                                  s=(mm.get("duration") or 0) / 1000, tools=tools, stop=mm.get("stopReason")))
        out[iid] = dict(wall=float(el.group(1)), hit=float(el.group(1)) >= 1790, patch=bool(((preds.get(iid) or {}).get("model_patch") or "").strip()),
                        resolved=bool((scores.get(iid) or {}).get("resolved")), turns=turns)
    return out
C = {k: load(v) for k, v in cells.items()}
def feats(s):
    t = s["turns"]; rs = [x["r"] for x in t]; tot = sum(rs) or 1
    edits = [i for i, x in enumerate(t) if any(EDIT.search(n or "") for n in x["tools"])]
    cum = 0; t_first_edit = None
    for i, x in enumerate(t):
        if edits and i == edits[0]: t_first_edit = cum
        cum += x["s"]
    return dict(n=len(t), reason=sum(rs), max_think=max(rs or [0]), big8=sum(r for r in rs if r >= 8000) / tot, n_big8=sum(r >= 8000 for r in rs),
                edits=len(edits), first_edit_s=t_first_edit, gen_s=cum, last_stop=t[-1]["stop"] if t else None, last_r=rs[-1] if rs else 0,
                last_tools=t[-1]["tools"] if t else [], peak_in=max([x["inp"] for x in t] or [0]))
def med(v):
    v = [x for x in v if x is not None]
    return round(st.median(v), 1) if v else None
res = {}
for cell, S in C.items():
    groups = {"finished": [i for i in S if not S[i]["hit"]], "wall, patch": [i for i in S if S[i]["hit"] and S[i]["patch"]], "wall, no patch": [i for i in S if S[i]["hit"] and not S[i]["patch"]]}
    for g, ids in groups.items():
        F = [feats(S[i]) for i in ids]
        if not F: continue
        row = dict(n=len(F), resolved=sum(S[i]["resolved"] for i in ids), turns=med([f["n"] for f in F]), reasoning=med([f["reason"] for f in F]), max_think=med([f["max_think"] for f in F]),
                   share_in_8k_thinks=round(sum(f["big8"] * f["reason"] for f in F) / max(1, sum(f["reason"] for f in F)), 3), sessions_with_8k_think=sum(f["n_big8"] > 0 for f in F),
                   sessions_with_20k_think=sum(f["max_think"] >= 20000 for f in F), never_edited=sum(f["edits"] == 0 for f in F), edit_calls=med([f["edits"] for f in F]),
                   first_edit_s=med([f["first_edit_s"] for f in F]), gen_s=med([f["gen_s"] for f in F]), peak_prompt=med([f["peak_in"] for f in F]))
        res[f"{cell} / {g}"] = row
        print(f"{cell:8s} {g:15s}", json.dumps(row))
tools = {}
for cell, S in C.items():
    c = {}
    for s in S.values():
        for x in s["turns"]:
            for n in x["tools"]: c[n] = c.get(n, 0) + 1
    tools[cell] = dict(sorted(c.items(), key=lambda kv: -kv[1])[:10]); print(cell, "tool calls:", tools[cell])
json.dump(dict(groups=res, tools=tools), open(outp, "w"), indent=1)
