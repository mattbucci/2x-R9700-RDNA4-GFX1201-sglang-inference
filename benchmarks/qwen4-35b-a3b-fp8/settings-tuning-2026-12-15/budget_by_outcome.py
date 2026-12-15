#!/usr/bin/env python3
"""Where a per-turn thinking budget would act, by session outcome.
usage: budget_by_outcome.py <prompts index.json> <run dir> <out.json> [--budgets 4096,8192,16384]
Joins the request-log turns (keyed by the work-tree hash) to the lane's instances (logs/<iid>.log carry the hash,
scores.jsonl the result, preds the patch) and reports per outcome class: sessions, request seconds, the share of
request seconds spent on thought tokens past each budget (a turn's seconds are split by its token shares), and how
many sessions would get back at least 3 and 6 minutes.  A projection of time, not of outcomes."""
import sys, json, re, os, glob, statistics as st
ix, run, outp = sys.argv[1:4]
budgets = [4096, 8192, 16384]
if "--budgets" in sys.argv: budgets = [int(x) for x in sys.argv[sys.argv.index("--budgets") + 1].split(",")]
def jl(p):
    for line in open(p, errors="replace"):
        try: yield json.loads(line)
        except ValueError: pass
turns = {}
for t in json.load(open(ix))["all_turns"]:
    if t.get("tree"): turns.setdefault(t["tree"], []).append(t)
scores = {s.get("instance_id"): bool(s.get("resolved")) for s in jl(run + "/scores.jsonl")}
preds = {}
for pf in glob.glob(run + "/*.jsonl"):
    if os.path.basename(pf) == "scores.jsonl": continue
    for p in jl(pf):
        if "instance_id" in p and "model_patch" in p: preds[p["instance_id"]] = bool((p.get("model_patch") or "").strip())
rows = []
for lf in sorted(glob.glob(run + "/logs/*.log")):
    iid = os.path.basename(lf)[:-4]; txt = open(lf, errors="replace").read()
    h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
    if not h or not el: continue
    T = turns.get(h.group(1), []); wall = float(el.group(1)) >= 1790; res = scores.get(iid, False); patch = preds.get(iid)
    cls = ("resolved, finished" if res and not wall else "resolved, at the wall" if res else
           "unresolved, finished" if not wall else "at the wall, empty patch" if not patch else "at the wall, wrong patch")
    req = sum(t["e2e_s"] or 0 for t in T)
    past = {b: sum((t["e2e_s"] or 0) * max(0, t["think_tokens"] - b) / max(1, t["completion_tokens"]) for t in T) for b in budgets}
    last = max(T, key=lambda t: t["ts"]) if T else None
    rows.append(dict(id=iid, cls=cls, turns=len(T), request_s=round(req, 1), elapsed_s=float(el.group(1)),
                     think_share=round(sum(t["think_tokens"] for t in T) / max(1, sum(t["completion_tokens"] for t in T)), 3),
                     longest_think=max((t["think_tokens"] for t in T), default=0),
                     over=({str(b): sum(t["think_tokens"] > b for t in T) for b in budgets}),
                     past_s={str(b): round(v, 1) for b, v in past.items()},
                     last_turn=dict(think_tokens=last["think_tokens"], closed=last["closed"], tool=last["tool"], finish=last["finish"]) if last else None))
order = ["resolved, finished", "resolved, at the wall", "unresolved, finished", "at the wall, wrong patch", "at the wall, empty patch"]
summary = {}
print(f"{'outcome':26s} {'n':>3s} {'turns':>6s} {'req s':>6s} {'think':>6s} {'longest':>8s} | " +
      " | ".join(f"past {b}: share, >=3 min, >=6 min" for b in budgets))
for c in order + ["all"]:
    R = [r for r in rows if c == "all" or r["cls"] == c]
    if not R: continue
    s = dict(n=len(R), turns_med=st.median(r["turns"] for r in R), request_s_med=round(st.median(r["request_s"] for r in R)),
             think_share_med=round(st.median(r["think_share"] for r in R), 3), longest_think_med=round(st.median(r["longest_think"] for r in R)),
             last_turn_unclosed=sum(1 for r in R if r["last_turn"] and not r["last_turn"]["closed"]), budgets={})
    cells = []
    for b in budgets:
        tot = sum(r["request_s"] for r in R); p = sum(r["past_s"][str(b)] for r in R)
        g3 = sum(r["past_s"][str(b)] >= 180 for r in R); g6 = sum(r["past_s"][str(b)] >= 360 for r in R)
        s["budgets"][str(b)] = dict(share_of_request_s=round(p / max(1, tot), 3), sessions_3min=g3, sessions_6min=g6)
        cells.append(f"{p / max(1, tot):10.3f} {g3:9d} {g6:9d}   ")
    summary[c] = s
    print(f"{c:26s} {s['n']:3d} {s['turns_med']:6.0f} {s['request_s_med']:6d} {s['think_share_med']:6.3f} {s['longest_think_med']:8d} | " + " | ".join(cells))
print("last turn unclosed at session end:", {c: summary[c]["last_turn_unclosed"] for c in summary})
json.dump(dict(run=os.path.basename(run), budgets=budgets, summary=summary, sessions=rows), open(outp, "w"), indent=1)
