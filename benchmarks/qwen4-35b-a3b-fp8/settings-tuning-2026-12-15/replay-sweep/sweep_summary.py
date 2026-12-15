#!/usr/bin/env python3
"""Per-arm summary of replay_sweep.py rows. usage: sweep_summary.py <rows.jsonl> [--base base] [--runaway 8000] [--json out.json]"""
import json, sys, statistics as st, random
argv = sys.argv[1:]; opt = {}
for k in ("--base", "--runaway", "--json"):
    if k in argv:
        i = argv.index(k); opt[k] = argv[i + 1]; del argv[i:i + 2]
BASE, RUN = opt.get("--base", "base"), int(opt.get("--runaway", 8000))
rows = []
for line in open(argv[0]):
    try: rows.append(json.loads(line))
    except ValueError: pass
latest = {}
for r in rows: latest[(r["prompt"], r["arm"], r["k"])] = r
rows = list(latest.values())
arms = []
for r in rows:
    if r["arm"] not in arms: arms.append(r["arm"])
def runaway(r): return (not r["closed"]) or r["think_tokens"] >= RUN
def acted(r): return bool(r["closed"] and r.get("tool") and r.get("tool_complete"))
res = {}
for kind in ("stall", "control", "edit"):
    K = [r for r in rows if r["kind"] == kind]
    if not K: continue
    print(f"\n== {kind} prompts: {len({r['prompt'] for r in K})}")
    print(f"{'arm':14s} {'n':>4s} {'err':>4s} {'runaway':>8s} {'unclosed':>8s} {'tool call':>9s} {'think med':>9s} {'think mean':>10s} {'s med':>6s} {'narr>=10':>8s} {'cjk':>5s} | " + (f"paired vs {BASE}: runaway diff (95% over prompts), think ratio" if kind == "stall" else "copy fidelity"))
    perprompt = {}
    for r in K:
        if not r.get("error"): perprompt.setdefault(r["arm"], {}).setdefault(r["prompt"], []).append(r)
    for arm in arms:
        A = [r for r in K if r["arm"] == arm]; ok = [r for r in A if not r.get("error")]
        if not ok:
            print(f"{arm:14s} {len(A):4d} {len(A):4d}  all errors: {A[0].get('error','')[:120] if A else ''}"); continue
        ra = sum(map(runaway, ok)) / len(ok); un = sum(not r["closed"] for r in ok) / len(ok); tc = sum(map(acted, ok)) / len(ok)
        tm, tmean = st.median(r["think_tokens"] for r in ok), st.mean(r["think_tokens"] for r in ok)
        sm = st.median(r["seconds"] for r in ok); na = sum(r["narration"] >= 10 for r in ok) / len(ok); cj = sum(r["cjk"] > 0 for r in ok) / len(ok)
        pair = ""
        if arm != BASE and BASE in perprompt:
            common = [p for p in perprompt[arm] if p in perprompt[BASE]]
            if common:
                d = [st.mean(map(runaway, perprompt[arm][p])) - st.mean(map(runaway, perprompt[BASE][p])) for p in common]
                rng = random.Random(3); bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(2000))
                tr = st.mean(st.mean(r["think_tokens"] for r in perprompt[arm][p]) for p in common) / max(1, st.mean(st.mean(r["think_tokens"] for r in perprompt[BASE][p]) for p in common))
                pair = f"{st.mean(d):+.3f} ({bs[50]:+.3f} to {bs[1950]:+.3f}) over {len(common)} prompts, think x{tr:.2f}"
        # copy fidelity (rows written by the newer driver): same tool as the recorded turn, identifiers the prompt never
        # shows, and edit headers found in the prompt verbatim
        same = [r.get("tool") == r.get("rec_tool") for r in ok if r.get("rec_tool")]
        ni, nt = sum(r.get("novel_idents") or 0 for r in ok), sum(r.get("idents") or 0 for r in ok)
        hd = [r["header_ok"] for r in ok if r.get("header_ok") is not None]
        fid = dict(same_tool=round(st.mean(same), 4) if same else None, novel_ident_share=round(ni / nt, 4) if nt else None,
                   header_ok=round(st.mean(hd), 4) if hd else None, headers=len(hd))
        if kind != "stall": pair = f"same tool {fid['same_tool']} | novel identifiers {fid['novel_ident_share']} | edit header in prompt {fid['header_ok']} of {fid['headers']}"
        print(f"{arm:14s} {len(A):4d} {len(A)-len(ok):4d} {ra:8.3f} {un:8.3f} {tc:9.3f} {tm:9.0f} {tmean:10.0f} {sm:6.0f} {na:8.3f} {cj:5.3f} | {pair}")
        res[f"{kind}/{arm}"] = dict(n=len(A), errors=len(A) - len(ok), runaway=round(ra, 4), unclosed=round(un, 4), tool_call=round(tc, 4), think_median=tm, think_mean=round(tmean),
                                    seconds_median=sm, narration10=round(na, 4), cjk=round(cj, 4), paired=pair, **fid)
if "--json" in opt: json.dump(res, open(opt["--json"], "w"), indent=1)
