#!/usr/bin/env python3
"""Every finished chat turn of a lane from its level-3 request log, and what a server thinking budget did to them.
usage: lane_turns.py <request log dir> <out.json> [--budget N] [--since 2026-12-15T09:17:43]
Writes the same all_turns list as extract_stalls.py's index.json (budget_by_outcome.py reads it) with two more
fields: forced (the thought ended at the budget) and second_close (the answer text carries another </think>).
Prints the thought-length distribution, the turns at and over the budget, and what followed a forced close."""
import glob, json, os, re, sys, collections, statistics as st
logdir, outp = sys.argv[1:3]
budget = int(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None
since = sys.argv[sys.argv.index("--since") + 1] if "--since" in sys.argv else ""      # local ISO time: drop the boot gates' requests
def events(want):
    for f in sorted(glob.glob(logdir + "/*"), key=os.path.getmtime):
        with open(f, errors="replace") as fh:
            for line in fh:
                i = line.find("{")
                if i < 0 or ('"event": "%s"' % want) not in line[i:i + 200]: continue
                try: yield json.loads(line[i:])
                except ValueError: continue
turns = []
for e in events("request.finished"):
    o = e.get("obj") or {}; out = e.get("out") or {}
    if isinstance(out, list): out = out[-1] if out else {}
    meta = out.get("meta_info") or {}; sp = o.get("sampling_params") or {}
    if (sp.get("max_new_tokens") or 0) < 2000: continue          # probes, gates
    if since and str(e.get("timestamp") or "") < since: continue
    text = out.get("text") or ""; ct = meta.get("completion_tokens") or 0
    fr = meta.get("finish_reason"); fr = fr.get("type") if isinstance(fr, dict) else fr
    m = re.search(r"/work/repo-([0-9a-f]{6,})", o.get("text") or "")
    j = text.find("</think>"); closed = j >= 0; think = text[:j] if closed else text; after = text[j + 8:] if closed else ""
    tt = int(round(ct * len(think) / max(1, len(text))))
    if isinstance(meta.get("reasoning_tokens"), int) and closed: tt = meta["reasoning_tokens"]
    f = re.search(r"<tool_call>\s*<function=([^>\s]+)>", after)
    turns.append(dict(tree=m.group(1) if m else None, prompt_tokens=meta.get("prompt_tokens") or 0, completion_tokens=ct, think_tokens=tt, closed=closed,
                      tool_call="<tool_call>" in after, tool=f.group(1) if f else None, finish=fr, e2e_s=meta.get("e2e_latency"), ts=e.get("timestamp"),
                      forced=bool(budget and closed and budget - 2 <= tt <= budget + 2), second_close="</think>" in after,
                      tool_complete=bool(re.search(r"<tool_call>.*?</function>", after, re.S))))
T = turns; n = len(T)
tot = sum(t["completion_tokens"] for t in T); th = sum(t["think_tokens"] for t in T); sec = sum(t["e2e_s"] or 0 for t in T)
L = sorted(t["think_tokens"] for t in T)
q = lambda p: L[min(n - 1, int(p * n))] if n else 0
s = dict(turns=n, sessions=len({t["tree"] for t in T}), think_share_of_tokens=round(th / max(1, tot), 3), request_s=round(sec),
         think_p50=q(0.5), think_p90=q(0.9), think_p99=q(0.99), think_max=L[-1] if L else 0,
         unclosed_at_limit=sum(1 for t in T if not t["closed"] and t["finish"] == "length"), second_close=sum(t["second_close"] for t in T),
         over={str(b): dict(turns=sum(t["think_tokens"] > b for t in T),
                            share_of_request_s=round(sum((t["e2e_s"] or 0) for t in T if t["think_tokens"] > b) / max(1, sec), 3)) for b in (4096, 8192, 16384)})
print(f"turns {n} in {s['sessions']} sessions | thinking {s['think_share_of_tokens']:.3f} of generated tokens | thought p50 {s['think_p50']} p90 {s['think_p90']} p99 {s['think_p99']} max {s['think_max']}"
      f" | unclosed at the output limit {s['unclosed_at_limit']} | second </think> in the answer {s['second_close']}")
print("turns with a thought over", {b: f"{v['turns']} ({v['share_of_request_s']:.3f} of request seconds)" for b, v in s["over"].items()})
if budget:
    F = [t for t in T if t["forced"]]; over = [t for t in T if t["think_tokens"] > budget + 2]
    s["budget"] = dict(tokens=budget, forced=len(F), forced_sessions=len({t["tree"] for t in F}), over_budget=len(over),
                       tool_complete_after_forced=sum(t["tool_complete"] for t in F), tools_after_forced=dict(collections.Counter(t["tool"] or "none" for t in F)),
                       second_close_after_forced=sum(t["second_close"] for t in F), finish_after_forced=dict(collections.Counter(str(t["finish"]) for t in F)),
                       after_tokens_med=st.median([t["completion_tokens"] - t["think_tokens"] for t in F]) if F else None)
    b = s["budget"]
    print(f"budget {budget}: forced closes {b['forced']} in {b['forced_sessions']} sessions | thoughts over the budget {b['over_budget']} | complete tool call after a forced close "
          f"{b['tool_complete_after_forced']} of {b['forced']} {b['tools_after_forced']} | second </think> after a forced close {b['second_close_after_forced']} | tokens after the thought (median) {b['after_tokens_med']}")
json.dump(dict(summary=s, all_turns=T), open(outp, "w"), indent=1)
