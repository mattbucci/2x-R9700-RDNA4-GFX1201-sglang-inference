#!/usr/bin/env python3
"""What a per-request thinking budget does to stalled turns, and what the strict filter costs in speed.
usage: budget_summary.py <rows-b.jsonl> <arms-b.json> [--rows-a rows-a.jsonl] [--json out.json]
Per arm on the stalled turns: how often the thought reaches the budget (forced close), and after a forced close how
often a complete tool call follows, which tool, how many tokens follow the thought, identifiers the prompt never
shows. Paired against sbase (same boot, no budget) over prompts: complete-tool-call rate, seconds, generated tokens.
Control and edit turns: the same columns (a budget should leave them alone). With --rows-a: tokens per second of
the base arm of the plain boot against sbase of the strict boot on the same prompts (cost of the token filter)."""
import sys, json, random, statistics as st, collections
rows_p, arms_p = sys.argv[1:3]
def opt(k):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
R = [json.loads(l) for l in open(rows_p) if l.strip()]
R = [r for r in R if not r.get("error")]
arms = json.load(open(arms_p)); B = {a["name"]: (a.get("request") or {}).get("max_thinking_tokens") for a in arms}
base = "sbase"; random.seed(1)
def mean(v):
    v = list(v); return sum(v) / len(v) if v else float("nan")
def med(v):
    v = list(v); return st.median(v) if v else float("nan")
def paired(kind, arm, f):
    """mean over prompts of (arm mean - base mean) with a bootstrap interval over prompts."""
    byp = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if r["kind"] == kind and r["arm"] in (arm, base): byp[r["prompt"]][r["arm"]].append(f(r))
    d = [mean(v[arm]) - mean(v[base]) for v in byp.values() if v.get(arm) and v.get(base)]
    if not d: return None
    bs = sorted(mean(random.choices(d, k=len(d))) for _ in range(4000))
    return dict(diff=round(mean(d), 3), lo=round(bs[100], 3), hi=round(bs[3899], 3), prompts=len(d))
out = {}
for kind in ("stall", "control", "edit"):
    K = [r for r in R if r["kind"] == kind]
    if not K: continue
    print(f"\n== {kind} prompts: {len({r['prompt'] for r in K})}")
    print(f"{'arm':10s} {'n':>3s} {'at budget':>9s} {'tool ok':>8s} {'ok | forced':>11s} {'ok | free':>9s} {'unclosed':>8s} {'after med':>9s} {'tok mean':>8s} {'s mean':>7s} {'s med':>6s} {'novel':>6s} {'cjk':>5s} | paired vs sbase: tool ok, seconds, tokens")
    for a in [x["name"] for x in arms]:
        A = [r for r in K if r["arm"] == a]
        if not A: continue
        b = B[a]
        forced = [r for r in A if b and r["think_tokens"] >= b - 2]
        free = [r for r in A if not (b and r["think_tokens"] >= b - 2)]
        ids = sum(r.get("idents") or 0 for r in A); nov = sum(r.get("novel_idents") or 0 for r in A)
        row = dict(n=len(A), budget=b, at_budget=round(len(forced) / len(A), 3), tool_ok=round(mean(r["tool_complete"] for r in A), 3),
                   tool_ok_forced=round(mean(r["tool_complete"] for r in forced), 3) if forced else None,
                   tool_ok_free=round(mean(r["tool_complete"] for r in free), 3) if free else None,
                   unclosed=round(mean(not r["closed"] for r in A), 3),
                   after_tokens_med=med(r["completion_tokens"] - r["think_tokens"] for r in A if r["closed"]),
                   after_tokens_forced_med=med(r["completion_tokens"] - r["think_tokens"] for r in forced if r["closed"]) if forced else None,
                   tokens_mean=round(mean(r["completion_tokens"] for r in A)), seconds_mean=round(mean(r["seconds"] for r in A), 1),
                   seconds_med=round(med(r["seconds"] for r in A), 1), novel_idents=round(nov / ids, 4) if ids else None,
                   cjk=round(mean(r["cjk"] > 0 for r in A), 3),
                   tools_forced=dict(collections.Counter(r["tool"] or "none" for r in forced)),
                   finish_forced=dict(collections.Counter(str(r["finish"]) for r in forced)))
        if kind == "edit":
            h = [r["header_ok"] for r in A if r.get("header_ok") is not None]
            row["edit_header_ok"] = f"{sum(h)} of {len(h)}"
        if a != base:
            row["paired"] = dict(tool_ok=paired(kind, a, lambda r: float(r["tool_complete"])), seconds=paired(kind, a, lambda r: r["seconds"]),
                                 tokens=paired(kind, a, lambda r: float(r["completion_tokens"])))
        out.setdefault(kind, {})[a] = row
        f = lambda v: "   -" if v is None else f"{v:.3f}"
        p = row.get("paired") or {}
        ps = " | ".join(f"{k} {v['diff']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f})" if v else f"{k} -" for k, v in p.items())
        print(f"{a:10s} {row['n']:3d} {row['at_budget']:9.3f} {row['tool_ok']:8.3f} {f(row['tool_ok_forced']):>11s} {f(row['tool_ok_free']):>9s} {row['unclosed']:8.3f} "
              f"{row['after_tokens_med']:9.0f} {row['tokens_mean']:8d} {row['seconds_mean']:7.1f} {row['seconds_med']:6.1f} {f(row['novel_idents']):>6s} {row['cjk']:5.3f} | {ps}")
        if forced: print(f"{'':10s}     forced closes: tools {row['tools_forced']}, finish {row['finish_forced']}, tokens after the thought (median) {row['after_tokens_forced_med']}")
S = [r for r in R if r["kind"] == "stall" and r["arm"] == base]
if S:
    out["sbase_thought_lengths"] = {str(b): round(mean(r["think_tokens"] >= b for r in S), 3) for b in (4096, 8192)}
    print(f"\nsbase stalled turns: thought >= 4096 in {out['sbase_thought_lengths']['4096']:.3f}, >= 8192 in {out['sbase_thought_lengths']['8192']:.3f} of {len(S)} samples")
ra = opt("--rows-a")
if ra:
    A = [json.loads(l) for l in open(ra) if l.strip()]
    def rate(rows):
        byp = collections.defaultdict(list)
        for r in rows:
            if not r.get("error") and r["seconds"] > 0 and r["completion_tokens"] >= 1000: byp[r["prompt"]].append(r["completion_tokens"] / r["seconds"])
        return {p: mean(v) for p, v in byp.items()}
    ba = rate(r for r in A if r["arm"] == "base" and r["kind"] == "stall"); sb = rate(r for r in R if r["arm"] == base and r["kind"] == "stall")
    common = sorted(set(ba) & set(sb))
    if common:
        ratio = [sb[p] / ba[p] for p in common]
        out["strict_filter_speed"] = dict(prompts=len(common), plain_tok_s=round(med(ba[p] for p in common), 1), strict_tok_s=round(med(sb[p] for p in common), 1),
                                          ratio_med=round(med(ratio), 3), ratio_min=round(min(ratio), 3), ratio_max=round(max(ratio), 3))
        print(f"strict filter speed (stalled turns, samples >= 1000 tokens, per-sample tokens/s at the sweep's concurrency): plain boot {out['strict_filter_speed']['plain_tok_s']}, "
              f"strict boot {out['strict_filter_speed']['strict_tok_s']}, per-prompt ratio median {out['strict_filter_speed']['ratio_med']} "
              f"({out['strict_filter_speed']['ratio_min']} to {out['strict_filter_speed']['ratio_max']}) over {len(common)} prompts")
j = opt("--json")
if j: json.dump(out, open(j, "w"), indent=1)
