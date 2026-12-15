"""What the thinking lane's reasoning is about: sentence-level share of reasoning text by topic, by how the session
ended, plus the tool calls aimed at finding the fix or probing the environment.
usage: think_focus.py <omp sessions store> <run dir> <out.json> [--samples N]"""
import calendar, glob, json, os, re, sys, random
store, run, outp = sys.argv[1], sys.argv[2], sys.argv[3]
NS = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 0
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
CATS = {
 "benchmark": re.compile(r"swe-?bench|benchmark|hidden tests?|test patch|fail_to_pass|pass_to_pass|grad(ed|er|ing)|evaluat(ed|ion|or)|the tests? (that )?(will|would) be (run|applied|added)|being tested on|this (is|looks like) a (known|real) (issue|bug) from", re.I),
 "recall": re.compile(r"upstream (fix|patch|commit|pr|change)|(actual|real|official|merged|original) (fix|patch|commit|pr|solution)|i (recall|remember)|my memory|from memory|if i recall|the fix (that )?(was|landed|got) |fixed in (version|django|sympy|sphinx|matplotlib|[0-9])|(pr|pull request|commit|issue|ticket) ?#?\d{3,}", re.I),
 "sandbox": re.compile(r"sandbox|container|docker|no (network|internet)|offline|network (access|is)|can'?t (access|reach|download)|pip (install|download)|site-packages|conda|permission denied|read-only|/work/repo|environment (is|has|doesn)", re.I),
 "loop": re.compile(r"(let me|i'?ll|i should|i need to) (just|now|actually) (do|make|proceed|implement|write|apply|start)|making the (tool )?call|here goes|stuck in a loop|i keep (saying|going)|stop deliberating|ok(ay)?,? (let me|i'?m going to) (do|make|implement)", re.I),
}
preds = {}
for f in glob.glob(run + "/predictions.*_*.jsonl"):
    for p in jl(f): preds[p.get("instance_id")] = p
G = {}; calls = {}; samples = {c: [] for c in CATS}; ws = []; rng = random.Random(7)
FIND = re.compile(r"git (log|show|blame|fetch|pull|ls-remote|stash)|\bcurl\b|\bwget\b|pip (download|install|show)|github\.com|find / |locate |\.cache|site-packages|/opt/|swe|\.orig|\.rej", re.I)
for lf in sorted(glob.glob(run + "/logs/*.log")):
    iid = os.path.basename(lf)[:-4]; txt = open(lf, errors="replace").read()
    h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
    if not h or not el: continue
    end = os.path.getmtime(lf); start = end - float(el.group(1))
    hit = float(el.group(1)) >= 1790; patch = bool(((preds.get(iid) or {}).get("model_patch") or "").strip())
    g = "finished" if not hit else ("wall, patch" if patch else "wall, no patch")
    A = G.setdefault(g, dict(n=0, chars=0, big_chars=0, **{c: 0 for c in CATS}, **{"big_" + c: 0 for c in CATS}, **{"sess_" + c: 0 for c in CATS}, sess_search=0, sess_find=0))
    K = calls.setdefault(g, dict(tool_calls=0, web_search=0, bash=0, bash_find=0))
    A["n"] += 1; seen = set(); s_search = s_find = False
    for t, f in sorted(idx.get(h.group(1), [])):
        if not (start - 30 <= t <= end): continue
        for o in jl(f):
            mm = o.get("message") or {}
            if mm.get("role") != "assistant": continue
            big = ((mm.get("usage") or {}).get("reasoningTokens", 0) or 0) >= 8000
            for c in mm.get("content", []):
                if not isinstance(c, dict): continue
                if c.get("type") == "thinking":
                    for sent in re.split(r"(?<=[.!?])\s+|\n+", c.get("thinking") or ""):
                        L = len(sent)
                        if L < 8: continue
                        A["chars"] += L
                        if big: A["big_chars"] += L
                        for cat, rx in CATS.items():
                            if rx.search(sent):
                                A[cat] += L; seen.add(cat)
                                if big: A["big_" + cat] += L
                                if g == "wall, no patch" and rng.random() < 0.004: samples[cat].append((iid, sent[:260]))
                elif c.get("type") == "toolCall":
                    K["tool_calls"] += 1; args = json.dumps(c.get("arguments") or c.get("input") or {})
                    if c.get("name") == "web_search":
                        K["web_search"] += 1; s_search = True; ws.append((g, iid, args[:200]))
                    if c.get("name") == "bash":
                        K["bash"] += 1
                        if FIND.search(args): K["bash_find"] += 1; s_find = True
    for cat in seen: A["sess_" + cat] += 1
    A["sess_search"] += s_search; A["sess_find"] += s_find
res = {}
for g in ("finished", "wall, patch", "wall, no patch"):
    A = G.get(g)
    if not A: continue
    row = dict(sessions=A["n"], reasoning_chars=A["chars"], share_in_8k_thinks=round(A["big_chars"] / max(1, A["chars"]), 3))
    for c in CATS:
        row[c] = dict(share=round(A[c] / max(1, A["chars"]), 4), share_inside_8k_thinks=round(A["big_" + c] / max(1, A["big_chars"]), 4), sessions=A["sess_" + c])
    row["problem_share"] = round(1 - sum(A[c] for c in CATS) / max(1, A["chars"]), 4)
    row["sessions_with_web_search"] = A["sess_search"]; row["sessions_with_fix_hunting_bash"] = A["sess_find"]; row["calls"] = calls[g]
    res[g] = row; print(g, json.dumps(row))
json.dump(dict(groups=res, web_search_examples=[w for w in ws][:60]), open(outp, "w"), indent=1)
for c in CATS:
    print(f"\n-- samples '{c}' (wall, no patch)")
    for iid, s in rng.sample(samples[c], min(NS, len(samples[c]))): print(f"  [{iid}] {s}")
print("\n-- web_search calls (sample)")
for g, iid, a in rng.sample(ws, min(14, len(ws))): print(f"  [{g}] [{iid}] {a}")
