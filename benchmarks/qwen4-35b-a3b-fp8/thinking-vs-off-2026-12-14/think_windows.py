"""Random windows from the long thoughts (>= 8K reasoning tokens) of wall-no-patch sessions, for reading by hand; and
per long thought, whether it carries benchmark / recall cues at all. usage: think_windows.py <store> <run dir> <n>"""
import calendar, glob, json, os, re, sys, random
store, run, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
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
BM = re.compile(r"swe-?bench|benchmark|hidden tests?|test patch|fail_to_pass|golden patch|gold patch|the tests? (that )?(will|would) be (run|applied|added)", re.I)
RC = re.compile(r"upstream (fix|patch|commit|pr|change)|(actual|real|official|merged|original) (fix|patch|commit|pr|solution)|i (recall|remember)|my memory|from memory", re.I)
preds = {}
for f in glob.glob(run + "/predictions.*_*.jsonl"):
    for p in jl(f): preds[p.get("instance_id")] = p
big = []; tally = {}
for lf in sorted(glob.glob(run + "/logs/*.log")):
    iid = os.path.basename(lf)[:-4]; txt = open(lf, errors="replace").read()
    h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
    if not h or not el: continue
    end = os.path.getmtime(lf); start = end - float(el.group(1))
    hit = float(el.group(1)) >= 1790; patch = bool(((preds.get(iid) or {}).get("model_patch") or "").strip())
    g = "finished" if not hit else ("wall, patch" if patch else "wall, no patch")
    for t, f in sorted(idx.get(h.group(1), [])):
        if not (start - 30 <= t <= end): continue
        for o in jl(f):
            mm = o.get("message") or {}
            if mm.get("role") != "assistant" or ((mm.get("usage") or {}).get("reasoningTokens", 0) or 0) < 8000: continue
            tx = "".join((c.get("thinking") or "") for c in mm.get("content", []) if isinstance(c, dict) and c.get("type") == "thinking")
            nb, nr = len(BM.findall(tx)), len(RC.findall(tx))
            T = tally.setdefault(g, dict(thoughts=0, any_benchmark=0, any_recall=0, either=0, bm_per_10k_chars=0.0, chars=0, cues=0))
            T["thoughts"] += 1; T["any_benchmark"] += nb > 0; T["any_recall"] += nr > 0; T["either"] += (nb + nr) > 0; T["chars"] += len(tx); T["cues"] += nb + nr
            if g == "wall, no patch": big.append((iid, tx))
for g, T in tally.items():
    T["bm_per_10k_chars"] = round(T.pop("cues") / max(1, T["chars"]) * 10000, 2); print(g, T)
rng = random.Random(11)
for k in range(N):
    iid, tx = rng.choice(big); i = rng.randrange(0, max(1, len(tx) - 700))
    print(f"\n[{k+1}] {iid} @{i/len(tx):.0%} of {len(tx)} chars: " + tx[i:i + 700].replace("\n", " "))
