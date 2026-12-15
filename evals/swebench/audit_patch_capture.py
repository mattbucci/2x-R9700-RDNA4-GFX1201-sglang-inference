#!/usr/bin/env python3
"""Did the patch capture, or the scorer's patch fallback, lose a session's work? (issue 70)

usage: audit_patch_capture.py <runs dir> <out.json> [--omp-store DIR] [--runs name,name,...]

Three ways a session's work misses its score, each counted per run:

1. Binary stub. `git diff` writes a binary file as "Binary files ... differ". In the Docker scorer strict
   `git apply` then fails, `git apply --reject` applies the text hunks anyway, and `patch --batch` reverses them
   ("Reversed (or previously applied) patch detected"): the row reads "applied" and is tested without the source
   change. Counted from predictions (rows with a stub) and from the scorer's run_instance.log (strict apply
   failed, hunks reversed), so any other cause of a failed strict apply shows up too.
2. The session commits. A diff against HEAD drops what was committed. Counted from the oh-my-pi session store:
   bash calls with `git commit` at a command position (not prose inside a heredoc), joined to the instance by the
   work-tree hash and the session window in logs/<iid>.log.
3. Work left in a stash (a wall kill between `git stash` and `git stash pop`). Counted the same way: sessions with
   more stash pushes than pops.

Lanes captured after the fix carry the facts in the prediction row (`capture`: binary, undecodable, head_moved,
stash_left); those are counted as well."""
import calendar, glob, json, os, re, sys
runs_dir, outp = sys.argv[1:3]
def opt(k, d=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
store = opt("--omp-store", os.path.expanduser("~/.omp-lane/agent/sessions")); only = set((opt("--runs") or "").split(",")) - {""}
CMD = r"(?:^|[;&|(\n])\s*git(?:\s+-[cC]\s+\S+|\s+-\S+)*\s+"
COMMIT = re.compile(CMD + r"commit\b(?!\s+--help)")
STASH = re.compile(CMD + r"stash\b(?!\s+(?:pop|apply|list|show|drop|clear|branch))")
POP = re.compile(CMD + r"stash\s+(?:pop|apply)\b")
STUB = re.compile(r"^Binary files (\S+) and (\S+) differ$", re.M)
def jl(p):
    try:
        for line in open(p, errors="replace"):
            try: yield json.loads(line)
            except ValueError: pass
    except OSError: return
def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None
idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    for f in glob.glob(d + "/*.jsonl"):
        t = ts(os.path.basename(f))
        if t: idx.setdefault(h, []).append((t, f))
def bash_calls(f):
    for o in jl(f):
        m = o.get("message") or {}
        if m.get("role") != "assistant": continue
        for c in m.get("content") or []:
            if isinstance(c, dict) and c.get("type") == "toolCall" and c.get("name") == "bash":
                a = c.get("arguments") or {}
                yield str(a.get("command") if isinstance(a, dict) else a)
def scorer_rows(run):
    """Rows of a run whose strict `git apply` failed in the Docker scorer, with the reversed-hunk count."""
    out = []
    for f in glob.glob(run + "/docker-score/logs/run_evaluation/*/*/*/run_instance.log"):
        t = open(f, errors="replace").read()
        if "Failed to apply patch to container: git apply --verbose" not in t: continue
        res = re.search(r"'resolved': (True|False)", t)
        out.append(dict(id=f.split("/")[-2], reversed_hunks=len(re.findall(r"Reversed \(or previously applied\) patch detected", t)),
                        reverted_new_files=len(re.findall(r"which already exists!\s+Assuming -R", t)), reported_applied=">>>>> Applied Patch" in t,
                        resolved=res.group(1) == "True" if res else None))
    return out, len(glob.glob(run + "/docker-score/logs/run_evaluation/*/*/*/run_instance.log"))
res = {}; tot = dict(runs=0, rows=0, stub_rows=0, stub_resolved=0, scorer_logs=0, strict_apply_failed=0, rows_with_reversed_hunks=0,
                     sessions=0, commit=0, commit_empty=0, stash=0, stash_empty=0, capture_notes=0)
for run in sorted(glob.glob(runs_dir + "/*")):
    name = os.path.basename(run)
    if only and name not in only: continue
    preds = {}; notes = {}
    for pf in [run + "/predictions.jsonl"] if os.path.exists(run + "/predictions.jsonl") else sorted(glob.glob(run + "/predictions.*.jsonl")):
        for p in jl(pf):
            if "instance_id" in p:
                preds[p["instance_id"]] = p.get("model_patch") or ""
                if p.get("capture"): notes[p["instance_id"]] = p["capture"]
    if not preds: continue
    scores = {s.get("instance_id"): bool(s.get("resolved")) for s in jl(run + "/scores.jsonl")}
    fb, nlogs = scorer_rows(run)
    r = dict(rows=len(preds), scored=len(scores), binary_stub=[], scorer_logs=nlogs, strict_apply_failed=fb, committed=[], stashed=[],
             sessions_scanned=0, capture_notes=notes)
    for iid, patch in preds.items():
        st = STUB.findall(patch)
        if st:
            files = len(re.findall(r"^diff --git ", patch, re.M))
            r["binary_stub"].append(dict(id=iid, binary_paths=[b[1][2:] if b[1].startswith("b/") else b[0][2:] for b in st][:8], binary_files=len(st),
                                         text_files=files - len(st), patch_bytes=len(patch), resolved=scores.get(iid)))
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        if iid not in preds: continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el: continue
        end = os.path.getmtime(lf); start = end - float(el.group(1)); seen = False; cm = []; sh = []; pop = 0
        for t, f in sorted(idx.get(h.group(1), [])):
            if not (start - 30 <= t <= end): continue
            seen = True
            for cmd in bash_calls(f):
                if COMMIT.search(cmd): cm.append(cmd[:200])
                if STASH.search(cmd): sh.append(cmd[:200])
                if POP.search(cmd): pop += 1
        if not seen: continue
        r["sessions_scanned"] += 1
        row = dict(id=iid, patch_bytes=len(preds[iid]), resolved=scores.get(iid))
        if cm: r["committed"].append(dict(row, calls=len(cm), first=cm[0]))
        if sh and pop < len(sh): r["stashed"].append(dict(row, stashes=len(sh), pops=pop, first=sh[0]))
    res[name] = r
    tot["runs"] += 1; tot["rows"] += r["rows"]; tot["stub_rows"] += len(r["binary_stub"]); tot["stub_resolved"] += sum(1 for x in r["binary_stub"] if x["resolved"])
    tot["scorer_logs"] += nlogs; tot["strict_apply_failed"] += len(fb); tot["rows_with_reversed_hunks"] += sum(1 for x in fb if x["reversed_hunks"]); tot["capture_notes"] += len(notes)
    tot["sessions"] += r["sessions_scanned"]; tot["commit"] += len(r["committed"]); tot["commit_empty"] += sum(1 for x in r["committed"] if not x["patch_bytes"])
    tot["stash"] += len(r["stashed"]); tot["stash_empty"] += sum(1 for x in r["stashed"] if not x["patch_bytes"])
    if r["binary_stub"] or r["committed"] or r["stashed"] or fb or notes:
        print(f"{name}: rows {r['rows']}, sessions scanned {r['sessions_scanned']}")
        for x in r["binary_stub"]: print(f"   binary stub  {x['id']}: {x['binary_files']} binary + {x['text_files']} text files, resolved {x['resolved']}, e.g. {x['binary_paths'][:2]}")
        for x in fb: print(f"   scorer       {x['id']}: strict apply failed, {x['reversed_hunks']} hunk(s) reversed, {x['reverted_new_files']} new file(s) removed, reported applied {x['reported_applied']}, resolved {x['resolved']}")
        for i, n in notes.items(): print(f"   capture note {i}: {json.dumps(n)[:160]}")
        for x in r["committed"]: print(f"   git commit   {x['id']}: patch {x['patch_bytes']} bytes, resolved {x['resolved']}, {x['calls']} calls, first: {x['first'][:110]!r}")
        for x in r["stashed"]: print(f"   git stash    {x['id']}: patch {x['patch_bytes']} bytes, resolved {x['resolved']}, {x['stashes']} stashes / {x['pops']} pops, first: {x['first'][:110]!r}")
print("total:", tot)
json.dump(dict(total=tot, runs=res), open(outp, "w"), indent=1)
