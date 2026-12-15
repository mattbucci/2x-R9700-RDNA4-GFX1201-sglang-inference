"""Outcome of every web_search call in a lane's omp sessions. usage: websearch_outcomes.py <store> <run dir>"""
import calendar, glob, json, os, re, sys, collections
store, run = sys.argv[1], sys.argv[2]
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
out = collections.Counter(); ex = {}; sess = 0; n = 0; first_turn = []; roles = collections.Counter()
for lf in sorted(glob.glob(run + "/logs/*.log")):
    txt = open(lf, errors="replace").read()
    h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
    if not h or not el: continue
    end = os.path.getmtime(lf); start = end - float(el.group(1)); n += 1; had = False
    for t, f in sorted(idx.get(h.group(1), [])):
        if not (start - 30 <= t <= end): continue
        pending = {}; turn = 0
        for o in jl(f):
            mm = o.get("message") or {}; roles[mm.get("role")] += 1
            if mm.get("role") == "assistant":
                turn += 1
                for c in mm.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "toolCall" and c.get("name") == "web_search":
                        pending[c.get("id")] = turn; had = True; first_turn.append(turn)
            elif mm.get("role") in ("toolResult", "tool"):
                cid = mm.get("toolCallId") or mm.get("tool_call_id")
                if cid in pending:
                    body = json.dumps(mm.get("content"))[:4000]
                    kind = "error" if (mm.get("isError") or re.search(r"error|failed|ENOTFOUND|EAI_AGAIN|timed? ?out|fetch failed|network|unavailable|no provider|not configured", body, re.I)) else ("results" if re.search(r"https?://", body) else "other")
                    out[kind] += 1; ex.setdefault(kind, []).append(body[:300]); del pending[cid]
    sess += had
print("sessions", n, "with a web_search call", sess, "| calls by outcome", dict(out), "| roles", dict(roles))
import statistics
print("turn of the web_search call: median", statistics.median(first_turn) if first_turn else None, "max", max(first_turn or [0]))
for k, v in ex.items():
    print("--", k)
    for b in v[:3]: print("   ", b)
