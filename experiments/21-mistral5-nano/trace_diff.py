#!/usr/bin/env python3
"""Compare the SGLANG_SHORTCUT_TRACE lines of repeated identical requests. A request starts at each EXTEND forward
that follows a non-EXTEND one (or at the first). Every later request is compared to the first line by line; the
first differing line names the first stage that is not repeatable. usage: trace_diff.py <trace.jsonl> [...]"""
import collections, json, sys

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    # A forward cut by a truncation of the trace file (the server writes through a buffer) does not start at the
    # embeddings: drop it.
    starts = {}
    for r in rows: starts.setdefault(r["f"], r["stage"])
    rows = [r for r in rows if starts[r["f"]] == "embeds"]
    reqs, prev_mode, prev_f = [], None, None
    for r in rows:
        if r["f"] != prev_f:
            if r["mode"] == "EXTEND" and prev_mode != "EXTEND": reqs.append([])
            prev_f, prev_mode = r["f"], r["mode"]
        if reqs: reqs[-1].append(r)
    print(f"{path.rsplit('/', 1)[-1]}: {len(rows)} lines, {len(reqs)} requests of {[len(q) for q in reqs]} lines, forwards per request {[len({r['f'] for r in q}) for q in reqs]}")
    if len(reqs) < 2: continue
    ref = reqs[0]; f0 = ref[0]["f"]
    for i, req in enumerate(reqs[1:], 1):
        base = req[0]["f"]; first = None; by_stage = collections.Counter(); ndiff = 0
        for a, b in zip(ref, req):
            ka = (a["f"] - f0, a["mode"], a["layer"], a["stage"], tuple(a["shape"])); kb = (b["f"] - base, b["mode"], b["layer"], b["stage"], tuple(b["shape"]))
            if ka != kb:
                first = first or ("structure", ka, kb); break
            if (a["s1"], a["s2"]) != (b["s1"], b["s2"]):
                ndiff += 1; by_stage[(a["layer"], a["stage"])] += 1
                if first is None: first = ("values", ka)
        print(f"  request {i} vs 0: {'identical' if first is None else 'first difference ' + str(first)}; differing lines {ndiff} of {min(len(ref), len(req))}")
        if first and first[0] == "values":
            fwd = first[1][0]
            order = [(a['layer'], a['stage']) for a, b in zip(ref, req) if a['f'] - f0 == fwd and (a['s1'], a['s2']) != (b['s1'], b['s2'])][:8]
            print(f"    in forward {fwd} ({first[1][1]}), the first differing stages in order: {order}")
