#!/usr/bin/env python3
"""Turn-by-turn trace of the agent sessions of one SWE-bench omp cell, for sessions_replay.py.

usage: session_trace.py <omp sessions store> <run dir> <out trace.json> [--history strip|keep]
           [--cut-s N] [--system-tokens N] [--label x]

Per shard (the predictions.<k>_<S>.jsonl files, in completion order) the sessions it ran, and per session its
turns: the wait before the request (the tool run; for the first turn the container set-up), the prompt tokens and
the output tokens. --cut-s drops every turn that started later than N seconds after the cell's first turn, so a
replay covers a window of the lane. --history says what a turn leaves in the next prompt: strip (thinking sessions:
the scaffold drops the thought, the next prompt continues from the previous prompt) or keep (thinking off: the
output stays). The shared system prompt is taken as the shortest first prompt less 300 tokens unless given.
"""
import calendar, glob, json, os, re, sys

argv = sys.argv[1:]
opt = {}
for k in ("--history", "--cut-s", "--system-tokens", "--label"):
    if k in argv:
        i = argv.index(k); opt[k] = argv[i + 1]; del argv[i:i + 2]
store, run, out = argv[0], argv[1], argv[2]
history = opt.get("--history", "strip")
assert history in ("strip", "keep")
cut = float(opt["--cut-s"]) if "--cut-s" in opt else None


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))

shards = {}
nshards = 0
for f in sorted(glob.glob(run + "/predictions.*_*.jsonl")):
    m = re.search(r"predictions\.(\d+)_(\d+)\.jsonl$", f)
    if not m:
        continue
    k, nshards = int(m.group(1)), int(m.group(2))
    for line in open(f, errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "instance_id" in d:
            shards.setdefault(k, []).append(d["instance_id"])

sessions = []
for k in sorted(shards):
    for order, iid in enumerate(shards[k]):
        lf = f"{run}/logs/{iid}.log"
        if not os.path.isfile(lf):
            continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        turns = []
        for t, f in idx.get(h.group(1), []):
            if not (start - 30 <= t <= end):
                continue
            for line in open(f, errors="replace"):
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                mm = o.get("message") or {}
                if mm.get("role") != "assistant" or not mm.get("timestamp"):
                    continue
                u = mm.get("usage") or {}
                t0 = mm["timestamp"] / 1000
                done = (mm.get("completedAt") or (mm["timestamp"] + (mm.get("duration") or 0))) / 1000
                turns.append(dict(t0=t0, done=done, prompt=(u.get("input") or 0) + (u.get("cacheRead") or 0),
                                  out=u.get("output") or 0, ttft=(mm.get("ttft") or 0) / 1000))
        turns = [x for x in turns if x["prompt"] > 0]
        turns.sort(key=lambda x: x["t0"])
        if turns:
            sessions.append(dict(id=iid, shard=k, order=order, start=start, end=end, turns=turns))

first = min(s["turns"][0]["t0"] for s in sessions)
rows = []
dropped_turns = 0
for s in sessions:
    T = s["turns"]
    if cut is not None:
        n = len(T); T = [x for x in T if x["t0"] - first <= cut]; dropped_turns += n - len(T)
        if not T:
            continue
    tl = []
    prev_done = None
    for x in T:
        gap = max(0.0, x["t0"] - (prev_done if prev_done is not None else max(s["start"], first - 600)))
        tl.append([round(gap, 2), x["prompt"], max(1, x["out"]), round(x["ttft"], 2)])
        prev_done = x["done"]
    whole = len(T) == len(s["turns"])
    rows.append(dict(id=s["id"], shard=s["shard"], order=s["order"], tail_s=round(max(0.0, s["end"] - prev_done), 2) if whole else 0.0,
                     turns=tl))
firsts = sorted(r["turns"][0][1] for r in rows)
system = int(opt["--system-tokens"]) if "--system-tokens" in opt else max(1000, firsts[0] - 300)
meta = dict(label=opt.get("--label", os.path.basename(run.rstrip("/"))), shards=nshards, history=history, system_tokens=system,
            cut_s=cut, sessions=len(rows), turns=sum(len(r["turns"]) for r in rows), dropped_turns=dropped_turns,
            prompt_tokens=sum(x[1] for r in rows for x in r["turns"]), output_tokens=sum(x[2] for r in rows for x in r["turns"]),
            recorded_cold_turns=sum(1 for r in rows for x in r["turns"] if x[3] >= 4.0 and x[1] >= 12000),
            turn_fields=["wait before the request s", "prompt tokens", "output tokens", "recorded first-token wait s"])
json.dump(dict(meta=meta, sessions=rows), open(out, "w"))
print(json.dumps(meta))
for k in sorted({r["shard"] for r in rows}):
    R = [r for r in rows if r["shard"] == k]
    print(f"shard {k}: {len(R)} sessions, {sum(len(r['turns']) for r in R)} turns, largest prompt {max(x[1] for r in R for x in r['turns'])}")
