"""Per-turn prompt cache use of SWE-bench omp cells, read from the omp session files.

usage: turn_cache.py <omp sessions store> <out.json> <label>=<run dir>... [--ids-file <json list>] [--show <label>]
omp records no cache reads for this server, so a turn counts as cold when its first token took at least
4 seconds (a warm turn waits under a second). Prints one row
per cell and, with --show, the turn sequence of that cell's three sessions with the most cold prompt tokens.
"""
import calendar, glob, json, os, re, sys

argv = sys.argv[1:]
opt = {}
for k in ("--ids-file", "--show"):
    if k in argv:
        i = argv.index(k); opt[k] = argv[i + 1]; del argv[i:i + 2]
store, out, cells = argv[0], argv[1], [a.split("=", 1) for a in argv[2:]]
only = set(json.load(open(opt["--ids-file"]))) if "--ids-file" in opt else None


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))


def jsonl(path):
    rows = []
    if os.path.isfile(path):
        for line in open(path, errors="replace"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


result = {}
print(f"{'cell':9} {'turns':>6} {'prompt tok':>11} {'cold turns':>10} {'cold tok':>10} {'cold ttft s':>11} "
      f"{'warm ttft s':>11} {'gen s':>8} {'cold turn s':>11} {'sessions w/ cold runs':>21} {'out tok':>9} {'tok/s':>6}")
for label, run in cells:
    sess = []
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        if only is not None and iid not in only:
            continue
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt)
        el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        turns = []
        for t, f in idx.get(h.group(1), []):
            if not (start - 30 <= t <= end):
                continue
            for o in jsonl(f):
                mm = o.get("message") or {}
                if mm.get("role") != "assistant":
                    continue
                u = mm.get("usage") or {}
                inp = (u.get("input") or 0); rd = (u.get("cacheRead") or 0)
                turns.append(dict(prompt=inp + rd, read=rd, out=u.get("output") or 0,
                                  ttft=(mm.get("ttft") or 0) / 1000, dur=(mm.get("duration") or 0) / 1000,
                                  kinds=sorted({c.get("type") for c in mm.get("content", []) if isinstance(c, dict)})))
        for x in turns:
            x["cold"] = x["ttft"] >= 4.0
        sess.append(dict(id=iid, turns=turns))
    T = [x for s in sess for x in s["turns"]]
    cold = [x for x in T if x["cold"]]; warm = [x for x in T if not x["cold"]]
    p = sum(x["prompt"] for x in T); r = sum(x["read"] for x in T); ct = sum(x["prompt"] for x in cold)
    row = dict(turns=len(T), prompt_tokens=p, cold_turns=len(cold), cold_prompt_tokens=ct,
               cold_ttft_s=round(sum(x["ttft"] for x in cold), 1), warm_ttft_s=round(sum(x["ttft"] for x in warm), 1),
               sessions_with_cold_runs=sum(1 for s in sess if sum(x["cold"] for x in s["turns"]) > 1), sessions=len(sess),
               gen_s=round(sum(x["dur"] for x in T), 1), cold_turn_gen_s=round(sum(x["dur"] for x in cold), 1),
               out_tokens=sum(x["out"] for x in T),
               decode_tok_s=round(sum(x["out"] for x in T) / max(1e-9, sum(x["dur"] - x["ttft"] for x in T)), 1))
    result[label] = row
    print(f"{label:9} {row['turns']:6d} {p:11d} {len(cold):10d} {ct:10d} {row['cold_ttft_s']:11.1f} "
          f"{row['warm_ttft_s']:11.1f} {row['gen_s']:8.0f} {row['cold_turn_gen_s']:11.1f} {row['sessions_with_cold_runs']:14d} of {len(sess):<3d} "
          f"{row['out_tokens']:9d} {row['decode_tok_s']:6.1f}")
    if opt.get("--show") == label:
        for s in sorted(sess, key=lambda s: -sum(x["prompt"] for x in s["turns"] if x["cold"]))[:3]:
            print(f"  {s['id']}: {len(s['turns'])} turns")
            for i, x in enumerate(s["turns"]):
                near = any(y["cold"] for y in s["turns"][max(0, i - 2):i + 3])
                if near:
                    print(f"    turn {i:3d} prompt {x['prompt']:7d} read {x['read']:7d} out {x['out']:5d} ttft {x['ttft']:6.2f} s "
                          f"dur {x['dur']:6.1f} s {'COLD' if x['cold'] else '    '} {','.join(k for k in x['kinds'] if k)}")
json.dump(dict(what="cold turns per SWE-bench cell, from the omp session files: a turn is cold when its first token took 4 s or more; gen_s is the summed request time of all turns, cold_turn_gen_s that of the cold turns", cells=result), open(out, "w"), indent=1)
