"""Session shape of SWE-bench omp cells: turns, prompt growth, wall time, and how many live sessions' prompts add up
at once. usage: session_shape.py <omp sessions store> <pool tokens> <label>=<run dir>... [--ids-from <label>]
"""
import calendar, glob, json, os, re, sys

argv = sys.argv[1:]
ids_from = None
if "--ids-from" in argv:
    i = argv.index("--ids-from"); ids_from = argv[i + 1]; del argv[i:i + 2]
store, pool, cells = argv[0], int(argv[1]), [a.split("=", 1) for a in argv[2:]]


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))


def load(run):
    sess = {}
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            continue
        end = os.path.getmtime(lf); start = end - float(el.group(1)); turns = []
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
                turns.append(dict(t=mm["timestamp"] / 1000, prompt=(u.get("input") or 0) + (u.get("cacheRead") or 0), out=u.get("output") or 0,
                                  ttft=(mm.get("ttft") or 0) / 1000, dur=(mm.get("duration") or 0) / 1000))
        sess[iid] = dict(elapsed=float(el.group(1)), start=start, end=end, turns=turns, timeout=bool(re.search(r"timed out|TIMEOUT|rc=124|wall", txt[-2000:])))
    return sess


def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else 0


data = {l: load(r) for l, r in cells}
only = set(data[ids_from]) if ids_from else None
print(f"{'cell':18} {'sessions':>8} {'turns/sess p50':>14} {'p90':>5} {'max prompt p50':>14} {'p90':>7} {'max':>7} {'elapsed p50':>11} {'p90':>6} {'max':>6} "
      f"{'out tok/sess':>12} {'cold turns':>10} {'cold ttft s':>11} {'sum elapsed':>11}")
for l, _ in cells:
    S = [s for i, s in data[l].items() if (only is None or i in only) and s["turns"]]
    tn = [len(s["turns"]) for s in S]; mp = [max(x["prompt"] for x in s["turns"]) for s in S]; el = [s["elapsed"] for s in S]
    cold = [x for s in S for x in s["turns"] if x["ttft"] >= 4.0]
    print(f"{l:18} {len(S):8d} {q(tn, .5):14d} {q(tn, .9):5d} {q(mp, .5):14d} {q(mp, .9):7d} {max(mp):7d} {q(el, .5):11.0f} {q(el, .9):6.0f} {max(el):6.0f} "
          f"{sum(x['out'] for s in S for x in s['turns']) / len(S):12.0f} {len(cold):10d} {sum(x['ttft'] for x in cold):11.0f} {sum(el):11.0f}")
    # live prompt sum over time: at each turn, the latest prompt of every session whose span covers it
    ev = sorted((x["t"], i) for i, s in data[l].items() for x in s["turns"])
    sums = []
    for t, _i in ev[:: max(1, len(ev) // 4000)]:
        tot = 0
        for s in data[l].values():
            if s["turns"] and s["turns"][0]["t"] <= t <= s["turns"][-1]["t"] + 1:
                tot += max((x["prompt"] + x["out"] for x in s["turns"] if x["t"] <= t), default=0)
        sums.append(tot)
    over = sum(1 for v in sums if v > pool)
    print(f"    live sessions' prompts summed: p50 {q(sums, .5)}, p90 {q(sums, .9)}, max {max(sums) if sums else 0}; above the {pool} pool at {100 * over / max(1, len(sums)):.1f} % of turns")
