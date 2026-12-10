"""Long thinking turns of SWE-bench omp cells: how many, how long, and whether they are repetition loops.

usage: think_loops.py <omp sessions store> <out.json> <label>=<run dir>...
A turn is long at 8,000 output tokens or more. Its thinking text is split into words; the distinct share of its
12-word windows is 1.0 for text that never repeats and falls toward 0 for a loop. zlib ratio is compressed
bytes over raw bytes of the same text.
"""
import calendar, glob, json, os, re, sys, zlib

store, out, cells = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
LONG = 8000


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))


def turns_of(run):
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(lf)[:-4]
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt)
        el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        for t, f in idx.get(h.group(1), []):
            if not (start - 30 <= t <= end):
                continue
            for line in open(f, errors="replace"):
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                mm = o.get("message") or {}
                if mm.get("role") != "assistant":
                    continue
                think = "".join((c.get("thinking") or c.get("text") or "") for c in mm.get("content", [])
                                if isinstance(c, dict) and c.get("type") == "thinking")
                yield iid, (mm.get("usage") or {}).get("output") or 0, think, mm.get("stopReason")


def distinct(text, n=12):
    w = text.split()
    if len(w) < n + 1:
        return 1.0
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams)


res = {}
print(f"{'cell':16s} {'turns':>6s} {'long':>5s} {'sessions w/ long':>16s} {'out tok in long':>15s} {'share of out':>12s} "
      f"{'median distinct':>15s} {'loops (<0.5)':>12s} {'median zlib':>11s} {'stops in long turns'}")
for label, run in cells:
    T = list(turns_of(run))
    long = [(i, o, th, sr) for i, o, th, sr in T if o >= LONG]
    ds = sorted(distinct(th) for _, _, th, _ in long)
    zs = sorted(len(zlib.compress(th.encode())) / max(1, len(th.encode())) for _, _, th, _ in long)
    stops = {}
    for _, _, _, sr in long:
        stops[str(sr)] = stops.get(str(sr), 0) + 1
    tot = sum(o for _, o, _, _ in T)
    row = dict(turns=len(T), long_turns=len(long), sessions_with_long=len({i for i, _, _, _ in long}),
               out_tokens_in_long=sum(o for _, o, _, _ in long), share_of_out=round(sum(o for _, o, _, _ in long) / max(1, tot), 3),
               median_distinct=round(ds[len(ds) // 2], 3) if ds else None, loops=sum(1 for d in ds if d < 0.5),
               median_zlib=round(zs[len(zs) // 2], 3) if zs else None, stops=stops,
               longest=sorted(((o, i, round(distinct(th), 3)) for i, o, th, _ in long), reverse=True)[:6])
    res[label] = row
    print(f"{label:16s} {row['turns']:6d} {row['long_turns']:5d} {row['sessions_with_long']:16d} {row['out_tokens_in_long']:15d} "
          f"{row['share_of_out']:12.3f} {str(row['median_distinct']):>15s} {row['loops']:12d} {str(row['median_zlib']):>11s} {stops}")
json.dump(dict(what="long thinking turns (8,000 output tokens or more) per SWE-bench cell, from the omp session files", cells=res),
          open(out, "w"), indent=1)
